"""Training for the classical baselines and the CNN, plus the full experiment runner."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import evaluation
from .config import GENRES, MODELS_DIR, PROJECT_ROOT, RANDOM_STATE, REPORTS_DIR
from .dataset import SegmentData, load_cache, track_level
from .models import GenreCNN, classical_models, spec_augment

log = logging.getLogger(__name__)


def seed_everything(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_proba(model: GenreCNN, mels: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(mels), batch_size):
        x = torch.from_numpy(mels[i:i + batch_size]).float().to(device)
        out.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(out)


def train_cnn(train: SegmentData, val: SegmentData, epochs: int = 60, batch_size: int = 64, lr: float = 2e-3,
              patience: int = 12, device: str | None = None, seed: int = RANDOM_STATE) -> tuple[GenreCNN, pd.DataFrame]:
    """Train with AdamW + OneCycle, SpecAugment and label smoothing; keep the best validation-track epoch."""
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = GenreCNN().to(device)
    model.mean.fill_(float(train.mels.mean()))
    model.std.fill_(float(train.mels.std()))

    loader = DataLoader(TensorDataset(torch.from_numpy(train.mels), torch.from_numpy(train.labels).long()),
                        batch_size=batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(loader))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best, best_state, stale, rows = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb = spec_augment(xb).to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(yb)
        p = predict_proba(model, val.mels, device)
        val_loss = float(nn.functional.nll_loss(torch.log(torch.from_numpy(p) + 1e-9),
                                                torch.from_numpy(val.labels).long()))
        tp, tl = track_level(p, val.track_index, val.labels)
        row = {"epoch": epoch, "train_loss": total / (len(loader) * batch_size), "val_loss": val_loss,
               "val_segment_acc": float((p.argmax(1) == val.labels).mean()),
               "val_track_acc": float((tp.argmax(1) == tl).mean())}
        rows.append(row)
        log.info("epoch %3d  loss %.3f  val_loss %.3f  val_seg %.3f  val_track %.3f", epoch, row["train_loss"],
                 val_loss, row["val_segment_acc"], row["val_track_acc"])
        score = row["val_track_acc"] + 0.5 * row["val_segment_acc"]  # tie-break on segment accuracy
        if score > best:
            best, stale = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                log.info("early stop at epoch %d", epoch)
                break
    model.load_state_dict(best_state)
    return model.cpu(), pd.DataFrame(rows)


def _row(name: str, seg_probs: dict[str, np.ndarray], data: dict[str, SegmentData]) -> dict:
    row = {"model": name}
    for split in ("val", "test"):
        d = data[split]
        s = evaluation.scores(d.labels, seg_probs[split])
        tp, tl = track_level(seg_probs[split], d.track_index, d.labels)
        t = evaluation.scores(tl, tp)
        row.update({f"{split}_segment_accuracy": s["accuracy"], f"{split}_track_accuracy": t["accuracy"],
                    f"{split}_track_macro_f1": t["macro_f1"], f"{split}_track_top3": t["top3_accuracy"]})
    return row


def run_experiment(processed_dir: Path | None = None, models_dir: Path = MODELS_DIR,
                   reports_dir: Path = REPORTS_DIR, figures_dir: Path | None = None,
                   epochs: int = 60, skip_cnn: bool = False) -> pd.DataFrame:
    """Train every model, evaluate on held-out tracks, save the best artifacts and figures."""
    figures_dir = figures_dir or PROJECT_ROOT / "docs" / "images"
    kwargs = {"out_dir": processed_dir} if processed_dir else {}
    tracks, data = load_cache(**kwargs)
    log.info("segments: %s", {k: len(v) for k, v in data.items()})
    rows, probs_by_model, fitted = [], {}, {}

    for name, model in classical_models().items():
        t0 = time.perf_counter()
        model.fit(data["train"].features, data["train"].labels)
        probs = {s: model.predict_proba(data[s].features) for s in ("val", "test")}
        rows.append({**_row(name, probs, data), "train_seconds": time.perf_counter() - t0})
        probs_by_model[name], fitted[name] = probs, model
        log.info("%-22s test track acc %.3f", name, rows[-1]["test_track_accuracy"])

    best_classical = max((r for r in rows), key=lambda r: r["val_track_accuracy"])["model"]
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": fitted[best_classical], "name": best_classical, "genres": GENRES},
                models_dir / "classical.joblib", compress=3)

    history = None
    if not skip_cnn:
        t0 = time.perf_counter()
        cnn, history = train_cnn(data["train"], data["val"], epochs=epochs)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        cnn_probs = {s: predict_proba(cnn.to(dev), data[s].mels, dev) for s in ("val", "test")}
        rows.append({**_row("CNN (log-mel)", cnn_probs, data), "train_seconds": time.perf_counter() - t0})
        probs_by_model["CNN (log-mel)"] = cnn_probs
        torch.save({"state_dict": cnn.cpu().state_dict(), "genres": GENRES}, models_dir / "cnn.pt")

        ens = {s: (cnn_probs[s] + probs_by_model[best_classical][s]) / 2 for s in ("val", "test")}
        rows.append({**_row(f"Ensemble (CNN + {best_classical})", ens, data), "train_seconds": float("nan")})
        probs_by_model[rows[-1]["model"]] = ens
        reports_dir.mkdir(parents=True, exist_ok=True)
        history.to_csv(reports_dir / "cnn_history.csv", index=False)

    table = pd.DataFrame(rows).set_index("model")
    reports_dir.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(reports_dir / "metrics.csv")

    best = table["val_track_accuracy"].idxmax()
    test = data["test"]
    tp, tl = track_level(probs_by_model[best]["test"], test.track_index, test.labels)
    summary = {
        "tracks": {s: int((tracks["split"] == s).sum()) for s in ("train", "val", "test")},
        "segments": {s: len(d) for s, d in data.items()},
        "best_model_by_validation": best,
        "best_model_test": {k: round(float(v), 4) for k, v in table.loc[best].items()},
        "best_classical": best_classical,
    }
    (reports_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    evaluation.comparison_figure(table, figures_dir / "model_comparison.png")
    evaluation.confusion_figure(tl, tp, f"Confusion matrix: {best}, test tracks", figures_dir / "confusion_matrix.png")
    evaluation.per_genre_figure(tl, tp, figures_dir / "per_genre_f1.png")
    evaluation.mel_examples_figure(test.mels, test.labels, figures_dir / "mel_examples.png")
    if history is not None:
        evaluation.history_figure(history, figures_dir / "cnn_training.png")
    return table
