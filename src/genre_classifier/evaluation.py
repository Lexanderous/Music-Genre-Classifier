"""Metrics and figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

from .config import GENRES  # noqa: E402

DPI = 160


def scores(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    top3 = np.argsort(probs, axis=1)[:, -3:]
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(y_true, top3, strict=True)])),
    }


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def confusion_figure(y_true: np.ndarray, probs: np.ndarray, title: str, path: Path) -> Path:
    cm = confusion_matrix(y_true, probs.argmax(axis=1), labels=range(len(GENRES)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 6.8))
    sns.heatmap(cm * 100, annot=True, fmt=".0f", cmap="Blues", vmin=0, vmax=100, square=True,
                xticklabels=GENRES, yticklabels=GENRES, cbar_kws={"label": "% of true class"}, ax=ax)
    ax.set_xlabel("Predicted genre")
    ax.set_ylabel("True genre")
    ax.set_title(title, fontweight="bold")
    return _save(fig, path)


def comparison_figure(table: pd.DataFrame, path: Path) -> Path:
    t = table.sort_values("test_track_accuracy")
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.barh(y - 0.2, t["test_segment_accuracy"] * 100, 0.4, label="3 s segment", color="#9db4d6")
    ax.barh(y + 0.2, t["test_track_accuracy"] * 100, 0.4, label="30 s track (mean of segments)", color="#2a5d9f")
    for yi, v in zip(y, t["test_track_accuracy"] * 100, strict=True):
        ax.text(v + 0.5, yi + 0.2, f"{v:.1f}", va="center", fontsize=9)
    ax.set_yticks(y, t.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test accuracy (%)")
    ax.set_title("Model comparison on held-out tracks", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def history_figure(history: pd.DataFrame, path: Path) -> Path:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(history["epoch"], history["train_loss"], label="train")
    a.plot(history["epoch"], history["val_loss"], label="validation")
    a.set_title("Loss", fontweight="bold")
    a.set_xlabel("epoch")
    a.legend()
    b.plot(history["epoch"], history["val_segment_acc"] * 100, label="validation, segment")
    b.plot(history["epoch"], history["val_track_acc"] * 100, label="validation, track")
    b.set_title("Accuracy (%)", fontweight="bold")
    b.set_xlabel("epoch")
    b.legend()
    for ax in (a, b):
        ax.grid(alpha=0.3)
    return _save(fig, path)


def per_genre_figure(y_true: np.ndarray, probs: np.ndarray, path: Path) -> Path:
    f1 = f1_score(y_true, probs.argmax(axis=1), average=None, labels=range(len(GENRES)))
    order = np.argsort(f1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(np.array(GENRES)[order], f1[order] * 100, color="#2a5d9f")
    for i, v in enumerate(f1[order] * 100):
        ax.text(v + 0.5, i, f"{v:.0f}", va="center", fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_xlabel("F1 score (%)")
    ax.set_title("Per-genre F1, best model, test tracks", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, path)


def mel_examples_figure(mels: np.ndarray, labels: np.ndarray, path: Path) -> Path:
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.5), sharex=True, sharey=True)
    for g, ax in enumerate(axes.ravel()):
        idx = np.flatnonzero(labels == g)
        if len(idx):
            ax.imshow(mels[idx[len(idx) // 2]], origin="lower", aspect="auto", cmap="magma")
        ax.set_title(GENRES[g], fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Log-mel spectrograms of one 3 s segment per genre (model input)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)
