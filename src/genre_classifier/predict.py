"""Inference on arbitrary audio files with the trained models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import torch

from .audio import handcrafted_features, load_audio, log_mel, segment
from .config import GENRES, MODELS_DIR

MAX_SECONDS = 120.0  # analyse at most the first two minutes of long uploads


@dataclass
class Prediction:
    genre: str
    confidence: float
    probabilities: dict[str, float]
    segments: int
    model: str
    segment_genres: list[str] = field(default_factory=list)

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        return sorted(self.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:k]

    def as_dict(self) -> dict:
        return {"genre": self.genre, "confidence": round(self.confidence, 4),
                "top3": [{"genre": g, "probability": round(p, 4)} for g, p in self.top(3)],
                "probabilities": {g: round(p, 4) for g, p in self.probabilities.items()},
                "segments": self.segments, "model": self.model}


class GenrePredictor:
    """Averages segment probabilities over a clip; uses the CNN, the best classical model, or both."""

    def __init__(self, cnn=None, classical=None, classical_name: str = "classical", device: str = "cpu"):
        if cnn is None and classical is None:
            raise ValueError("need at least one model")
        self.cnn = cnn.to(device).eval() if cnn is not None else None
        self.classical = classical
        self.classical_name = classical_name
        self.device = device

    @classmethod
    def load(cls, models_dir: str | Path = MODELS_DIR, use: str = "cnn", device: str | None = None):
        from .models import GenreCNN

        models_dir = Path(models_dir)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cnn = classical = None
        name = "classical"
        if use in ("cnn", "ensemble"):
            ckpt = torch.load(models_dir / "cnn.pt", map_location="cpu", weights_only=True)
            cnn = GenreCNN(n_classes=len(ckpt["genres"]))
            cnn.load_state_dict(ckpt["state_dict"])
        if use in ("classical", "ensemble"):
            bundle = joblib.load(models_dir / "classical.joblib")
            classical, name = bundle["pipeline"], bundle["name"]
        return cls(cnn, classical, name, device)

    @property
    def name(self) -> str:
        parts = ["CNN"] if self.cnn is not None else []
        if self.classical is not None:
            parts.append(self.classical_name)
        return " + ".join(parts)

    @torch.no_grad()
    def segment_probabilities(self, y: np.ndarray) -> np.ndarray:
        segs = segment(y)
        probs = []
        if self.cnn is not None:
            mels = torch.from_numpy(np.stack([log_mel(s) for s in segs])).to(self.device)
            probs.append(torch.softmax(self.cnn(mels), dim=1).cpu().numpy())
        if self.classical is not None:
            probs.append(self.classical.predict_proba(np.stack([handcrafted_features(s) for s in segs])))
        return np.mean(probs, axis=0)

    def predict_signal(self, y: np.ndarray) -> Prediction:
        p = self.segment_probabilities(y)
        mean = p.mean(axis=0)
        best = int(mean.argmax())
        return Prediction(genre=GENRES[best], confidence=float(mean[best]),
                          probabilities={g: float(v) for g, v in zip(GENRES, mean, strict=True)}, segments=len(p),
                          model=self.name, segment_genres=[GENRES[i] for i in p.argmax(axis=1)])

    def predict_file(self, path: str | Path, max_seconds: float = MAX_SECONDS) -> Prediction:
        return self.predict_signal(load_audio(path, max_seconds=max_seconds))
