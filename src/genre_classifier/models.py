"""Classical baselines on hand-crafted features and a CNN on log-mel spectrograms."""

from __future__ import annotations

import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

from .config import GENRES, RANDOM_STATE


def classical_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Feature-based baselines. Every model is wrapped with a scaler fitted on train only."""
    rs = random_state
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "k-Nearest Neighbours": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")),
        "Random Forest": make_pipeline(
            StandardScaler(), RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=rs)),
        "Gradient Boosting": make_pipeline(StandardScaler(), HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.08, early_stopping=False, random_state=rs)),
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=10, gamma="scale"), ensemble=False)),
    }


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class GenreCNN(nn.Module):
    """Compact VGG-style CNN over a (1, n_mels, frames) log-mel spectrogram.

    Input normalisation (mean / std of the training spectrograms) is stored as buffers, so
    a saved checkpoint is self-contained.
    """

    def __init__(self, n_classes: int = len(GENRES), widths: tuple[int, ...] = (32, 64, 128, 256),
                 dropout: float = 0.3):
        super().__init__()
        layers, c = [], 1
        for w in widths:
            layers.append(_block(c, w))
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, n_classes))
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("std", torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = (x - self.mean) / self.std
        return self.head(self.features(x))


def spec_augment(x: torch.Tensor, max_freq: int = 16, max_time: int = 24, n_masks: int = 2) -> torch.Tensor:
    """SpecAugment-style frequency and time masking applied per example (training only)."""
    x = x.clone()
    b, f, t = x.shape
    fill = x.mean()
    for i in range(b):
        for _ in range(n_masks):
            w = int(torch.randint(0, max_freq + 1, (1,)))
            f0 = int(torch.randint(0, max(1, f - w), (1,)))
            x[i, f0:f0 + w, :] = fill
            w = int(torch.randint(0, max_time + 1, (1,)))
            t0 = int(torch.randint(0, max(1, t - w), (1,)))
            x[i, :, t0:t0 + w] = fill
    return x
