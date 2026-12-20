import numpy as np
import pytest
import soundfile as sf

from genre_classifier.config import GENRES, SAMPLE_RATE


def tone(freq: float, seconds: float, sr: int = SAMPLE_RATE, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    y = 0.4 * np.sin(2 * np.pi * freq * t)
    if noise:
        y += noise * np.random.default_rng(seed).standard_normal(len(t))
    return y.astype(np.float32)


@pytest.fixture
def fake_gtzan(tmp_path):
    """A miniature GTZAN tree: 10 genres x 8 tracks of 7 s, each genre a distinct tone."""
    root = tmp_path / "raw" / "genres"
    for g, genre in enumerate(GENRES):
        (root / genre).mkdir(parents=True)
        for k in range(8):
            y = tone(110 * (g + 1), 7.0, noise=0.05, seed=k)
            sf.write(root / genre / f"{genre}.{k:05d}.wav", y, SAMPLE_RATE)
    return tmp_path / "raw"
