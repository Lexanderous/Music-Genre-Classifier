"""Audio loading, segmentation and feature extraction."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from .config import HOP_LENGTH, N_FFT, N_MELS, N_MFCC, SAMPLE_RATE, SEGMENT_SAMPLES


def load_audio(path: str | Path, sr: int = SAMPLE_RATE, max_seconds: float | None = None) -> np.ndarray:
    """Load any audio file as mono float32 at ``sr`` Hz."""
    y, _ = librosa.load(str(path), sr=sr, mono=True, duration=max_seconds)
    return y.astype(np.float32)


def segment(y: np.ndarray, length: int = SEGMENT_SAMPLES, min_fraction: float = 0.5) -> np.ndarray:
    """Split a signal into non-overlapping windows of ``length`` samples.

    A trailing window shorter than ``min_fraction * length`` is dropped; a longer one is
    zero-padded. Signals shorter than one window are padded to a single window.
    Returns an array of shape ``(n_segments, length)``.
    """
    if y.ndim != 1:
        raise ValueError("expected a 1-D signal")
    if len(y) < length:
        return np.pad(y, (0, length - len(y)))[None, :]
    n_full, rest = divmod(len(y), length)
    segs = [y[i * length:(i + 1) * length] for i in range(n_full)]
    if rest >= min_fraction * length:
        segs.append(np.pad(y[n_full * length:], (0, length - rest)))
    return np.stack(segs)


def log_mel(seg: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Log-scaled mel spectrogram, shape ``(N_MELS, frames)``, float32."""
    mel = librosa.feature.melspectrogram(y=seg, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)


FEATURE_GROUPS: dict[str, int] = {
    "mfcc": N_MFCC,
    "mfcc_delta": N_MFCC,
    "chroma": 12,
    "spectral_contrast": 7,
    "centroid": 1,
    "bandwidth": 1,
    "rolloff": 1,
    "flatness": 1,
    "zcr": 1,
    "rms": 1,
}


def feature_names() -> list[str]:
    names = []
    for group, n in FEATURE_GROUPS.items():
        for stat in ("mean", "std"):
            names += [f"{group}_{i}_{stat}" if n > 1 else f"{group}_{stat}" for i in range(n)]
    return names


def handcrafted_features(seg: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Timbre, harmony and energy descriptors summarised by mean and std over time."""
    stft = np.abs(librosa.stft(seg, n_fft=N_FFT, hop_length=HOP_LENGTH))
    power = stft**2
    mel = librosa.feature.melspectrogram(S=power, sr=sr, n_mels=N_MELS)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    frames = {
        "mfcc": mfcc,
        "mfcc_delta": librosa.feature.delta(mfcc),
        "chroma": librosa.feature.chroma_stft(S=power, sr=sr),
        "spectral_contrast": librosa.feature.spectral_contrast(S=stft, sr=sr),
        "centroid": librosa.feature.spectral_centroid(S=stft, sr=sr),
        "bandwidth": librosa.feature.spectral_bandwidth(S=stft, sr=sr),
        "rolloff": librosa.feature.spectral_rolloff(S=stft, sr=sr),
        "flatness": librosa.feature.spectral_flatness(S=stft),
        "zcr": librosa.feature.zero_crossing_rate(seg, frame_length=N_FFT, hop_length=HOP_LENGTH),
        "rms": librosa.feature.rms(S=stft, frame_length=N_FFT),
    }
    out = []
    for group in FEATURE_GROUPS:
        f = frames[group]
        out.append(f.mean(axis=1))
        out.append(f.std(axis=1))
    return np.concatenate(out).astype(np.float32)
