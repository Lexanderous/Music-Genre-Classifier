"""GTZAN discovery, track-level splitting and feature caching.

Splits are made per 30 s *track* before segmentation, so the 3 s segments of one recording
never appear in more than one of train / validation / test.
"""

from __future__ import annotations

import logging
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .audio import handcrafted_features, load_audio, log_mel, segment
from .config import (
    GENRES,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DIR,
    TEST_FRACTION,
    VAL_FRACTION,
)

log = logging.getLogger(__name__)
AUDIO_EXTENSIONS = {".wav", ".au", ".mp3", ".flac", ".ogg"}


def extract_archive(archive: Path, dest: Path) -> Path:
    """Safely extract a GTZAN tarball (path-traversal protected)."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    return dest


def discover_tracks(root: Path = RAW_DIR) -> pd.DataFrame:
    """Find ``<genre>/<file>`` audio files under ``root`` for the 10 GTZAN genres."""
    rows = []
    for path in sorted(root.rglob("*")):
        if path.name.startswith("._"):  # macOS resource-fork stubs shipped in the GTZAN tarball
            continue
        if path.suffix.lower() in AUDIO_EXTENSIONS and path.parent.name in GENRES:
            rows.append({"track_id": path.stem, "genre": path.parent.name, "path": str(path)})
    df = pd.DataFrame(rows, columns=["track_id", "genre", "path"])
    if df.empty:
        raise FileNotFoundError(f"No GTZAN audio found under {root}")
    df["label"] = df["genre"].map({g: i for i, g in enumerate(GENRES)})
    return df


def split_tracks(tracks: pd.DataFrame, val_fraction: float = VAL_FRACTION,
                 test_fraction: float = TEST_FRACTION, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Assign each track to train / val / test, stratified by genre."""
    train_val, test = train_test_split(tracks, test_size=test_fraction, stratify=tracks["genre"],
                                       random_state=random_state)
    rel_val = val_fraction / (1 - test_fraction)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["genre"],
                                  random_state=random_state)
    out = tracks.copy()
    out["split"] = "train"
    out.loc[val.index, "split"] = "val"
    out.loc[test.index, "split"] = "test"
    return out


@dataclass
class SegmentData:
    """Per-segment arrays for one split."""

    features: np.ndarray  # (n, n_features)
    mels: np.ndarray      # (n, n_mels, frames)
    labels: np.ndarray    # (n,)
    track_index: np.ndarray  # (n,) row index into the tracks table

    def __len__(self) -> int:
        return len(self.labels)


def build_cache(tracks: pd.DataFrame, out_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Decode every track once, cut 3 s segments, and cache features and mel spectrograms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feats, mels, labels, owners, kept = [], [], [], [], []
    for i, row in tqdm(list(tracks.iterrows()), desc="extracting", unit="track"):
        try:
            y = load_audio(row["path"])
        except Exception as exc:  # GTZAN ships one unreadable file (jazz.00054)
            log.warning("skipping %s: %s", row["path"], exc)
            continue
        for seg in segment(y):
            feats.append(handcrafted_features(seg))
            mels.append(log_mel(seg))
            labels.append(row["label"])
            owners.append(i)
        kept.append(i)
    tracks = tracks.loc[kept].copy()
    np.savez_compressed(out_dir / "segments.npz", features=np.stack(feats), mels=np.stack(mels).astype(np.float16),
                        labels=np.array(labels), track_index=np.array(owners))
    tracks.to_csv(out_dir / "tracks.csv")
    return tracks


def load_cache(out_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, dict[str, SegmentData]]:
    tracks = pd.read_csv(out_dir / "tracks.csv", index_col=0)
    z = np.load(out_dir / "segments.npz")
    split_of = tracks["split"].to_dict()
    seg_split = np.array([split_of[i] for i in z["track_index"]])
    data = {}
    for split in ("train", "val", "test"):
        m = seg_split == split
        data[split] = SegmentData(z["features"][m], z["mels"][m].astype(np.float32), z["labels"][m],
                                  z["track_index"][m])
    return tracks, data


def track_level(probs: np.ndarray, track_index: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average segment probabilities per track; returns (track_probs, track_labels)."""
    ids = np.unique(track_index)
    tp = np.stack([probs[track_index == t].mean(axis=0) for t in ids])
    tl = np.array([labels[track_index == t][0] for t in ids])
    return tp, tl
