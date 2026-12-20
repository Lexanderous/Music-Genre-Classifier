"""Project-wide constants: genres, audio parameters and default paths."""

from __future__ import annotations

from pathlib import Path

GENRES: tuple[str, ...] = (
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
)

SAMPLE_RATE = 22_050
SEGMENT_SECONDS = 3.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)

N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 20
# Frames in one 3 s segment: 1 + 66150 // 512
SEGMENT_FRAMES = 1 + SEGMENT_SAMPLES // HOP_LENGTH

RANDOM_STATE = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
