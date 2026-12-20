# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-20

### Added
- Track-level train / validation / test split of GTZAN with 3-second segmentation.
- Hand-crafted audio features (MFCC and deltas, chroma, spectral contrast, centroid,
  bandwidth, roll-off, flatness, zero-crossing rate, RMS) and log-mel spectrograms.
- Five classical baselines, a VGG-style CNN with SpecAugment, and a CNN + SVM ensemble.
- Trained checkpoints, metrics, confusion matrix and training curves.
- `genre-classifier` CLI (`prepare`, `train`, `predict`, `serve`) and a FastAPI web app.
- Test suite on synthetic audio, lint, and CI on Linux, Windows and macOS.
