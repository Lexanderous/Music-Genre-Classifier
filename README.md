<div align="center">

# Music Genre Classifier

**A leakage-free deep learning benchmark on GTZAN: a log-mel CNN reaching 88.7% accuracy on
held-out tracks, five classical baselines, and a web app that labels any song.**

[![CI](https://github.com/Lexanderous/music-genre-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Lexanderous/music-genre-classifier/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230)](https://github.com/astral-sh/ruff)

</div>

<p align="center">
  <img src="docs/images/web_app.jpg" alt="Web app classifying a held-out reggae track" width="520">
</p>

## Table of contents

- [Overview](#overview)
- [Results](#results)
- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Reproducing the results](#reproducing-the-results)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Author](#author)
- [References](#references)

## Overview

The project classifies a piece of music into one of the ten GTZAN genres: blues, classical,
country, disco, hip-hop, jazz, metal, pop, reggae and rock.

| | |
| --- | --- |
| **Dataset** | GTZAN, 1,000 thirty-second clips (999 decodable), 100 per genre |
| **Split** | 699 / 150 / 150 tracks (train / validation / test), stratified, **split by track before segmentation** |
| **Input** | 3-second windows: 128-band log-mel spectrogram (CNN) or 130 hand-crafted descriptors (classical models) |
| **Best model** | 1.2 M-parameter VGG-style CNN with SpecAugment, picked on validation |
| **Test result** | **88.7% track accuracy**, 0.887 macro-F1, 96.7% top-3 accuracy |
| **Serving** | `genre-classifier` CLI and a FastAPI web app with a JSON API |

**Why the split matters.** Many GTZAN tutorials cut every clip into segments and shuffle them
before splitting. Segments of the same recording then appear in both training and test sets,
and the reported accuracy is inflated. Here every track belongs to exactly one split, a test
asserts it, and the model is chosen on validation data only. The test set is used once.

## Results

All numbers are on the **150 held-out test tracks**. A track's prediction is the average of
its ten 3-second segment predictions.

| Model | Input | Segment acc. | **Track acc.** | Track macro-F1 | Top-3 |
| --- | --- | ---: | ---: | ---: | ---: |
| **CNN** | log-mel | 84.8% | **88.7%** | **0.887** | **96.7%** |
| Ensemble (CNN + Gradient Boosting) | both | 80.3% | 88.0% | 0.879 | 96.0% |
| Gradient Boosting | features | 74.9% | 83.3% | 0.832 | 96.0% |
| SVM (RBF) | features | 71.8% | 78.7% | 0.779 | 95.3% |
| Random Forest | features | 69.7% | 78.0% | 0.781 | 94.0% |
| Logistic Regression | features | 68.4% | 76.0% | 0.757 | 95.3% |
| k-Nearest Neighbours | features | 63.1% | 72.0% | 0.714 | 92.7% |

Full metrics, including validation scores and training times, are in
[`reports/metrics.csv`](reports/metrics.csv).

<p align="center">
  <img src="docs/images/model_comparison.png" alt="Model comparison" width="760">
</p>

<table>
  <tr>
    <td><img src="docs/images/confusion_matrix.png" alt="Confusion matrix of the CNN on test tracks"></td>
    <td><img src="docs/images/per_genre_f1.png" alt="Per-genre F1 of the CNN on test tracks"></td>
  </tr>
</table>

**Observations**

- **The CNN beats every hand-crafted feature model by at least 5 points.** Learning directly
  from the spectrogram captures rhythm and texture patterns that mean and standard deviation
  statistics lose.
- **Averaging over a track adds about 4 to 9 points** for every model. Single 3-second windows are
  often ambiguous, for example a quiet intro or a breakdown.
- **Blues, classical and jazz are almost solved** (F1 of 0.97 or higher). **Pop, disco and rock
  are hardest.** Their errors go to each other and to hip-hop and country, the same boundaries
  human listeners argue about.
- **The ensemble did not help.** Averaging with the weaker Gradient Boosting model diluted the
  CNN's confident predictions, so the app uses the CNN alone. The ensemble is kept as an option.

<p align="center">
  <img src="docs/images/cnn_training.png" alt="CNN training curves" width="760">
</p>

The validation curve is noisy in early epochs, while the one-cycle learning rate is high, and it
settles as the rate anneals. The checkpoint is chosen by validation accuracy.

## How it works

```mermaid
flowchart LR
    A[Audio file<br/>WAV / MP3 / FLAC] --> B[Resample to 22,050 Hz mono]
    B --> C[Cut into 3 s windows]
    C --> D[Log-mel spectrogram<br/>128 x 130]
    C --> E[130 hand-crafted features<br/>MFCC, chroma, contrast, ...]
    D --> F[CNN<br/>4 conv blocks + GAP]
    E --> G[Gradient Boosting / SVM / ...]
    F --> H[Average segment<br/>probabilities]
    G -. optional ensemble .-> H
    H --> I[Genre + confidence]
```

<p align="center">
  <img src="docs/images/mel_examples.png" alt="Log-mel spectrogram for each genre" width="900">
</p>

**CNN.**
- Four blocks of two 3x3 convolution + batch-norm + ReLU layers followed by max-pooling (32, 64,
  128 and 256 channels).
- Then global average pooling, dropout and a linear classifier.
- Training: AdamW with a one-cycle schedule, label smoothing 0.1 and SpecAugment
  (frequency and time masking), for 60 epochs. That takes about 10 minutes on an RTX 4060
  laptop GPU.

**Classical models.** Each 3 s window is described by the mean and standard deviation of:
- 20 MFCCs and their deltas, 12 chroma bins and 7 spectral-contrast bands;
- spectral centroid, bandwidth, roll-off and flatness;
- zero-crossing rate and RMS energy.

Each model sits in a scikit-learn pipeline with a scaler fitted on training data only.

[`docs/methodology.md`](docs/methodology.md) has the full details.

## Getting started

Requires Python 3.10 or newer. The trained models are included in [`models/`](models/), so
prediction works without downloading the dataset.

```bash
git clone https://github.com/Lexanderous/music-genre-classifier.git
cd music-genre-classifier
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .
```

The default PyTorch wheel runs on the CPU, which is enough for prediction. For GPU training,
first install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

**Classify a song from the command line**

```bash
genre-classifier predict path/to/song.mp3
```

```json
{
  "file": "path/to/song.mp3",
  "genre": "reggae",
  "confidence": 0.9612,
  "top3": [
    {"genre": "reggae", "probability": 0.9612},
    {"genre": "country", "probability": 0.0083},
    {"genre": "classical", "probability": 0.0061}
  ],
  "segments": 10,
  "model": "CNN"
}
```

Use `--model classical` or `--model ensemble` to switch models.

**Run the web app**

```bash
genre-classifier serve            # http://127.0.0.1:8000
```

The page accepts WAV, MP3, FLAC, OGG, AU and M4A files up to 25 MB and analyses up to the first
two minutes. The same model is available as a JSON API:

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/predict` | Multipart upload (`file`). Returns the genre, confidence, top 3 and all probabilities |
| `GET` | `/api/genres` | The ten genre labels |
| `GET` | `/api/health` | Liveness check |
| `GET` | `/docs` | Interactive OpenAPI documentation |

```bash
curl -F "file=@song.mp3" http://127.0.0.1:8000/api/predict
```

## Reproducing the results

```bash
# 1. Download GTZAN (1.23 GB) and build the feature cache (about 6 minutes)
curl -L -o data/raw/genres.tar.gz \
  https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz
genre-classifier prepare --archive data/raw/genres.tar.gz

# 2. Train all seven models, write metrics, figures and checkpoints (about 11 minutes on GPU)
genre-classifier -v train
```

`train` rewrites `reports/metrics.csv`, `reports/summary.json`, the figures in `docs/images/`
and the checkpoints in `models/`. The split and the classical models are seeded, so their
numbers repeat exactly. CNN results can differ by about one track from run to run because GPU
convolutions are not fully deterministic. See [`data/README.md`](data/README.md) for dataset
details.

**Tests**

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

The 14 tests generate synthetic tones, so they need neither GTZAN nor a GPU. They cover:

- segmentation and feature shapes;
- the track-level split and the absence of leakage between splits;
- the CNN's forward pass;
- a full prepare, train, predict and serve run.

CI runs them on Linux, Windows and macOS with Python 3.10 and 3.12, then loads the committed
models and classifies a generated clip.

## Project structure

```
music-genre-classifier/
├── src/genre_classifier/
│   ├── config.py         # genres, audio parameters, paths
│   ├── audio.py          # loading, 3 s segmentation, log-mel and hand-crafted features
│   ├── dataset.py        # GTZAN discovery, track-level split, feature cache
│   ├── models.py         # classical pipelines, GenreCNN, SpecAugment
│   ├── train.py          # training loops and the full experiment
│   ├── evaluation.py     # metrics and figures
│   ├── predict.py        # GenrePredictor for arbitrary audio files
│   ├── api.py            # FastAPI app
│   ├── cli.py            # prepare / train / predict / serve
│   └── static/index.html # web front end
├── models/               # trained CNN (4.7 MB) and Gradient Boosting pipeline (3.5 MB)
├── reports/              # metrics.csv, summary.json
├── docs/                 # methodology and figures
├── data/                 # dataset instructions (audio is git-ignored)
└── tests/                # pytest suite on synthetic audio
```

## Limitations

- **GTZAN is small and imperfect.**
  - It has known duplicates, a few mislabelled or distorted clips, and many tracks per artist
    (Sturm, 2013).
  - A random track split does not separate artists, so some test tracks share an artist with
    training tracks. That likely flatters every model here.
  - With 150 test tracks, one track is 0.67 percentage points of accuracy.
- **Ten genres, recorded before 2002.** Modern production, other genres and mixed-genre songs
  are outside the training data, so predictions on today's music are less reliable than the
  test numbers suggest.
- **Short context.** The CNN sees 3-second windows and averages them. Song structure beyond
  that is not modelled.

Possible next steps:
- an artist-filtered split;
- a larger dataset such as FMA;
- pretrained audio embeddings such as PANNs or AST;
- test-time augmentation.

## Author

**Debabrata Bhattacharya** ([@Lexanderous](https://github.com/Lexanderous))

If this project is useful in your work, please cite it with the metadata in
[`CITATION.cff`](CITATION.cff) (the **Cite this repository** button on GitHub).

## References

1. G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," *IEEE
   Transactions on Speech and Audio Processing*, vol. 10, no. 5, pp. 293-302, 2002.
2. B. L. Sturm, "The GTZAN dataset: Its contents, its faults, their effects on evaluation, and
   its future use," arXiv:1306.1461, 2013.
3. K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image
   recognition," ICLR, 2015.
4. D. S. Park et al., "SpecAugment: A simple data augmentation method for automatic speech
   recognition," Interspeech, 2019.
5. B. McFee et al., "librosa: Audio and music signal analysis in Python," SciPy, 2015.

## License

Code and trained models are released under the [MIT License](LICENSE). GTZAN is not
redistributed here and keeps its own terms of use.
