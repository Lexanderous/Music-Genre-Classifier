# Methodology

## 1. Data and split

GTZAN contains 1,000 thirty-second clips, 100 per genre. One file (`jazz.00054.wav`) cannot be
decoded and is skipped, which leaves 999 tracks.

The split is made **per track, before segmentation**: 70% train, 15% validation and 15% test,
stratified by genre with seed 42 (699 / 150 / 150 tracks). Many public GTZAN notebooks cut every
clip into segments first and then shuffle the segments. Segments of one recording then end up
in both train and test, and the accuracy they report is inflated. Here, a test track's segments
are never seen during training, and `tests/test_dataset.py` checks this.

## 2. Segmentation

Each track is resampled to 22,050 Hz mono and cut into ten non-overlapping 3-second windows
(66,150 samples). A trailing window shorter than 1.5 s is dropped, and a longer one is
zero-padded. That gives 6,990 / 1,500 / 1,500 segments.

## 3. Features

**Log-mel spectrogram (CNN input).** 128 mel bands, FFT 2048, hop 512, giving 130 frames per
segment, in decibels relative to unit power.

**Hand-crafted descriptors (classical models).** For each frame the extractor computes:

| Group | Dimensions | What it captures |
| --- | --- | --- |
| MFCC | 20 | Spectral envelope (timbre) |
| MFCC delta | 20 | How timbre changes over time |
| Chroma | 12 | Pitch-class (harmonic) content |
| Spectral contrast | 7 | Peak-to-valley energy per band |
| Centroid, bandwidth, roll-off, flatness | 4 | Brightness and noisiness |
| Zero-crossing rate, RMS | 2 | Percussiveness and loudness |

Each frame-level descriptor is summarised by its mean and standard deviation over the segment,
which gives a 130-dimensional vector.

## 4. Models

**Classical baselines** (scikit-learn, each model with a `StandardScaler` fitted on training
data only): logistic regression, k-nearest neighbours (k = 15, distance-weighted), random forest
(400 trees), histogram gradient boosting (400 iterations), and an RBF support vector machine
(C = 10) with sigmoid probability calibration.

**CNN.** Four VGG-style blocks, each with two 3x3 convolution + batch-norm + ReLU layers and a
2x2 max-pool, with 32, 64, 128 and 256 channels. These are followed by global average pooling,
dropout 0.3 and a linear layer to the 10 classes. The model has about 1.2 M parameters. Input
mean and standard deviation from the training set are stored inside the checkpoint, so
inference needs no separate scaler.

**Training.**
- AdamW (learning rate 2e-3, weight decay 1e-2) with a one-cycle schedule.
- Batch size 64 for 60 epochs.
- Cross-entropy with label smoothing 0.1.
- SpecAugment: two frequency masks (up to 16 bands) and two time masks (up to 24 frames) per
  example.
- The kept checkpoint is the epoch with the best validation track accuracy, with validation
  segment accuracy as a tie-break. The test set is not used for any choice.

## 5. Evaluation

Each model outputs class probabilities for every 3 s segment. A **track-level** prediction
averages those probabilities over the track's segments. The reported metrics are:

- segment accuracy;
- track accuracy;
- macro-F1 over tracks;
- top-3 track accuracy.

The best model is chosen on **validation** track accuracy, and its test numbers are reported
as-is.

The ensemble row averages the CNN's probabilities with those of the best classical model. On
this split it scores lower than the CNN alone, so the app uses the CNN by default. The ensemble
is still available as `--model ensemble`.

## 6. Inference on new audio

The web app and CLI decode any common format, analyse up to the first 120 s in 3 s windows, and
average the segment probabilities. Songs recorded outside GTZAN can sound different (modern
production, mastering loudness), so expect lower accuracy on them than the test figures above.
