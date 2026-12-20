# Data

This project uses **GTZAN** (G. Tzanetakis and P. Cook, "Musical genre classification of audio
signals", *IEEE Transactions on Speech and Audio Processing*, 2002): 1,000 thirty-second clips,
100 per genre, 22,050 Hz mono.

The audio is not stored in this repository. To reproduce the results:

```bash
mkdir -p data/raw
curl -L -o data/raw/genres.tar.gz \
  https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz   # 1.23 GB
genre-classifier prepare --archive data/raw/genres.tar.gz
```

`prepare` extracts the archive to `data/raw/genres/<genre>/`, splits the 1,000 tracks into
train / validation / test (70 / 15 / 15, stratified by genre, seed 42), cuts each track into ten
3-second segments and caches hand-crafted features and log-mel spectrograms in
`data/processed/` (both folders are git-ignored).

GTZAN is distributed for research use. It has known issues (a few repeated clips, some
mislabelled or distorted recordings, and several tracks per artist), documented by
B. L. Sturm, "The GTZAN dataset: its contents, its faults, their effects on evaluation, and
its future use", 2013. See the Limitations section of the main README.
