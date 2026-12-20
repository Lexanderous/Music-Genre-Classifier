# Contributing

Bug reports, ideas and pull requests are welcome.

## Setup

```bash
git clone https://github.com/Lexanderous/music-genre-classifier.git
cd music-genre-classifier
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check .
pytest
```

The tests run on synthetic audio, so they do not need GTZAN or a GPU.

- Keep each pull request to one change, with tests for behaviour changes.
- If a change affects results, re-run `genre-classifier train`, then update `reports/metrics.csv`,
  the figures in `docs/images/` and the results table in `README.md`.
- Use imperative commit messages, for example `Add mixup augmentation`.
