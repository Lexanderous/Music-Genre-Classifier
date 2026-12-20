"""Command-line interface.

    genre-classifier prepare   [--archive data/raw/genres.tar.gz]
    genre-classifier train     [--epochs 60] [--skip-cnn]
    genre-classifier predict   song.mp3 [--model cnn|classical|ensemble]
    genre-classifier serve     [--host 127.0.0.1] [--port 8000]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .config import MODELS_DIR, PROCESSED_DIR, RAW_DIR


def _prepare(args: argparse.Namespace) -> int:
    from .dataset import build_cache, discover_tracks, extract_archive, split_tracks

    raw = Path(args.raw_dir)
    if args.archive:
        extract_archive(Path(args.archive), raw)
    tracks = split_tracks(discover_tracks(raw))
    tracks = build_cache(tracks, Path(args.out))
    print(tracks.groupby("split").size().to_string())
    return 0


def _train(args: argparse.Namespace) -> int:
    from .train import run_experiment

    table = run_experiment(Path(args.processed), epochs=args.epochs, skip_cnn=args.skip_cnn)
    cols = ["test_segment_accuracy", "test_track_accuracy", "test_track_macro_f1", "test_track_top3"]
    print(table[cols].sort_values("test_track_accuracy", ascending=False).round(4).to_string())
    return 0


def _predict(args: argparse.Namespace) -> int:
    from .predict import GenrePredictor

    predictor = GenrePredictor.load(args.models, use=args.model)
    for f in args.files:
        print(json.dumps({"file": f, **predictor.predict_file(f).as_dict()}, indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("genre_classifier.api:app", host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="genre-classifier", description="Music genre classification on GTZAN.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("prepare", help="extract GTZAN, split tracks, cache features and spectrograms")
    s.add_argument("--archive", help="path to genres.tar.gz (optional if already extracted)")
    s.add_argument("--raw-dir", default=str(RAW_DIR))
    s.add_argument("--out", default=str(PROCESSED_DIR))
    s.set_defaults(func=_prepare)

    s = sub.add_parser("train", help="train all models and write metrics, figures and checkpoints")
    s.add_argument("--processed", default=str(PROCESSED_DIR))
    s.add_argument("--epochs", type=int, default=60)
    s.add_argument("--skip-cnn", action="store_true")
    s.set_defaults(func=_train)

    s = sub.add_parser("predict", help="predict the genre of one or more audio files")
    s.add_argument("files", nargs="+")
    s.add_argument("--model", choices=["cnn", "classical", "ensemble"], default="cnn")
    s.add_argument("--models", default=str(MODELS_DIR), help="folder with cnn.pt and classical.joblib")
    s.set_defaults(func=_predict)

    s = sub.add_parser("serve", help="start the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
