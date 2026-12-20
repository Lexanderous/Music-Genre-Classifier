"""FastAPI web app: an upload page and a JSON prediction endpoint."""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from . import __version__
from .config import GENRES, MODELS_DIR
from .predict import GenrePredictor

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".au", ".m4a"}
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Music Genre Classifier", version=__version__,
              description="Predicts the genre of an audio clip with a CNN on log-mel spectrograms.")


@lru_cache(maxsize=1)
def get_predictor() -> GenrePredictor:
    return GenrePredictor.load(os.environ.get("GENRE_MODELS_DIR", MODELS_DIR),
                               use=os.environ.get("GENRE_MODEL", "cnn"))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/api/genres")
def genres() -> list[str]:
    return list(GENRES)


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Use one of: {sorted(ALLOWED_SUFFIXES)}")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File larger than 25 MB")
    if not data:
        raise HTTPException(400, "Empty file")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        result = get_predictor().predict_file(tmp_path)
    except Exception as exc:  # undecodable audio
        raise HTTPException(422, f"Could not decode audio: {exc}") from exc
    finally:
        os.unlink(tmp_path)
    return {"filename": file.filename, **result.as_dict()}
