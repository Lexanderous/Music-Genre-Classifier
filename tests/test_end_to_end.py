import json

import soundfile as sf
from fastapi.testclient import TestClient

from genre_classifier import api
from genre_classifier.cli import main
from genre_classifier.config import SAMPLE_RATE
from genre_classifier.predict import GenrePredictor

from .conftest import tone


def _train(fake_gtzan, tmp_path):
    proc, models, reports, figs = (tmp_path / n for n in ("proc", "models", "reports", "figs"))
    assert main(["prepare", "--raw-dir", str(fake_gtzan), "--out", str(proc)]) == 0
    from genre_classifier.train import run_experiment

    table = run_experiment(proc, models_dir=models, reports_dir=reports, figures_dir=figs, epochs=3)
    return models, reports, figs, table


def test_train_predict_and_serve(fake_gtzan, tmp_path, monkeypatch):
    models, reports, figs, table = _train(fake_gtzan, tmp_path)
    assert {"CNN (log-mel)", "SVM (RBF)"} <= set(table.index)
    assert (models / "cnn.pt").exists() and (models / "classical.joblib").exists()
    assert json.loads((reports / "summary.json").read_text())["tracks"]["test"] > 0
    assert (figs / "confusion_matrix.png").exists()
    # classical models separate pure tones easily
    assert table.loc["Logistic Regression", "test_track_accuracy"] >= 0.9

    song = tmp_path / "song.wav"
    sf.write(song, tone(330, 10.0, noise=0.05), SAMPLE_RATE)
    pred = GenrePredictor.load(models, use="ensemble", device="cpu").predict_file(song)
    assert pred.segments == 3
    assert abs(sum(pred.probabilities.values()) - 1) < 1e-4
    # genre g is a 110 * (g + 1) Hz tone in the fixture, so 330 Hz is GENRES[2]
    assert GenrePredictor.load(models, use="classical").predict_file(song).genre == "country"

    monkeypatch.setenv("GENRE_MODELS_DIR", str(models))
    monkeypatch.setenv("GENRE_MODEL", "ensemble")
    api.get_predictor.cache_clear()
    client = TestClient(api.app)
    assert client.get("/api/health").json()["status"] == "ok"
    assert "Music Genre Classifier" in client.get("/").text
    with open(song, "rb") as fh:
        r = client.post("/api/predict", files={"file": ("song.wav", fh, "audio/wav")})
    assert r.status_code == 200, r.text
    assert r.json()["segments"] == 3
    assert client.post("/api/predict", files={"file": ("notes.txt", b"hello", "text/plain")}).status_code == 415
