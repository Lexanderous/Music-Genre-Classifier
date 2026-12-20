import numpy as np

from genre_classifier.dataset import build_cache, discover_tracks, load_cache, split_tracks, track_level


def test_discover_and_split(fake_gtzan):
    tracks = discover_tracks(fake_gtzan)
    assert len(tracks) == 80
    assert tracks["genre"].nunique() == 10
    split = split_tracks(tracks, val_fraction=0.25, test_fraction=0.25)
    assert set(split["split"]) == {"train", "val", "test"}
    assert split.groupby("split").size().sum() == 80


def test_cache_has_no_track_leakage(fake_gtzan, tmp_path):
    tracks = split_tracks(discover_tracks(fake_gtzan), val_fraction=0.25, test_fraction=0.25)
    build_cache(tracks, tmp_path / "proc")
    _, data = load_cache(tmp_path / "proc")
    owners = {s: set(d.track_index.tolist()) for s, d in data.items()}
    assert owners["train"].isdisjoint(owners["val"])
    assert owners["train"].isdisjoint(owners["test"])
    assert owners["val"].isdisjoint(owners["test"])
    assert len(data["train"]) == 2 * len(owners["train"])  # 7 s tracks -> 2 segments each


def test_track_level_averages():
    probs = np.array([[0.9, 0.1], [0.3, 0.7], [0.2, 0.8]])
    tp, tl = track_level(probs, np.array([5, 5, 9]), np.array([0, 0, 1]))
    np.testing.assert_allclose(tp, [[0.6, 0.4], [0.2, 0.8]])
    assert tl.tolist() == [0, 1]
