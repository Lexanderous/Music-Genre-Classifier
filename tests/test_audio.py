import numpy as np
import pytest

from genre_classifier.audio import feature_names, handcrafted_features, log_mel, segment
from genre_classifier.config import N_MELS, SAMPLE_RATE, SEGMENT_FRAMES, SEGMENT_SAMPLES

from .conftest import tone


def test_segment_counts():
    y = np.zeros(int(SEGMENT_SAMPLES * 10))
    assert segment(y).shape == (10, SEGMENT_SAMPLES)


def test_segment_pads_long_tail_and_drops_short_tail():
    assert len(segment(np.zeros(int(SEGMENT_SAMPLES * 2.6)))) == 3
    assert len(segment(np.zeros(int(SEGMENT_SAMPLES * 2.2)))) == 2


def test_segment_pads_short_input():
    out = segment(np.ones(1000, dtype=np.float32))
    assert out.shape == (1, SEGMENT_SAMPLES)
    assert out[0, :1000].sum() == 1000 and out[0, 1000:].sum() == 0


def test_segment_rejects_2d():
    with pytest.raises(ValueError):
        segment(np.zeros((2, 10)))


def test_log_mel_shape():
    assert log_mel(tone(440, 3.0)).shape == (N_MELS, SEGMENT_FRAMES)


def test_handcrafted_features_shape_and_finite():
    f = handcrafted_features(tone(440, 3.0, noise=0.01))
    assert f.shape == (len(feature_names()),)
    assert np.isfinite(f).all()


def test_features_distinguish_pitch():
    low = handcrafted_features(tone(110, 3.0))
    high = handcrafted_features(tone(1760, 3.0))
    names = feature_names()
    centroid = names.index("centroid_mean")
    assert high[centroid] > low[centroid]
    assert SAMPLE_RATE == 22050
