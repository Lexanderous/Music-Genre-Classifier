import torch

from genre_classifier.config import N_MELS, SEGMENT_FRAMES
from genre_classifier.models import GenreCNN, spec_augment


def test_cnn_output_shape():
    model = GenreCNN().eval()
    assert model(torch.randn(4, N_MELS, SEGMENT_FRAMES)).shape == (4, 10)


def test_cnn_accepts_other_lengths():
    assert GenreCNN().eval()(torch.randn(2, N_MELS, 50)).shape == (2, 10)


def test_spec_augment_keeps_shape_and_input():
    x = torch.randn(3, N_MELS, SEGMENT_FRAMES)
    y = spec_augment(x)
    assert y.shape == x.shape
    assert not torch.equal(x, y)
    assert torch.isfinite(y).all()
