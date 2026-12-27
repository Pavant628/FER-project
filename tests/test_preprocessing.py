import numpy as np
import pytest

from fer.preprocessing import normalize_images


def test_normalize_images_adds_channel_and_scales_to_unit_interval():
    images = np.tile(np.array([0, 255], dtype=np.uint8), (48, 24))[None, ...]
    normalized = normalize_images(images)
    assert normalized.shape == (1, 48, 48, 1)
    assert normalized.dtype == np.float32
    assert normalized.min() == 0
    assert normalized.max() == 1


def test_normalize_images_rejects_incompatible_dimensions():
    with pytest.raises(ValueError, match="Expected images"):
        normalize_images(np.zeros((2, 24, 24), dtype=np.uint8))
