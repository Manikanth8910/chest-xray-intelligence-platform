"""Unit tests for deterministic Chest X-ray preprocessing."""

from __future__ import annotations

import pytest
import torch
from app.core.exceptions import InvalidImageError
from app.ml.preprocessing import preprocess_image_bytes
from tests.fixtures.synthetic_images import (
    make_synthetic_dicom_bytes,
    make_synthetic_jpeg_bytes,
    make_synthetic_png_bytes,
)


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_preprocessing_handles_grayscale_rgb_rgba_deterministically(mode: str) -> None:
    raw = make_synthetic_png_bytes(320, 280, mode=mode)
    t1, img1, orig_mode = preprocess_image_bytes(raw, "PNG")
    t2, _, _ = preprocess_image_bytes(raw, "PNG")

    assert orig_mode == mode
    assert t1.shape == (1, 3, 224, 224)
    assert t1.dtype == torch.float32
    assert torch.isfinite(t1).all()
    assert img1.size == (320, 280)
    # Must be strictly deterministic (no random inference augmentation)
    assert torch.equal(t1, t2)


def test_preprocessing_jpeg_and_dicom() -> None:
    t_jpg, img_jpg, _ = preprocess_image_bytes(make_synthetic_jpeg_bytes(256, 256), "JPEG")
    assert t_jpg.shape == (1, 3, 224, 224)
    assert img_jpg.size == (256, 256)

    t_dcm, img_dcm, mode_dcm = preprocess_image_bytes(make_synthetic_dicom_bytes(256, 256), "DICOM")
    assert t_dcm.shape == (1, 3, 224, 224)
    assert img_dcm.size == (256, 256)
    assert mode_dcm == "DICOM_GRAYSCALE"


def test_preprocessing_rejects_too_small_and_corrupted_images() -> None:
    tiny_png = make_synthetic_png_bytes(width=16, height=16)
    with pytest.raises(InvalidImageError, match="below minimum"):
        preprocess_image_bytes(tiny_png, "PNG")

    with pytest.raises(InvalidImageError):
        preprocess_image_bytes(b"corrupted-data", "PNG")
