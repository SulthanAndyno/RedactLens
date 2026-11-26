"""Unit tests for ROI clamping and redaction rendering styles."""

import numpy as np
import pytest

from src.pipeline.renderer import clamp_bbox, odd_kernel_size, render_redactions
from src.schemas import BlurType, DetectionBox, RedactionConfig


def _make_patterned_frame(width: int = 120, height: int = 100, channels: int = 3) -> np.ndarray:
    """Build a non-uniform synthetic image so blur and mosaic effects are observable."""
    rng = np.random.default_rng(42)
    shape = (height, width) if channels == 1 else (height, width, channels)
    frame = rng.integers(30, 230, size=shape, dtype=np.uint8)
    if channels == 4:
        frame[..., 3] = 255
    return frame


def _make_detection(
    bbox: tuple[float, float, float, float],
    *,
    det_id: str = "det_1",
    is_redacted: bool = True,
) -> DetectionBox:
    return DetectionBox(
        id=det_id,
        frame_idx=0,
        category="face",
        source="vision",
        bbox=bbox,
        confidence=0.95,
        is_redacted=is_redacted,
    )


def test_clamp_bbox_handles_partial_and_out_of_bounds_boxes() -> None:
    assert clamp_bbox((10.2, 15.8, 50.1, 60.9), width=120, height=100) == (10, 15, 51, 61)
    assert clamp_bbox((90.0, 80.0, 150.0, 140.0), width=120, height=100) == (90, 80, 120, 100)
    assert clamp_bbox((130.0, 110.0, 160.0, 140.0), width=120, height=100) is None
    assert clamp_bbox((10.0, 10.0, 20.0, 20.0), width=0, height=100) is None


def test_odd_kernel_size_always_returns_odd_at_least_3() -> None:
    for val in (4, 5, 18, 25, 60):
        k = odd_kernel_size(val)
        assert k >= 3
        assert k % 2 == 1


@pytest.mark.parametrize("blur_type", ["mosaic", "gaussian_blur", "solid_box"])
def test_render_redactions_modifies_only_inside_roi(blur_type: BlurType) -> None:
    frame = _make_patterned_frame()
    original = frame.copy()
    det = _make_detection((20.0, 20.0, 70.0, 60.0))
    cfg = RedactionConfig(blur_type=blur_type, intensity=18)

    result = render_redactions(frame, [det], cfg)

    # Caller frame should remain untouched when in_place=False.
    assert np.array_equal(frame, original)
    # Pixels inside ROI must change.
    assert not np.array_equal(result[20:60, 20:70], original[20:60, 20:70])
    # Pixels outside ROI must stay identical.
    assert np.array_equal(result[:20, :], original[:20, :])
    assert np.array_equal(result[60:, :], original[60:, :])
    assert np.array_equal(result[:, :20], original[:, :20])
    assert np.array_equal(result[:, 70:], original[:, 70:])

    if blur_type == "solid_box":
        assert np.all(result[20:60, 20:70] == 0)


def test_render_redactions_respects_is_redacted_false() -> None:
    frame = _make_patterned_frame()
    det = _make_detection((15.0, 15.0, 55.0, 55.0), is_redacted=False)
    cfg = RedactionConfig(blur_type="solid_box")

    result = render_redactions(frame, [det], cfg)
    assert np.array_equal(result, frame)


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_render_redactions_supports_grayscale_bgr_and_bgra(channels: int) -> None:
    frame = _make_patterned_frame(channels=channels)
    det = _make_detection((10.0, 10.0, 50.0, 40.0))
    for blur_type in ("mosaic", "gaussian_blur", "solid_box"):
        cfg = RedactionConfig(blur_type=blur_type, intensity=14)
        result = render_redactions(frame, [det], cfg)
        assert result.shape == frame.shape
        assert not np.array_equal(result[10:40, 10:50], frame[10:40, 10:50])
        if channels == 4:
            assert np.all(result[10:40, 10:50, 3] == 255)


def test_render_redactions_handles_tiny_and_edge_clamped_roi() -> None:
    frame = _make_patterned_frame(width=40, height=30)
    dets = [
        _make_detection((39.2, 5.0, 50.0, 15.0), det_id="edge_1px"),
        _make_detection((100.0, 100.0, 120.0, 120.0), det_id="fully_outside"),
    ]
    cfg = RedactionConfig(blur_type="mosaic", intensity=18)

    result = render_redactions(frame, dets, cfg)
    assert result.shape == frame.shape
    assert np.array_equal(result[:, :39], frame[:, :39])


def test_render_redactions_rejects_empty_frame() -> None:
    empty = np.empty((0, 0, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="non-empty"):
        render_redactions(empty, [], RedactionConfig())
