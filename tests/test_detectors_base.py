"""Unit tests for base detector helpers and adaptive coordinate scaling."""

import numpy as np
import pytest

from src.detectors.base import (
    make_detection_box,
    resize_for_inference,
    scale_bbox_to_original,
    validate_frame,
)


def test_validate_frame_rejects_empty_and_invalid_ndim() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        validate_frame(np.empty((0, 0, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="non-empty"):
        validate_frame(np.zeros((10,), dtype=np.uint8))


def test_resize_for_inference_skips_when_within_max_side() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    resized, sx, sy = resize_for_inference(frame, max_side=1280)

    assert resized is frame
    assert (sx, sy) == (1.0, 1.0)


def test_resize_for_inference_downscales_4k_and_maps_coords_back() -> None:
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    resized, sx, sy = resize_for_inference(frame, max_side=1280)

    assert resized.shape == (720, 1280, 3)
    assert sx == pytest.approx(3.0)
    assert sy == pytest.approx(3.0)

    mapped = scale_bbox_to_original((100.0, 50.0, 200.0, 150.0), sx, sy, 3840, 2160)
    assert mapped == (300.0, 150.0, 600.0, 450.0)


def test_scale_bbox_to_original_clamps_and_drops_degenerate_boxes() -> None:
    assert scale_bbox_to_original((-10.0, -5.0, 200.0, 150.0), 2.0, 2.0, 300, 200) == (
        0.0,
        0.0,
        300.0,
        200.0,
    )
    assert scale_bbox_to_original((500.0, 500.0, 600.0, 600.0), 1.0, 1.0, 300, 200) is None


def test_make_detection_box_generates_unique_id_and_clamps_confidence() -> None:
    box_a = make_detection_box(
        category="face",
        source="vision",
        bbox=(10.0, 20.0, 50.0, 60.0),
        confidence=1.25,
        frame_idx=3,
    )
    box_b = make_detection_box(
        category="face",
        source="vision",
        bbox=(10.0, 20.0, 50.0, 60.0),
        confidence=0.88,
        frame_idx=3,
    )

    assert box_a.id.startswith("face_")
    assert box_a.id != box_b.id
    assert box_a.confidence == 1.0
    assert box_a.frame_idx == 3
    assert box_a.is_redacted is True
