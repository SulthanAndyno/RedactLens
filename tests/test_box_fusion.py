"""Unit tests for IoU computation, symmetric padding, and per-category NMS fusion."""

import pytest

from src.pipeline.box_fusion import compute_iou, fuse_detections, pad_bbox
from src.schemas import DetectionBox, PIITarget


def _box(
    det_id: str,
    category: PIITarget,
    bbox: tuple[float, float, float, float],
    confidence: float,
    frame_idx: int = 0,
) -> DetectionBox:
    return DetectionBox(
        id=det_id,
        frame_idx=frame_idx,
        category=category,
        source="vision" if category in ("face", "license_plate") else "ocr",
        bbox=bbox,
        confidence=confidence,
    )


def test_compute_iou_edge_and_overlap_cases() -> None:
    assert compute_iou((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(1.0)
    assert compute_iou((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == 0.0
    assert compute_iou((0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 15.0, 10.0)) == pytest.approx(1.0 / 3.0)


def test_pad_bbox_expands_symmetrically_and_clamps() -> None:
    padded = pad_bbox(
        (100.0, 100.0, 200.0, 200.0),
        padding_ratio=0.20,
        frame_width=500,
        frame_height=500,
    )
    assert padded == (90.0, 90.0, 210.0, 210.0)

    clamped = pad_bbox((2.0, 2.0, 52.0, 52.0), padding_ratio=0.20, frame_width=60, frame_height=60)
    assert clamped == (0.0, 0.0, 57.0, 57.0)


def test_fuse_detections_suppresses_same_category_overlap_only() -> None:
    detections = [
        _box("face_low", "face", (100.0, 100.0, 200.0, 200.0), confidence=0.75),
        _box("face_high", "face", (102.0, 102.0, 198.0, 198.0), confidence=0.92),
        # Overlapping NIK on top of face/card region must NOT be suppressed by face NMS.
        _box("nik_1", "nik", (105.0, 110.0, 195.0, 135.0), confidence=0.89),
    ]

    fused = fuse_detections(
        detections,
        frame_width=640,
        frame_height=480,
        padding_ratio=0.10,
        iou_threshold=0.50,
    )

    ids = {item.id for item in fused}
    assert ids == {"face_high", "nik_1"}

    face = next(item for item in fused if item.id == "face_high")
    # Width=96 -> 10% total padding => 4.8px per side.
    assert face.bbox == (97.2, 97.2, 202.8, 202.8)


def test_fuse_detections_separates_different_frames() -> None:
    detections = [
        _box("f0", "face", (10.0, 10.0, 50.0, 50.0), confidence=0.9, frame_idx=0),
        _box("f1", "face", (10.0, 10.0, 50.0, 50.0), confidence=0.8, frame_idx=1),
    ]

    fused = fuse_detections(detections, frame_width=200, frame_height=200, padding_ratio=0.0)
    assert len(fused) == 2
