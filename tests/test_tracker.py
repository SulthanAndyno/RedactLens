"""Unit tests for TemporalTracker IoU matching, EMA smoothing, and persistence."""

import pytest

from src.pipeline.tracker import TemporalTracker
from src.schemas import DetectionBox, PIITarget


def _det(
    category: PIITarget,
    bbox: tuple[float, float, float, float],
    *,
    confidence: float = 0.90,
    frame_idx: int = 0,
) -> DetectionBox:
    return DetectionBox(
        id=f"{category}_tmp",
        frame_idx=frame_idx,
        category=category,
        source="vision" if category in ("face", "license_plate") else "ocr",
        bbox=bbox,
        confidence=confidence,
    )


def test_tracker_preserves_track_id_and_applies_ema_smoothing() -> None:
    tracker = TemporalTracker(iou_threshold=0.30, max_age=3, ema_alpha=0.50)

    out0 = tracker.update([_det("face", (100.0, 100.0, 200.0, 200.0), frame_idx=0)], frame_idx=0)
    assert len(out0) == 1
    assert out0[0].track_id == 1

    # Shifted slightly in frame 2; IoU is high -> keeps track_id=1 and averages coordinates.
    out2 = tracker.update([_det("face", (110.0, 100.0, 210.0, 200.0), frame_idx=2)], frame_idx=2)
    assert len(out2) == 1
    assert out2[0].track_id == 1
    assert out2[0].bbox == (105.0, 100.0, 205.0, 200.0)


def test_tracker_persistence_keeps_and_expires_after_max_age() -> None:
    tracker = TemporalTracker(iou_threshold=0.30, max_age=2)

    out0 = tracker.update([_det("face", (20.0, 20.0, 80.0, 80.0))], frame_idx=0)
    assert len(out0) == 1
    tid = out0[0].track_id

    # Missed 1st & 2nd detection updates -> kept alive.
    out1 = tracker.update([], frame_idx=1)
    assert len(out1) == 1 and out1[0].track_id == tid
    out2 = tracker.update([], frame_idx=2)
    assert len(out2) == 1 and out2[0].track_id == tid

    # Missed 3rd detection update (age=3 > max_age=2) -> pruned.
    out3 = tracker.update([], frame_idx=3)
    assert out3 == []


def test_tracker_predict_returns_active_tracks_for_skipped_frames() -> None:
    tracker = TemporalTracker(max_age=2)
    tracker.update([_det("license_plate", (50.0, 60.0, 150.0, 100.0))], frame_idx=0)

    predicted = tracker.predict(frame_idx=1)
    assert len(predicted) == 1
    assert predicted[0].frame_idx == 1
    assert predicted[0].track_id == 1
    assert predicted[0].bbox == (50.0, 60.0, 150.0, 100.0)


def test_tracker_does_not_merge_different_categories() -> None:
    tracker = TemporalTracker(iou_threshold=0.30, max_age=2)
    out = tracker.update(
        [
            _det("face", (10.0, 10.0, 110.0, 110.0)),
            _det("nik", (15.0, 20.0, 105.0, 45.0)),
        ],
        frame_idx=0,
    )
    assert len(out) == 2
    assert {item.track_id for item in out} == {1, 2}
    assert {item.category for item in out} == {"face", "nik"}


def test_tracker_reset_and_parameter_validation() -> None:
    tracker = TemporalTracker()
    tracker.update([_det("face", (0.0, 0.0, 40.0, 40.0))], frame_idx=0)
    tracker.reset()
    assert tracker.predict(frame_idx=1) == []

    with pytest.raises(ValueError):
        TemporalTracker(ema_alpha=0.0)
