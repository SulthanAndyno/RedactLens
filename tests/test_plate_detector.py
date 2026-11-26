"""Unit tests for PlateDetector."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.detectors.plate_detector import PlateDetector


class _StubBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.xyxy)


class _StubPlateModel:
    def __init__(self) -> None:
        self.xyxy = np.array([[100.0, 200.0, 220.0, 240.0], [10.0, 10.0, 60.0, 60.0]])
        self.conf = np.array([0.89, 0.92])
        self.cls = np.array([0.0, 1.0])

    def predict(self, **_kwargs: object) -> list[SimpleNamespace]:
        boxes = _StubBoxes(self.xyxy, self.conf, self.cls)
        return [SimpleNamespace(boxes=boxes, names={0: "license_plate", 1: "motorcycle"})]


def test_plate_detector_outputs_license_plate_category() -> None:
    detector = PlateDetector(
        device="cpu",
        target_class_names=["license_plate"],
        model=_StubPlateModel(),
    )
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    detections = detector.detect(frame, frame_idx=1)

    assert len(detections) == 1
    assert detections[0].category == "license_plate"
    assert detections[0].source == "vision"
    assert detections[0].frame_idx == 1
    assert detections[0].bbox == (100.0, 200.0, 220.0, 240.0)


def test_plate_detector_single_class_default_accepts_all_classes() -> None:
    detector = PlateDetector(device="cpu", model=_StubPlateModel())
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert len(detections) == 2
    assert all(d.category == "license_plate" for d in detections)


def test_plate_detector_missing_weights_behavior(tmp_path) -> None:
    missing = tmp_path / "plate_missing.pt"
    strict_det = PlateDetector(model_path=missing, allow_missing=False)
    lenient_det = PlateDetector(model_path=missing, allow_missing=True)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(FileNotFoundError, match="license_plate"):
        strict_det.detect(frame)

    assert lenient_det.detect(frame) == []
