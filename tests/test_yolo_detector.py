"""Unit tests for YoloVisionDetector and frame channel normalization."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.detectors.base import ensure_bgr
from src.detectors.yolo_detector import YoloVisionDetector


class _StubYoloModel:
    """In-memory YOLO stub capturing inference kwargs and returning fake boxes."""

    def __init__(
        self,
        *,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[float],
        names: dict[int, str] | None = None,
    ) -> None:
        self._xyxy = np.array(xyxy, dtype=np.float32)
        self._conf = np.array(conf, dtype=np.float32)
        self._cls = np.array(cls, dtype=np.float32)
        self._names = names or {0: "face"}
        self.calls: list[dict[str, object]] = []

    def predict(self, **kwargs: object) -> list[SimpleNamespace]:
        self.calls.append(kwargs)
        result_boxes = _StubBoxes(self._xyxy, self._conf, self._cls)
        return [SimpleNamespace(boxes=result_boxes, names=self._names)]


class _StubBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.xyxy)


def test_ensure_bgr_converts_grayscale_and_bgra() -> None:
    gray = np.zeros((20, 30), dtype=np.uint8)
    bgra = np.zeros((20, 30, 4), dtype=np.uint8)

    assert ensure_bgr(gray).shape == (20, 30, 3)
    assert ensure_bgr(bgra).shape == (20, 30, 3)


def test_yolo_detector_raises_or_skips_when_weights_missing(tmp_path) -> None:
    missing = tmp_path / "missing.pt"
    strict_det = YoloVisionDetector(category="face", model_path=missing, allow_missing=False)
    lenient_det = YoloVisionDetector(category="face", model_path=missing, allow_missing=True)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(FileNotFoundError, match="not found"):
        strict_det.detect(frame)

    assert lenient_det.detect(frame) == []


def test_yolo_detector_scales_coordinates_and_filters_classes_and_conf() -> None:
    # Input is 2560x1440, resized to max_side=1280 => scale_x = 2.0, scale_y = 2.0.
    stub = _StubYoloModel(
        xyxy=[
            [10.0, 20.0, 60.0, 80.0],
            [100.0, 100.0, 150.0, 150.0],
            [200.0, 200.0, 260.0, 260.0],
        ],
        conf=[0.91, 0.20, 0.88],
        cls=[0, 0, 1],
        names={0: "license_plate", 1: "car"},
    )
    detector = YoloVisionDetector(
        category="license_plate",
        model_path="unused.pt",
        device="cpu",
        half_precision=True,
        max_infer_side=1280,
        target_class_names=["license_plate"],
        model=stub,
    )

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    detections = detector.detect(frame, frame_idx=4, confidence_threshold=0.50)

    assert len(stub.calls) == 1
    assert stub.calls[0]["half"] is False
    assert stub.calls[0]["source"].shape == (720, 1280, 3)

    assert len(detections) == 1
    det = detections[0]
    assert det.category == "license_plate"
    assert det.frame_idx == 4
    assert det.bbox == (20.0, 40.0, 120.0, 160.0)
    assert det.confidence == pytest.approx(0.91, abs=1e-4)
