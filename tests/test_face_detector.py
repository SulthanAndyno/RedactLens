"""Unit tests for FaceDetector across YuNet and YOLO backends."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.detectors.face_detector import FaceDetector


class _StubYuNet:
    """Minimal YuNet stub mimicking OpenCV FaceDetectorYN output rows."""

    def __init__(self, rows: np.ndarray | None) -> None:
        self._rows = rows
        self.input_sizes: list[tuple[int, int]] = []
        self.score_thresholds: list[float] = []

    def setInputSize(self, size: tuple[int, int]) -> None:
        self.input_sizes.append(size)

    def setScoreThreshold(self, threshold: float) -> None:
        self.score_thresholds.append(threshold)

    def detect(self, _image: np.ndarray) -> tuple[int, np.ndarray | None]:
        return 1, self._rows


class _StubYoloFaceModel:
    def __init__(self) -> None:
        self.xyxy = np.array([[50.0, 60.0, 150.0, 180.0]], dtype=np.float32)
        self.conf = np.array([0.93], dtype=np.float32)
        self.cls = np.array([0.0], dtype=np.float32)

    def predict(self, **_kwargs: object) -> list[SimpleNamespace]:
        boxes = SimpleNamespace(xyxy=self.xyxy, conf=self.conf, cls=self.cls)
        # Provide __len__ via simple wrapper.
        return [SimpleNamespace(boxes=_SizedBoxes(boxes), names={0: "face"})]


class _SizedBoxes:
    def __init__(self, inner: SimpleNamespace) -> None:
        self.xyxy = inner.xyxy
        self.conf = inner.conf
        self.cls = inner.cls

    def __len__(self) -> int:
        return len(self.xyxy)


def test_face_detector_yunet_converts_xywh_and_scales_coords() -> None:
    # 2560x1440 scaled to max_side=1280 => 1280x720 (scale = 2.0).
    # YuNet row format: [x, y, w, h, ...landmarks..., score]
    rows = np.array(
        [
            [20.0, 30.0, 40.0, 50.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.88],
            [10.0, 10.0, 20.0, 20.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.25],
        ],
        dtype=np.float32,
    )
    stub_yunet = _StubYuNet(rows)
    detector = FaceDetector(
        backend="yunet",
        max_infer_side=1280,
        yunet_model=stub_yunet,
    )

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    detections = detector.detect(frame, frame_idx=2, confidence_threshold=0.50)

    assert stub_yunet.input_sizes == [(1280, 720)]
    assert stub_yunet.score_thresholds == [0.50]
    assert len(detections) == 1
    assert detections[0].category == "face"
    assert detections[0].frame_idx == 2
    assert detections[0].bbox == (40.0, 60.0, 120.0, 160.0)
    assert detections[0].confidence == pytest.approx(0.88, abs=1e-4)


def test_face_detector_yunet_handles_no_faces() -> None:
    detector = FaceDetector(backend="yunet", yunet_model=_StubYuNet(None))
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    assert detector.detect(frame) == []


def test_face_detector_yolo_backend_and_auto_resolution(tmp_path) -> None:
    yunet_path = tmp_path / "face_detection_yunet_2023mar.onnx"
    yunet_path.touch()
    auto_det = FaceDetector(model_path=yunet_path, allow_missing=True)
    assert auto_det.backend == "yunet"

    yolo_det = FaceDetector(
        backend="yolo",
        device="cpu",
        yolo_model=_StubYoloFaceModel(),
    )
    detections = yolo_det.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].category == "face"
    assert detections[0].bbox == (50.0, 60.0, 150.0, 180.0)


def test_face_detector_missing_yunet_weights_behavior(tmp_path) -> None:
    missing = tmp_path / "missing_yunet.onnx"
    strict_det = FaceDetector(model_path=missing, backend="yunet", allow_missing=False)
    lenient_det = FaceDetector(model_path=missing, backend="yunet", allow_missing=True)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(FileNotFoundError, match="not found"):
        strict_det.detect(frame)

    assert lenient_det.detect(frame) == []
