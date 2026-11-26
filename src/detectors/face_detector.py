"""Face detector supporting OpenCV YuNet ONNX and Ultralytics YOLO backends."""

import logging
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from src.detectors.base import (
    BaseDetector,
    ensure_bgr,
    make_detection_box,
    resize_for_inference,
    scale_bbox_to_original,
    validate_frame,
)
from src.detectors.yolo_detector import YoloVisionDetector
from src.schemas import DetectionBox

logger = logging.getLogger(__name__)

FaceBackend = Literal["auto", "yunet", "yolo"]

DEFAULT_FACE_WEIGHTS: tuple[Path, ...] = (
    Path("models/yolov8n-face.pt"),
    Path("models/yolo11n-face.pt"),
    Path("models/face_detection_yunet_2023mar.onnx"),
)


def _infer_backend_from_path(path: Path) -> Literal["yunet", "yolo"]:
    suffix = path.suffix.lower()
    if suffix == ".onnx" and "yolo" not in path.stem.lower():
        return "yunet"
    return "yolo"


class FaceDetector(BaseDetector):
    """Detect faces using YuNet (ONNX) or YOLO (CUDA FP16 / CPU)."""

    category = "face"
    source = "vision"

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        backend: FaceBackend = "auto",
        device: str = "cuda:0",
        half_precision: bool = True,
        max_infer_side: int = 1280,
        default_confidence: float = 0.45,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
        allow_missing: bool = False,
        yunet_model: Any | None = None,
        yolo_model: Any | None = None,
    ) -> None:
        self.device = device
        self.half_precision = half_precision
        self.max_infer_side = max_infer_side
        self.default_confidence = default_confidence
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.allow_missing = allow_missing

        self.model_path = self._resolve_model_path(model_path, backend)
        self.backend = self._resolve_backend(backend, self.model_path, yunet_model, yolo_model)
        self._yunet = yunet_model
        self._yolo_detector: YoloVisionDetector | None = None
        self._missing_warned = False

        if self.backend == "yolo" and (yolo_model is not None or self.model_path is not None):
            self._yolo_detector = YoloVisionDetector(
                category="face",
                model_path=self.model_path or Path("models/yolov8n-face.pt"),
                device=device,
                half_precision=half_precision,
                max_infer_side=max_infer_side,
                default_confidence=default_confidence,
                allow_missing=allow_missing,
                model=yolo_model,
            )

    @staticmethod
    def _resolve_model_path(model_path: str | Path | None, backend: FaceBackend) -> Path | None:
        if model_path is not None:
            return Path(model_path)
        for candidate in DEFAULT_FACE_WEIGHTS:
            if backend != "auto" and _infer_backend_from_path(candidate) != backend:
                continue
            if candidate.exists():
                return candidate
        if backend == "yunet":
            return Path("models/face_detection_yunet_2023mar.onnx")
        if backend == "yolo":
            return Path("models/yolov8n-face.pt")
        return DEFAULT_FACE_WEIGHTS[0]

    @staticmethod
    def _resolve_backend(
        backend: FaceBackend,
        resolved_path: Path | None,
        yunet_model: Any | None,
        yolo_model: Any | None,
    ) -> Literal["yunet", "yolo"]:
        if yunet_model is not None:
            return "yunet"
        if yolo_model is not None:
            return "yolo"
        if backend in ("yunet", "yolo"):
            return backend
        if resolved_path is not None:
            return _infer_backend_from_path(resolved_path)
        return "yolo"

    def _load_yunet(self, input_size: tuple[int, int]) -> Any | None:
        if self._yunet is not None:
            self._yunet.setInputSize(input_size)
            return self._yunet

        if self.model_path is None or not self.model_path.exists():
            if self.allow_missing:
                if not self._missing_warned:
                    logger.warning(
                        "YuNet weights not found at %s; returning empty detections",
                        self.model_path,
                    )
                    self._missing_warned = True
                return None
            raise FileNotFoundError(
                f"YuNet face weights not found at '{self.model_path}'"
            )

        self._yunet = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            input_size,
            self.default_confidence,
            self.nms_threshold,
            self.top_k,
        )
        return self._yunet

    def _detect_yunet(
        self,
        frame: np.ndarray,
        *,
        frame_idx: int,
        conf: float,
    ) -> list[DetectionBox]:
        orig_w, orig_h = validate_frame(frame)
        bgr = ensure_bgr(frame)
        infer_frame, scale_x, scale_y = resize_for_inference(bgr, max_side=self.max_infer_side)
        infer_h, infer_w = infer_frame.shape[:2]

        detector = self._load_yunet((infer_w, infer_h))
        if detector is None:
            return []

        if hasattr(detector, "setScoreThreshold"):
            detector.setScoreThreshold(conf)

        _, raw_faces = detector.detect(infer_frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        detections: list[DetectionBox] = []
        for row in raw_faces:
            x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[-1])
            if score < conf or w <= 0 or h <= 0:
                continue

            mapped = scale_bbox_to_original(
                (x, y, x + w, y + h),
                scale_x=scale_x,
                scale_y=scale_y,
                orig_width=orig_w,
                orig_height=orig_h,
            )
            if mapped is None:
                continue

            detections.append(
                make_detection_box(
                    category=self.category,
                    source=self.source,
                    bbox=mapped,
                    confidence=score,
                    frame_idx=frame_idx,
                )
            )
        return detections

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_idx: int = 0,
        confidence_threshold: float | None = None,
    ) -> list[DetectionBox]:
        conf = self.default_confidence if confidence_threshold is None else confidence_threshold
        if self.backend == "yunet":
            return self._detect_yunet(frame, frame_idx=frame_idx, conf=conf)
        if self._yolo_detector is None:
            return []
        return self._yolo_detector.detect(
            frame,
            frame_idx=frame_idx,
            confidence_threshold=conf,
        )
