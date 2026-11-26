"""Shared Ultralytics YOLO visual detector tuned for RTX 3050 (4 GB VRAM)."""

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.detectors.base import (
    BaseDetector,
    ensure_bgr,
    make_detection_box,
    resize_for_inference,
    scale_bbox_to_original,
    validate_frame,
)
from src.schemas import DetectionBox, PIITarget

logger = logging.getLogger(__name__)


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch Tensor or array-like object into a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def resolve_device(requested_device: str) -> str:
    """Fallback cleanly to CPU when CUDA is requested but unavailable."""
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested (%s) but unavailable; falling back to cpu", requested_device)
        return "cpu"
    return requested_device


class YoloVisionDetector(BaseDetector):
    """Generic YOLO-based detector with adaptive scaling and FP16 CUDA support."""

    source = "vision"

    def __init__(
        self,
        *,
        category: PIITarget,
        model_path: str | Path,
        device: str = "cuda:0",
        half_precision: bool = True,
        max_infer_side: int = 1280,
        default_confidence: float = 0.45,
        target_class_ids: Iterable[int] | None = None,
        target_class_names: Iterable[str] | None = None,
        allow_missing: bool = False,
        model: Any | None = None,
    ) -> None:
        self.category = category
        self.model_path = Path(model_path)
        self.device = resolve_device(device)
        self.half_precision = half_precision
        self.max_infer_side = max_infer_side
        self.default_confidence = default_confidence
        self.target_class_ids = set(target_class_ids) if target_class_ids is not None else None
        self.target_class_names = (
            {name.strip().lower() for name in target_class_names}
            if target_class_names is not None
            else None
        )
        self.allow_missing = allow_missing
        self._model = model
        self._missing_warned = False

    def _use_half(self) -> bool:
        return self.half_precision and self.device.startswith("cuda")

    def _load_model(self) -> Any | None:
        if self._model is not None:
            return self._model

        if not self.model_path.exists():
            if self.allow_missing:
                if not self._missing_warned:
                    logger.warning(
                        "Model weights not found at %s; %s detector returning empty detections",
                        self.model_path,
                        self.category,
                    )
                    self._missing_warned = True
                return None
            raise FileNotFoundError(
                f"YOLO weights for '{self.category}' not found at '{self.model_path}'"
            )

        from ultralytics import YOLO

        self._model = YOLO(str(self.model_path))
        return self._model

    def _matches_target_class(self, cls_id: int, names: dict[int, str] | None) -> bool:
        if self.target_class_ids is not None and cls_id not in self.target_class_ids:
            return False
        if self.target_class_names is not None and names:
            cls_name = str(names.get(cls_id, "")).strip().lower()
            return cls_name in self.target_class_names
        return True

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_idx: int = 0,
        confidence_threshold: float | None = None,
    ) -> list[DetectionBox]:
        orig_w, orig_h = validate_frame(frame)
        model = self._load_model()
        if model is None:
            return []

        conf = self.default_confidence if confidence_threshold is None else confidence_threshold
        bgr = ensure_bgr(frame)
        infer_frame, scale_x, scale_y = resize_for_inference(bgr, max_side=self.max_infer_side)

        results = model.predict(
            source=infer_frame,
            conf=conf,
            device=self.device,
            half=self._use_half(),
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = _to_numpy(boxes.xyxy)
        conf_arr = _to_numpy(boxes.conf)
        cls_arr = _to_numpy(boxes.cls)
        names: dict[int, str] | None = getattr(result, "names", None)

        detections: list[DetectionBox] = []
        for raw_box, raw_conf, raw_cls in zip(xyxy_arr, conf_arr, cls_arr, strict=True):
            score = float(raw_conf)
            if score < conf:
                continue
            cls_id = int(raw_cls)
            if not self._matches_target_class(cls_id, names):
                continue

            mapped = scale_bbox_to_original(
                raw_box.tolist(),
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
