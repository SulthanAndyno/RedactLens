"""Base detector interface and adaptive inference scaling helpers."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from uuid import uuid4

import cv2
import numpy as np

from src.schemas import DetectionBox, DetectionSource, PIITarget


def validate_frame(frame: np.ndarray) -> tuple[int, int]:
    """Validate an image frame and return ``(width, height)``."""
    if frame.size == 0 or frame.ndim not in (2, 3):
        raise ValueError("Frame must be a non-empty 2D (grayscale) or 3D (color) image array")
    height, width = frame.shape[:2]
    return width, height


def ensure_bgr(frame: np.ndarray) -> np.ndarray:
    """Convert grayscale or 4-channel BGRA frames to 3-channel BGR."""
    validate_frame(frame)
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    channels = frame.shape[2]
    if channels == 3:
        return frame
    if channels == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if channels == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported channel count: {channels}")


def resize_for_inference(
    frame: np.ndarray,
    max_side: int = 1280,
) -> tuple[np.ndarray, float, float]:
    """Downscale a frame proportionally so its longest edge is at most ``max_side``.

    Returns ``(infer_frame, scale_x, scale_y)`` where multiplying detection
    coordinates on ``infer_frame`` by ``(scale_x, scale_y)`` maps them back to
    the original resolution.
    """
    if max_side < 64:
        raise ValueError("max_side must be at least 64 pixels")

    orig_w, orig_h = validate_frame(frame)
    longest = max(orig_w, orig_h)
    if longest <= max_side:
        return frame, 1.0, 1.0

    ratio = max_side / float(longest)
    new_w = max(1, round(orig_w * ratio))
    new_h = max(1, round(orig_h * ratio))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, orig_w / float(new_w), orig_h / float(new_h)


def scale_bbox_to_original(
    bbox: Sequence[float],
    scale_x: float,
    scale_y: float,
    orig_width: int,
    orig_height: int,
) -> tuple[float, float, float, float] | None:
    """Project an inference-space bbox back to original image dimensions and clamp."""
    if len(bbox) != 4:
        raise ValueError("bbox must contain exactly 4 coordinates (x1, y1, x2, y2)")

    x1 = max(0.0, min(float(orig_width), float(bbox[0]) * scale_x))
    y1 = max(0.0, min(float(orig_height), float(bbox[1]) * scale_y))
    x2 = max(0.0, min(float(orig_width), float(bbox[2]) * scale_x))
    y2 = max(0.0, min(float(orig_height), float(bbox[3]) * scale_y))

    if x2 <= x1 or y2 <= y1:
        return None
    return (round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2))


def make_detection_box(
    *,
    category: PIITarget,
    source: DetectionSource,
    bbox: tuple[float, float, float, float],
    confidence: float,
    frame_idx: int = 0,
    track_id: int | None = None,
) -> DetectionBox:
    """Create a validated Zero-PII ``DetectionBox`` instance."""
    clamped_conf = max(0.0, min(1.0, float(confidence)))
    return DetectionBox(
        id=f"{category}_{uuid4().hex[:8]}",
        frame_idx=frame_idx,
        track_id=track_id,
        category=category,
        source=source,
        bbox=bbox,
        confidence=round(clamped_conf, 4),
        is_redacted=True,
        is_manual=False,
    )


class BaseDetector(ABC):
    """Abstract interface implemented by all visual and OCR PII detectors."""

    category: PIITarget
    source: DetectionSource = "vision"

    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_idx: int = 0,
        confidence_threshold: float | None = None,
    ) -> list[DetectionBox]:
        """Run detection on a single BGR/grayscale frame."""
