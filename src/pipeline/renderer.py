"""ROI redaction renderer supporting mosaic, Gaussian blur, and solid box."""

import math
from collections.abc import Callable, Sequence

import cv2
import numpy as np

from src.schemas import BlurType, DetectionBox, RedactionConfig


def clamp_bbox(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Clamp floating-point bbox coordinates to integer pixel bounds.

    Returns ``None`` if the clamped region has zero or negative area.
    """
    if width <= 0 or height <= 0:
        return None

    x1_f, y1_f, x2_f, y2_f = bbox
    x1 = max(0, min(width, math.floor(x1_f)))
    y1 = max(0, min(height, math.floor(y1_f)))
    x2 = max(0, min(width, math.ceil(x2_f)))
    y2 = max(0, min(height, math.ceil(y2_f)))

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def odd_kernel_size(intensity: int) -> int:
    """Convert a positive intensity value into an odd Gaussian kernel size >= 3."""
    return max(3, int(intensity) | 1)


def _apply_mosaic(roi: np.ndarray, intensity: int) -> np.ndarray:
    """Pixelate an ROI by downscaling and upscaling with nearest-neighbor interpolation."""
    height, width = roi.shape[:2]
    block = max(2, int(intensity))
    # Cap downscaled dimensions so 1px-wide edge slices remain valid for cv2.resize.
    small_w = min(width, max(2, width // block)) if width >= 2 else 1
    small_h = min(height, max(2, height // block)) if height >= 2 else 1

    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def _apply_gaussian_blur(roi: np.ndarray, intensity: int) -> np.ndarray:
    """Blur an ROI using an odd-sized Gaussian kernel."""
    k = odd_kernel_size(intensity)
    if roi.ndim == 3 and roi.shape[2] == 4:
        blurred = roi.copy()
        blurred[..., :3] = cv2.GaussianBlur(roi[..., :3], (k, k), 0)
        return blurred
    return cv2.GaussianBlur(roi, (k, k), 0)


def _apply_solid_box(roi: np.ndarray, _intensity: int) -> np.ndarray:
    """Replace an ROI with an opaque solid black rectangle."""
    out = np.zeros_like(roi)
    if out.ndim == 3 and out.shape[2] == 4:
        out[..., 3] = 255
    return out


_STYLE_RENDERERS: dict[BlurType, Callable[[np.ndarray, int], np.ndarray]] = {
    "mosaic": _apply_mosaic,
    "gaussian_blur": _apply_gaussian_blur,
    "solid_box": _apply_solid_box,
}


def render_redactions(
    frame: np.ndarray,
    detections: Sequence[DetectionBox],
    config: RedactionConfig,
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Render redaction overlays onto a frame for all active detections.

    Only detections with ``is_redacted=True`` are modified. Coordinates are
    clamped safely to the frame dimensions so out-of-bounds boxes never raise
    array slicing errors.
    """
    if frame.size == 0 or frame.ndim not in (2, 3):
        raise ValueError("Frame must be a non-empty 2D (grayscale) or 3D (color) image array")

    output = frame if in_place else frame.copy()
    height, width = output.shape[:2]
    style_fn = _STYLE_RENDERERS[config.blur_type]

    for det in detections:
        if not det.is_redacted:
            continue
        clamped = clamp_bbox(det.bbox, width=width, height=height)
        if clamped is None:
            continue

        x1, y1, x2, y2 = clamped
        roi = output[y1:y2, x1:x2]
        output[y1:y2, x1:x2] = style_fn(roi, config.intensity)

    return output
