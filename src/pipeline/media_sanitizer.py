"""Media loading, EXIF orientation handling, and metadata stripping utilities."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

_JPEG_SUFFIXES = {".jpg", ".jpeg"}


def image_has_metadata(image_path: str | Path) -> bool:
    """Return True if an image file carries non-empty EXIF or text metadata."""
    with Image.open(image_path) as img:
        if len(img.getexif()) > 0:
            return True
        ignored_keys = {"jfif", "jfif_version", "jfif_unit", "jfif_density", "dpi", "compression"}
        extra_keys = {key for key in img.info if key not in ignored_keys}
        return len(extra_keys) > 0


def load_image_bgr(image_path: str | Path) -> tuple[np.ndarray, bool]:
    """Load an image file into a NumPy array with EXIF orientation baked in.

    Returns ``(frame, had_metadata)`` where ``frame`` is 2D (grayscale),
    3-channel BGR, or 4-channel BGRA.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Input image not found: '{path}'")

    had_metadata = image_has_metadata(path)
    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img)
        if transposed.mode == "L":
            return np.asarray(transposed), had_metadata
        if transposed.mode == "RGBA" or (
            transposed.mode == "P" and "transparency" in transposed.info
        ):
            rgba = transposed.convert("RGBA")
            return cv2.cvtColor(np.asarray(rgba), cv2.COLOR_RGBA2BGRA), had_metadata
        rgb = transposed.convert("RGB")
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), had_metadata


def save_sanitized_image(
    frame: np.ndarray,
    output_path: str | Path,
    *,
    strip_exif: bool = True,
    quality: int = 95,
) -> Path:
    """Write an image array to disk without EXIF, GPS, or ancillary metadata."""
    if frame.size == 0 or frame.ndim not in (2, 3):
        raise ValueError("Frame must be a non-empty 2D or 3D image array")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if frame.ndim == 2:
        pil_img = Image.fromarray(frame, mode="L")
    elif frame.shape[2] == 4:
        rgba = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGBA)
        pil_img = Image.fromarray(rgba, mode="RGBA")
    elif frame.shape[2] == 3:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb, mode="RGB")
    else:
        raise ValueError(f"Unsupported image channel count: {frame.shape[2]}")

    if out_path.suffix.lower() in _JPEG_SUFFIXES and pil_img.mode not in ("RGB", "L"):
        pil_img = pil_img.convert("RGB")

    # Recreating from raw bytes guarantees no inherited info/EXIF/ICC blocks when stripping.
    clean_img = (
        Image.frombytes(pil_img.mode, pil_img.size, pil_img.tobytes())
        if strip_exif
        else pil_img
    )

    save_kwargs: dict[str, object] = {}
    if out_path.suffix.lower() in _JPEG_SUFFIXES:
        save_kwargs["quality"] = quality

    clean_img.save(out_path, **save_kwargs)
    return out_path
