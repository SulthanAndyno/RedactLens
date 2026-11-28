"""Media loading, EXIF orientation handling, and metadata stripping utilities."""

import shutil
import subprocess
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


def require_ffmpeg_tools() -> tuple[str, str]:
    """Return resolved paths for ``ffmpeg`` and ``ffprobe`` or raise RuntimeError."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError(
            "Both 'ffmpeg' and 'ffprobe' must be installed and available on PATH"
        )
    return ffmpeg_bin, ffprobe_bin


def video_has_audio_stream(video_path: str | Path) -> bool:
    """Return True if the input video container contains at least one audio stream."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: '{path}'")

    _, ffprobe_bin = require_ffmpeg_tools()
    result = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(result.stdout.strip())


def finalize_video_with_ffmpeg(
    raw_video_path: str | Path,
    source_video_path: str | Path,
    output_path: str | Path,
    *,
    preserve_audio: bool = True,
    strip_metadata: bool = True,
    codec: str = "libx264",
) -> tuple[Path, bool]:
    """Re-encode video to web-safe H.264, strip metadata, and mux original audio if present."""
    raw_path = Path(raw_video_path)
    src_path = Path(source_video_path)
    out_path = Path(output_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Rendered video file not found: '{raw_path}'")
    if not src_path.exists():
        raise FileNotFoundError(f"Source video file not found: '{src_path}'")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin, _ = require_ffmpeg_tools()
    has_audio = preserve_audio and video_has_audio_stream(src_path)

    cmd: list[str] = [ffmpeg_bin, "-y", "-i", str(raw_path)]
    if has_audio:
        cmd.extend(
            ["-i", str(src_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"]
        )
    else:
        cmd.append("-an")

    cmd.extend(["-c:v", codec, "-pix_fmt", "yuv420p"])
    if codec == "libx264":
        cmd.extend(["-movflags", "+faststart"])
    if strip_metadata:
        cmd.extend(["-map_metadata", "-1"])
    cmd.append(str(out_path))

    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_path, has_audio
