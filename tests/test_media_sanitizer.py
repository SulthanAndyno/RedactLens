"""Unit tests for EXIF orientation baking and image metadata stripping."""

import numpy as np
from PIL import Image, PngImagePlugin

from src.pipeline.media_sanitizer import (
    image_has_metadata,
    load_image_bgr,
    save_sanitized_image,
)


def test_load_and_save_strips_exif_and_preserves_orientation(tmp_path) -> None:
    src_path = tmp_path / "portrait_with_exif.jpg"
    out_path = tmp_path / "sanitized.jpg"

    # Build a 40x20 image tagged Orientation=6 (90 deg CW rotation -> becomes 20x40).
    raw = Image.new("RGB", (40, 20), color=(20, 120, 220))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation
    exif[0x010F] = "SecretPhoneBrand"  # Make
    exif[0x010E] = "Private GPS Location"  # ImageDescription
    raw.save(src_path, exif=exif.tobytes(), quality=95)

    assert image_has_metadata(src_path) is True

    frame, had_metadata = load_image_bgr(src_path)
    assert had_metadata is True
    # After exif_transpose, 40x20 becomes height=40, width=20.
    assert frame.shape == (40, 20, 3)

    saved = save_sanitized_image(frame, out_path, strip_exif=True)
    assert saved == out_path
    assert image_has_metadata(saved) is False


def test_save_sanitized_image_strips_png_text_chunks_and_converts_bgra_to_jpeg(tmp_path) -> None:
    src_png = tmp_path / "secret_meta.png"
    out_png = tmp_path / "clean.png"
    out_jpg = tmp_path / "clean.jpg"

    img = Image.new("RGBA", (32, 24), color=(10, 20, 30, 255))
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Author", "SensitiveUser")
    img.save(src_png, pnginfo=pnginfo)

    assert image_has_metadata(src_png) is True

    frame, had_metadata = load_image_bgr(src_png)
    assert had_metadata is True
    assert frame.shape == (24, 32, 4)

    save_sanitized_image(frame, out_png, strip_exif=True)
    assert image_has_metadata(out_png) is False

    save_sanitized_image(frame, out_jpg, strip_exif=True)
    assert out_jpg.exists()
    assert image_has_metadata(out_jpg) is False


def test_save_sanitized_image_supports_grayscale(tmp_path) -> None:
    gray = np.full((16, 20), 128, dtype=np.uint8)
    out_png = tmp_path / "gray.png"

    save_sanitized_image(gray, out_png, strip_exif=True)
    loaded, had_metadata = load_image_bgr(out_png)
    assert had_metadata is False
    assert loaded.shape == (16, 20)
