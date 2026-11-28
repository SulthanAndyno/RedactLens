"""Unit tests for EXIF orientation baking, image metadata stripping, and FFmpeg video tools."""

import shutil
import subprocess

import cv2
import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from src.pipeline.media_sanitizer import (
    finalize_video_with_ffmpeg,
    image_has_metadata,
    load_image_bgr,
    save_sanitized_image,
    video_has_audio_stream,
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


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg binary not installed")
def test_video_audio_probe_and_ffmpeg_finalize_with_and_without_audio(tmp_path) -> None:
    raw_video = tmp_path / "raw.mp4"
    src_silent = tmp_path / "src_silent.mp4"
    src_with_audio = tmp_path / "src_audio.mp4"
    out_silent = tmp_path / "out_silent.mp4"
    out_audio = tmp_path / "out_audio.mp4"

    writer = cv2.VideoWriter(
        str(raw_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 64),
    )
    for _ in range(5):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    # Copy silent raw video as silent source.
    shutil.copy(raw_video, src_silent)
    assert video_has_audio_stream(src_silent) is False

    # Create a short video containing a synthetic sine audio track.
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_video),
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.5",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(src_with_audio),
        ],
        check=True,
        capture_output=True,
    )
    assert video_has_audio_stream(src_with_audio) is True

    res_silent, audio_flag_silent = finalize_video_with_ffmpeg(
        raw_video, src_silent, out_silent, preserve_audio=True
    )
    assert res_silent.exists()
    assert audio_flag_silent is False
    assert video_has_audio_stream(out_silent) is False

    res_audio, audio_flag_audio = finalize_video_with_ffmpeg(
        raw_video, src_with_audio, out_audio, preserve_audio=True
    )
    assert res_audio.exists()
    assert audio_flag_audio is True
    assert video_has_audio_stream(out_audio) is True
