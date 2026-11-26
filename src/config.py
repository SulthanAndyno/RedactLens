"""Application settings and built-in redaction presets."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.schemas import BlurType, PresetDefinition, RedactionConfig


class AppSettings(BaseSettings):
    """Environment-backed runtime settings tuned for RTX 3050 4GB VRAM."""

    vision_device: str = "cuda:0"
    vision_half_precision: bool = True
    ocr_device: str = "cpu"
    max_vision_infer_side: int = Field(default=1280, ge=320)
    max_ocr_infer_side: int = Field(default=1600, ge=320)

    video_detect_interval: int = Field(default=2, ge=1)
    ocr_keyframe_interval: int = Field(default=5, ge=1)
    tracker_max_age: int = Field(default=5, ge=0)
    output_video_codec: str = "libx264"

    default_blur_type: BlurType = "mosaic"
    default_intensity: int = Field(default=18, ge=4, le=60)
    default_padding_ratio: float = Field(default=0.12, ge=0.0, le=0.40)
    default_confidence_threshold: float = Field(default=0.45, ge=0.15, le=0.95)

    db_path: Path = Path("data/app.db")
    output_dir: Path = Path("data/outputs")
    temp_dir: Path = Path("data/temp")
    max_upload_mb: int = Field(default=150, ge=1)
    max_video_seconds: int = Field(default=120, ge=1)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


BUILTIN_PRESETS: dict[str, PresetDefinition] = {
    "preset_medsos": PresetDefinition(
        id="preset_medsos",
        name="MedSos Aman",
        description="Cocok untuk foto jalanan dan dokumentasi acara.",
        default_config=RedactionConfig(
            blur_type="mosaic",
            intensity=18,
            targets=["face", "license_plate"],
        ),
    ),
    "preset_dokumen": PresetDefinition(
        id="preset_dokumen",
        name="Dokumen Ketat",
        description="Cocok untuk screenshot transaksi atau dokumen identitas.",
        default_config=RedactionConfig(
            blur_type="solid_box",
            intensity=18,
            padding_ratio=0.15,
            targets=["face", "nik", "phone", "email", "bank_card"],
        ),
    ),
    "preset_dashcam": PresetDefinition(
        id="preset_dashcam",
        name="Dashcam / Video Jalan",
        description="Mengaktifkan tracker video lebih panjang untuk kendaraan bergerak.",
        default_config=RedactionConfig(
            blur_type="gaussian_blur",
            intensity=25,
            video_detect_interval=2,
            tracker_max_age=6,
            targets=["face", "license_plate"],
        ),
    ),
}


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings loaded from environment."""
    return AppSettings()


def default_redaction_config(settings: AppSettings | None = None) -> RedactionConfig:
    """Build default RedactionConfig derived from AppSettings."""
    cfg = settings or get_settings()
    return RedactionConfig(
        blur_type=cfg.default_blur_type,
        intensity=cfg.default_intensity,
        padding_ratio=cfg.default_padding_ratio,
        confidence_threshold=cfg.default_confidence_threshold,
        video_detect_interval=cfg.video_detect_interval,
        ocr_keyframe_interval=cfg.ocr_keyframe_interval,
        tracker_max_age=cfg.tracker_max_age,
    )


def get_preset(preset_id: str) -> RedactionConfig:
    """Return a copy of the requested built-in preset configuration."""
    preset = BUILTIN_PRESETS.get(preset_id)
    if preset is None:
        available = ", ".join(sorted(BUILTIN_PRESETS))
        raise KeyError(f"Unknown preset '{preset_id}'. Available presets: {available}")
    return preset.default_config.model_copy(deep=True)
