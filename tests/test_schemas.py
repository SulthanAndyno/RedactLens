"""Unit tests for schemas, Zero-PII enforcement, settings, and presets."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.config import BUILTIN_PRESETS, AppSettings, default_redaction_config, get_preset
from src.schemas import (
    AuditLogReport,
    CategorySummary,
    DetectionBox,
    ManualOverrideRequest,
    MediaAuditMetadata,
    RedactionConfig,
)


def test_redaction_config_defaults_and_deduplication() -> None:
    cfg = RedactionConfig(targets=["face", "nik", "face", "phone"])
    assert cfg.blur_type == "mosaic"
    assert cfg.targets == ["face", "nik", "phone"]


@pytest.mark.parametrize("bad_intensity", [3, 61])
def test_redaction_config_rejects_invalid_intensity(bad_intensity: int) -> None:
    with pytest.raises(ValidationError):
        RedactionConfig(intensity=bad_intensity)


def test_redaction_config_requires_non_empty_targets() -> None:
    with pytest.raises(ValidationError):
        RedactionConfig(targets=[])


def test_detection_box_forbids_raw_text_and_invalid_bbox() -> None:
    with pytest.raises(ValidationError):
        DetectionBox(
            id="det_1",
            category="nik",
            source="ocr",
            bbox=(10.0, 10.0, 100.0, 40.0),
            confidence=0.9,
            raw_text="3273011205990001",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        DetectionBox(
            id="det_2",
            category="face",
            source="vision",
            bbox=(100.0, 20.0, 50.0, 80.0),
            confidence=0.9,
        )


def test_audit_log_report_roundtrip_json() -> None:
    box = DetectionBox(
        id="det_001",
        frame_idx=0,
        track_id=1,
        category="face",
        source="vision",
        bbox=(412.0, 148.5, 520.0, 286.0),
        confidence=0.92,
    )
    report = AuditLogReport(
        job_id="job_test_001",
        created_at=datetime(2026, 11, 26, 8, 15, tzinfo=UTC),
        media=MediaAuditMetadata(
            filename="sample.jpg",
            media_type="image",
            resolution="1920x1080",
            total_frames=1,
            exif_stripped=True,
            audio_preserved=False,
            processing_time_ms=125.4,
        ),
        config_applied=RedactionConfig(),
        summary_by_category={
            "face": CategorySummary(
                total_detected=1,
                total_redacted=1,
                total_overridden=0,
                avg_confidence=0.92,
            )
        },
        detections=[box],
    )
    parsed = AuditLogReport.model_validate_json(report.model_dump_json())
    assert parsed.job_id == "job_test_001"
    assert len(parsed.detections) == 1
    assert parsed.detections[0].bbox == (412.0, 148.5, 520.0, 286.0)


def test_manual_override_request_validates_manual_boxes() -> None:
    req = ManualOverrideRequest(
        toggles=[{"detection_id": "det_1", "is_redacted": False}],
        manual_boxes=[{"frame_idx": 0, "bbox": (10.0, 20.0, 80.0, 60.0)}],
    )
    assert req.toggles[0].is_redacted is False
    assert req.manual_boxes[0].category == "custom"


def test_settings_and_builtin_presets() -> None:
    settings = AppSettings(_env_file=None)
    assert settings.vision_device == "cuda:0"
    assert settings.ocr_device == "cpu"

    default_cfg = default_redaction_config(settings)
    assert default_cfg.intensity == settings.default_intensity

    assert set(BUILTIN_PRESETS) == {"preset_medsos", "preset_dokumen", "preset_dashcam"}
    dokumen_cfg = get_preset("preset_dokumen")
    assert dokumen_cfg.blur_type == "solid_box"
    assert "nik" in dokumen_cfg.targets

    with pytest.raises(KeyError):
        get_preset("preset_tidak_ada")
