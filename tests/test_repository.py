"""Unit tests for RedactionRepository CRUD, overrides, and cascade deletes."""

from datetime import datetime

import pytest

from src.schemas import (
    AuditLogReport,
    CategorySummary,
    DetectionBox,
    JobResponse,
    ManualBoxInput,
    ManualOverrideRequest,
    MediaAuditMetadata,
    RedactionConfig,
    ToggleOverride,
)
from src.storage.repository import RedactionRepository


def _sample_job_and_audit(job_id: str = "job_repo_01") -> tuple[JobResponse, AuditLogReport]:
    cfg = RedactionConfig(blur_type="mosaic", targets=["face", "nik"])
    dets = [
        DetectionBox(
            id="face_1",
            frame_idx=0,
            category="face",
            source="vision",
            bbox=(10.0, 10.0, 80.0, 80.0),
            confidence=0.92,
            is_redacted=True,
        ),
        DetectionBox(
            id="nik_1",
            frame_idx=0,
            category="nik",
            source="ocr",
            bbox=(100.0, 20.0, 260.0, 45.0),
            confidence=0.88,
            is_redacted=True,
        ),
    ]
    summaries = {
        "face": CategorySummary(
            total_detected=1, total_redacted=1, total_overridden=0, avg_confidence=0.92
        ),
        "nik": CategorySummary(
            total_detected=1, total_redacted=1, total_overridden=0, avg_confidence=0.88
        ),
    }
    job = JobResponse(
        job_id=job_id,
        status="done",
        media_type="image",
        output_path="data/outputs/sample_safe.jpg",
        detections=dets,
        summary_by_category=summaries,
    )
    audit = AuditLogReport(
        job_id=job_id,
        created_at=datetime.now().astimezone(),
        media=MediaAuditMetadata(
            filename="sample.jpg",
            media_type="image",
            resolution="640x480",
            total_frames=1,
            fps=None,
            exif_stripped=True,
            audio_preserved=False,
            processing_time_ms=120.5,
        ),
        config_applied=cfg,
        summary_by_category=summaries,
        detections=dets,
    )
    return job, audit


def test_repository_lists_presets_and_persists_completed_job(tmp_path) -> None:
    repo = RedactionRepository(tmp_path / "app.db")
    presets = repo.list_presets()
    assert {p.id for p in presets} == {"preset_medsos", "preset_dokumen", "preset_dashcam"}

    job, audit = _sample_job_and_audit()
    repo.save_completed_job(
        job,
        audit,
        input_path="data/samples/sample.jpg",
        preset_id="preset_medsos",
    )

    loaded = repo.get_job("job_repo_01")
    assert loaded is not None
    assert loaded.preset_id == "preset_medsos"
    assert len(loaded.detections) == 2
    assert loaded.summary_by_category["face"].total_redacted == 1

    history = repo.list_jobs()
    assert len(history) == 1
    assert history[0]["id"] == "job_repo_01"


def test_repository_apply_overrides_updates_toggles_and_manual_boxes(tmp_path) -> None:
    repo = RedactionRepository(tmp_path / "app.db")
    job, audit = _sample_job_and_audit("job_override_01")
    repo.save_completed_job(job, audit, input_path="data/samples/sample.jpg")

    updated = repo.apply_overrides(
        "job_override_01",
        ManualOverrideRequest(
            toggles=[ToggleOverride(detection_id="face_1", is_redacted=False)],
            manual_boxes=[
                ManualBoxInput(frame_idx=0, category="custom", bbox=(5.0, 5.0, 30.0, 30.0))
            ],
        ),
        new_output_path="data/outputs/sample_override.jpg",
    )

    assert updated.output_path == "data/outputs/sample_override.jpg"
    assert len(updated.detections) == 3
    assert updated.summary_by_category["face"].total_overridden == 1
    assert updated.summary_by_category["face"].total_redacted == 0
    assert updated.summary_by_category["custom"].total_redacted == 1

    with pytest.raises(KeyError):
        repo.apply_overrides("nonexistent_job", ManualOverrideRequest())


def test_repository_delete_job_cascades(tmp_path) -> None:
    repo = RedactionRepository(tmp_path / "app.db")
    job, audit = _sample_job_and_audit("job_del_01")
    repo.save_completed_job(job, audit, input_path="data/samples/sample.jpg")

    assert repo.delete_job("job_del_01") is True
    assert repo.get_job("job_del_01") is None
    assert repo.delete_job("job_del_01") is False
