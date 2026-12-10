"""End-to-end API tests for FastAPI RedactLens endpoints."""

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import AppSettings
from src.pipeline.orchestrator import RedactionOrchestrator
from src.schemas import RedactionConfig
from src.storage.repository import RedactionRepository


def _build_test_client(tmp_path) -> TestClient:
    settings = AppSettings(
        db_path=tmp_path / "api_test.db",
        output_dir=tmp_path / "outputs",
        temp_dir=tmp_path / "temp",
    )
    repo = RedactionRepository(settings.db_path)
    orchestrator = RedactionOrchestrator(
        settings=settings,
        repository=repo,
        allow_missing_weights=True,
    )
    app = create_app(settings=settings, repository=repo, orchestrator=orchestrator)
    return TestClient(app)


def test_api_health_and_presets(tmp_path) -> None:
    client = _build_test_client(tmp_path)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    presets = client.get("/api/v1/presets")
    assert presets.status_code == 200
    assert {p["id"] for p in presets.json()} == {
        "preset_medsos",
        "preset_dokumen",
        "preset_dashcam",
    }


def test_api_job_lifecycle_redact_override_media_and_audit(tmp_path) -> None:
    client = _build_test_client(tmp_path)

    canvas = np.full((180, 640, 3), 255, dtype=np.uint8)
    cv2.putText(
        canvas,
        "NIK: 3273011205990001",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
    )
    ok, encoded = cv2.imencode(".png", canvas)
    assert ok is True

    cfg_json = RedactionConfig(blur_type="solid_box", targets=["nik"]).model_dump_json()
    create_resp = client.post(
        "/api/v1/jobs",
        files={"file": ("doc.png", encoded.tobytes(), "image/png")},
        data={"config_json": cfg_json},
    )
    assert create_resp.status_code == 200
    job = create_resp.json()
    job_id = job["job_id"]
    assert len(job["detections"]) == 1
    det_id = job["detections"][0]["id"]

    get_resp = client.get(f"/api/v1/jobs/{job_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["job_id"] == job_id

    override_resp = client.patch(
        f"/api/v1/jobs/{job_id}/overrides",
        json={"toggles": [{"detection_id": det_id, "is_redacted": False}], "manual_boxes": []},
    )
    assert override_resp.status_code == 200
    assert override_resp.json()["summary_by_category"]["nik"]["total_overridden"] == 1

    media_resp = client.get(f"/api/v1/jobs/{job_id}/media")
    assert media_resp.status_code == 200
    assert len(media_resp.content) > 0

    audit_resp = client.get(f"/api/v1/jobs/{job_id}/audit")
    assert audit_resp.status_code == 200
    assert "3273011205990001" not in audit_resp.text


def test_api_returns_404_for_missing_job(tmp_path) -> None:
    client = _build_test_client(tmp_path)
    assert client.get("/api/v1/jobs/does_not_exist").status_code == 404
    assert client.get("/api/v1/jobs/does_not_exist/audit").status_code == 404


def test_api_rejects_oversized_upload_and_unsupported_extension(tmp_path) -> None:
    settings = AppSettings(
        db_path=tmp_path / "api_limit.db",
        output_dir=tmp_path / "outputs",
        temp_dir=tmp_path / "temp",
        max_upload_mb=1,
    )
    repo = RedactionRepository(settings.db_path)
    orchestrator = RedactionOrchestrator(
        settings=settings,
        repository=repo,
        allow_missing_weights=True,
    )
    client = TestClient(create_app(settings=settings, repository=repo, orchestrator=orchestrator))

    bad_ext = client.post(
        "/api/v1/jobs",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400

    oversized = client.post(
        "/api/v1/jobs",
        files={"file": ("big.png", b"x" * (1024 * 1024 + 512), "image/png")},
    )
    assert oversized.status_code == 413
    upload_dir = tmp_path / "temp" / "api_uploads"
    assert not any(upload_dir.iterdir())
