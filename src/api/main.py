"""FastAPI REST API wrapper for local privacy-first media PII redaction."""

import shutil
from pathlib import Path
from uuid import uuid4

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.config import AppSettings, default_redaction_config, get_preset, get_settings
from src.pipeline.orchestrator import IMAGE_EXTENSIONS, RedactionOrchestrator, build_audit_report
from src.schemas import (
    AuditLogReport,
    JobResponse,
    ManualOverrideRequest,
    PresetDefinition,
    RedactionConfig,
)
from src.storage.repository import RedactionRepository, StoredJob


def _stored_to_job_response(stored: StoredJob) -> JobResponse:
    return JobResponse(
        job_id=stored.job_id,
        status=stored.status,
        media_type=stored.media_type,
        output_path=stored.output_path,
        detections=stored.detections,
        summary_by_category=stored.summary_by_category,
    )


def create_app(
    *,
    settings: AppSettings | None = None,
    repository: RedactionRepository | None = None,
    orchestrator: RedactionOrchestrator | None = None,
) -> FastAPI:
    """Build a configured FastAPI application instance."""
    cfg_settings = settings or get_settings()
    repo = repository or RedactionRepository(cfg_settings.db_path)
    runner = orchestrator or RedactionOrchestrator(
        settings=cfg_settings,
        repository=repo,
        allow_missing_weights=True,
    )

    app = FastAPI(
        title="RedactLens API",
        version="0.1.0",
        description="100% local Computer Vision & OCR PII auto-redaction service.",
    )

    @app.get("/api/v1/health")
    def health_check() -> dict[str, object]:
        return {
            "status": "ok",
            "vision_device": cfg_settings.vision_device,
            "cuda_available": torch.cuda.is_available(),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
        }

    @app.get("/api/v1/presets", response_model=list[PresetDefinition])
    def list_presets() -> list[PresetDefinition]:
        return repo.list_presets()

    @app.post("/api/v1/jobs", response_model=JobResponse)
    async def create_redaction_job(
        file: UploadFile = File(...),
        config_json: str | None = Form(default=None),
        preset_id: str | None = Form(default=None),
    ) -> JobResponse:
        if config_json is not None and config_json.strip():
            try:
                redaction_cfg = RedactionConfig.model_validate_json(config_json)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid config_json: {exc}") from exc
        elif preset_id is not None:
            try:
                redaction_cfg = get_preset(preset_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        else:
            redaction_cfg = default_redaction_config(cfg_settings)

        raw_bytes = await file.read()
        safe_name = Path(file.filename or "upload.bin").name
        upload_dir = cfg_settings.temp_dir / "api_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        src_path = upload_dir / f"{uuid4().hex[:8]}_{safe_name}"
        src_path.write_bytes(raw_bytes)

        is_image = src_path.suffix.lower() in IMAGE_EXTENSIONS
        out_ext = src_path.suffix if is_image else ".mp4"
        out_path = cfg_settings.output_dir / f"{src_path.stem}_safe{out_ext}"

        try:
            job_resp, _audit = runner.redact_media(src_path, out_path, redaction_cfg)
        except (FileNotFoundError, ValueError) as exc:
            src_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return job_resp

    @app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str) -> JobResponse:
        stored = repo.get_job(job_id)
        if stored is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return _stored_to_job_response(stored)

    @app.patch("/api/v1/jobs/{job_id}/overrides", response_model=JobResponse)
    def override_job(job_id: str, payload: ManualOverrideRequest) -> JobResponse:
        try:
            job_resp, _audit = runner.apply_overrides_and_rerender(job_id, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return job_resp

    @app.get("/api/v1/jobs/{job_id}/media")
    def download_media(job_id: str) -> FileResponse:
        stored = repo.get_job(job_id)
        if stored is None or not stored.output_path:
            raise HTTPException(status_code=404, detail=f"Output media for '{job_id}' not found")
        media_path = Path(stored.output_path)
        if not media_path.exists():
            raise HTTPException(status_code=404, detail="Output media file missing on disk")
        return FileResponse(path=media_path, filename=media_path.name)

    @app.get("/api/v1/jobs/{job_id}/audit", response_model=AuditLogReport)
    def get_audit_log(job_id: str) -> AuditLogReport:
        stored = repo.get_job(job_id)
        if stored is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return build_audit_report(
            job_id=stored.job_id,
            filename=stored.original_filename,
            width=stored.width,
            height=stored.height,
            config=stored.config,
            detections=stored.detections,
            processing_time_ms=stored.processing_time_ms,
            media_type=stored.media_type,
            total_frames=stored.total_frames,
            fps=stored.fps,
            audio_preserved=stored.config.preserve_audio and stored.media_type == "video",
        )

    return app


app = create_app()
