"""Main orchestration pipeline coordinating detectors, fusion, rendering, and audit logs."""

import logging
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.config import AppSettings, default_redaction_config, get_settings
from src.detectors.face_detector import FaceDetector
from src.detectors.ocr_engine import OCREngine, OCRPiiDetector
from src.detectors.plate_detector import PlateDetector
from src.pipeline.box_fusion import fuse_detections
from src.pipeline.media_sanitizer import load_image_bgr, save_sanitized_image
from src.pipeline.renderer import render_redactions
from src.schemas import (
    AuditLogReport,
    CategorySummary,
    DetectionBox,
    JobResponse,
    MediaAuditMetadata,
    PIITarget,
    RedactionConfig,
)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
OCR_TARGETS: frozenset[PIITarget] = frozenset({"nik", "phone", "email", "bank_card"})


def build_category_summaries(detections: Sequence[DetectionBox]) -> dict[str, CategorySummary]:
    """Aggregate detection, redaction, override counts, and mean confidence by category."""
    grouped: dict[str, list[DetectionBox]] = defaultdict(list)
    for det in detections:
        grouped[det.category].append(det)

    summaries: dict[str, CategorySummary] = {}
    for category in sorted(grouped):
        items = grouped[category]
        total_detected = len(items)
        total_redacted = sum(1 for item in items if item.is_redacted)
        total_overridden = total_detected - total_redacted
        avg_conf = sum(item.confidence for item in items) / float(total_detected)
        summaries[category] = CategorySummary(
            total_detected=total_detected,
            total_redacted=total_redacted,
            total_overridden=total_overridden,
            avg_confidence=round(avg_conf, 4),
        )
    return summaries


def build_audit_report(
    *,
    job_id: str,
    filename: str,
    width: int,
    height: int,
    config: RedactionConfig,
    detections: Sequence[DetectionBox],
    processing_time_ms: float,
    media_type: str = "image",
    total_frames: int = 1,
    fps: float | None = None,
    audio_preserved: bool = False,
) -> AuditLogReport:
    """Create a validated Zero-PII AuditLogReport instance."""
    return AuditLogReport(
        job_id=job_id,
        created_at=datetime.now().astimezone(),
        media=MediaAuditMetadata(
            filename=filename,
            media_type=media_type,  # type: ignore[arg-type]
            resolution=f"{width}x{height}",
            total_frames=total_frames,
            fps=fps,
            exif_stripped=config.strip_exif,
            audio_preserved=audio_preserved,
            processing_time_ms=round(processing_time_ms, 2),
        ),
        config_applied=config,
        summary_by_category=build_category_summaries(detections),
        detections=list(detections),
    )


class RedactionOrchestrator:
    """Coordinates visual/OCR detection, fusion, rendering, and audit reporting."""

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        face_detector: FaceDetector | None = None,
        plate_detector: PlateDetector | None = None,
        ocr_detector: OCRPiiDetector | None = None,
        allow_missing_weights: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.face_detector = face_detector or FaceDetector(
            device=self.settings.vision_device,
            half_precision=self.settings.vision_half_precision,
            max_infer_side=self.settings.max_vision_infer_side,
            default_confidence=self.settings.default_confidence_threshold,
            allow_missing=allow_missing_weights,
        )
        self.plate_detector = plate_detector or PlateDetector(
            device=self.settings.vision_device,
            half_precision=self.settings.vision_half_precision,
            max_infer_side=self.settings.max_vision_infer_side,
            default_confidence=self.settings.default_confidence_threshold,
            allow_missing=allow_missing_weights,
        )
        self.ocr_detector = ocr_detector or OCRPiiDetector(
            ocr_engine=OCREngine(max_infer_side=self.settings.max_ocr_infer_side),
            default_confidence=self.settings.default_confidence_threshold,
        )

    def _validate_image_input(self, input_path: Path) -> None:
        if not input_path.exists() or not input_path.is_file():
            raise FileNotFoundError(f"Input file not found: '{input_path}'")

        suffix = input_path.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS:
            supported = ", ".join(sorted(IMAGE_EXTENSIONS))
            raise ValueError(
                f"Unsupported image extension '{suffix}'. Supported: {supported}"
            )

        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        file_size = input_path.stat().st_size
        if file_size > max_bytes:
            raise ValueError(
                f"Input file ({file_size} bytes) exceeds "
                f"MAX_UPLOAD_MB={self.settings.max_upload_mb}"
            )

    def detect_frame(
        self,
        frame: np.ndarray,
        config: RedactionConfig,
        *,
        frame_idx: int = 0,
    ) -> list[DetectionBox]:
        """Run all enabled detectors for a single frame and apply NMS + safe padding."""
        height, width = frame.shape[:2]
        raw_detections: list[DetectionBox] = []
        active_targets = set(config.targets)

        if "face" in active_targets:
            raw_detections.extend(
                self.face_detector.detect(
                    frame,
                    frame_idx=frame_idx,
                    confidence_threshold=config.confidence_threshold,
                )
            )

        if "license_plate" in active_targets:
            raw_detections.extend(
                self.plate_detector.detect(
                    frame,
                    frame_idx=frame_idx,
                    confidence_threshold=config.confidence_threshold,
                )
            )

        ocr_targets = [target for target in config.targets if target in OCR_TARGETS]
        if ocr_targets:
            raw_detections.extend(
                self.ocr_detector.detect(
                    frame,
                    frame_idx=frame_idx,
                    confidence_threshold=config.confidence_threshold,
                    targets=ocr_targets,
                )
            )

        return fuse_detections(
            raw_detections,
            frame_width=width,
            frame_height=height,
            padding_ratio=config.padding_ratio,
        )

    def redact_image(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: RedactionConfig | None = None,
        *,
        audit_output_path: str | Path | None = None,
        job_id: str | None = None,
    ) -> tuple[JobResponse, AuditLogReport]:
        """Run the end-to-end local image redaction pipeline and emit a Zero-PII audit log."""
        src_path = Path(input_path)
        dst_path = Path(output_path)
        cfg = config or default_redaction_config(self.settings)
        resolved_job_id = job_id or f"job_{uuid4().hex[:10]}"

        self._validate_image_input(src_path)

        start_time = time.perf_counter()
        frame, _had_metadata = load_image_bgr(src_path)
        height, width = frame.shape[:2]

        detections = self.detect_frame(frame, cfg, frame_idx=0)
        redacted_frame = render_redactions(frame, detections, cfg)
        saved_path = save_sanitized_image(
            redacted_frame,
            dst_path,
            strip_exif=cfg.strip_exif,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        audit_report = build_audit_report(
            job_id=resolved_job_id,
            filename=src_path.name,
            width=width,
            height=height,
            config=cfg,
            detections=detections,
            processing_time_ms=elapsed_ms,
        )

        if audit_output_path is not None:
            audit_path = Path(audit_output_path)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(audit_report.model_dump_json(indent=2), encoding="utf-8")

        response = JobResponse(
            job_id=resolved_job_id,
            status="done",
            media_type="image",
            output_path=str(saved_path),
            detections=detections,
            summary_by_category=audit_report.summary_by_category,
        )
        return response, audit_report

    def rerender_image(
        self,
        input_path: str | Path,
        output_path: str | Path,
        detections: Sequence[DetectionBox],
        config: RedactionConfig,
    ) -> Path:
        """Re-render image redactions from saved boxes without re-running detectors."""
        src_path = Path(input_path)
        self._validate_image_input(src_path)
        frame, _ = load_image_bgr(src_path)
        redacted_frame = render_redactions(frame, detections, config)
        return save_sanitized_image(
            redacted_frame,
            Path(output_path),
            strip_exif=config.strip_exif,
        )
