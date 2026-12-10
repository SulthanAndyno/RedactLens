"""Main orchestration pipeline coordinating detectors, fusion, rendering, and audit logs."""

import logging
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from itertools import count
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from src.config import AppSettings, default_redaction_config, get_settings
from src.detectors.face_detector import FaceDetector
from src.detectors.ocr_engine import OCREngine, OCRPiiDetector
from src.detectors.plate_detector import PlateDetector
from src.pipeline.box_fusion import fuse_detections
from src.pipeline.media_sanitizer import (
    finalize_video_with_ffmpeg,
    load_image_bgr,
    save_sanitized_image,
)
from src.pipeline.renderer import render_redactions
from src.pipeline.tracker import TemporalTracker
from src.schemas import (
    AuditLogReport,
    CategorySummary,
    DetectionBox,
    JobResponse,
    ManualOverrideRequest,
    MediaAuditMetadata,
    PIITarget,
    RedactionConfig,
)
from src.storage.repository import RedactionRepository

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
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
        repository: RedactionRepository | None = None,
        allow_missing_weights: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.repository = repository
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

    def _validate_media_input(
        self,
        input_path: Path,
        allowed_extensions: frozenset[str],
        media_label: str,
    ) -> None:
        if not input_path.exists() or not input_path.is_file():
            raise FileNotFoundError(f"Input file not found: '{input_path}'")

        suffix = input_path.suffix.lower()
        if suffix not in allowed_extensions:
            supported = ", ".join(sorted(allowed_extensions))
            raise ValueError(
                f"Unsupported {media_label} extension '{suffix}'. Supported: {supported}"
            )

        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        file_size = input_path.stat().st_size
        if file_size > max_bytes:
            raise ValueError(
                f"Input file ({file_size} bytes) exceeds "
                f"MAX_UPLOAD_MB={self.settings.max_upload_mb}"
            )

    @staticmethod
    def _write_audit_json(
        audit_report: AuditLogReport,
        audit_output_path: str | Path | None,
    ) -> None:
        if audit_output_path is None:
            return
        audit_path = Path(audit_output_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(audit_report.model_dump_json(indent=2), encoding="utf-8")

    def detect_frame(
        self,
        frame: np.ndarray,
        config: RedactionConfig,
        *,
        frame_idx: int = 0,
        include_vision: bool = True,
        include_ocr: bool = True,
    ) -> list[DetectionBox]:
        """Run enabled detectors for a single frame and apply NMS + safe padding."""
        height, width = frame.shape[:2]
        raw_detections: list[DetectionBox] = []
        active_targets = set(config.targets)

        if include_vision and "face" in active_targets:
            raw_detections.extend(
                self.face_detector.detect(
                    frame,
                    frame_idx=frame_idx,
                    confidence_threshold=config.confidence_threshold,
                )
            )

        if include_vision and "license_plate" in active_targets:
            raw_detections.extend(
                self.plate_detector.detect(
                    frame,
                    frame_idx=frame_idx,
                    confidence_threshold=config.confidence_threshold,
                )
            )

        if include_ocr:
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

        self._validate_media_input(src_path, IMAGE_EXTENSIONS, "image")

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
        self._write_audit_json(audit_report, audit_output_path)

        response = JobResponse(
            job_id=resolved_job_id,
            status="done",
            media_type="image",
            output_path=str(saved_path),
            detections=detections,
            summary_by_category=audit_report.summary_by_category,
        )
        if self.repository is not None:
            self.repository.save_completed_job(response, audit_report, input_path=src_path)
        return response, audit_report

    def redact_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: RedactionConfig | None = None,
        *,
        audit_output_path: str | Path | None = None,
        job_id: str | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[JobResponse, AuditLogReport]:
        """Stream-process a video frame-by-frame with tracking, FFmpeg muxing, and audit log."""
        src_path = Path(input_path)
        dst_path = Path(output_path)
        cfg = config or default_redaction_config(self.settings)
        resolved_job_id = job_id or f"job_{uuid4().hex[:10]}"

        self._validate_media_input(src_path, VIDEO_EXTENSIONS, "video")

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: '{src_path}'")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        est_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if est_frames > 0 and (est_frames / fps) > self.settings.max_video_seconds:
            cap.release()
            raise ValueError(
                f"Video duration exceeds MAX_VIDEO_SECONDS={self.settings.max_video_seconds}"
            )

        self.settings.temp_dir.mkdir(parents=True, exist_ok=True)
        temp_raw_path = self.settings.temp_dir / f"{resolved_job_id}_raw.mp4"
        writer = cv2.VideoWriter(
            str(temp_raw_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to initialize VideoWriter at '{temp_raw_path}'")

        track_id_seq = count(1)
        vision_tracker = TemporalTracker(
            max_age=cfg.tracker_max_age,
            next_id_fn=track_id_seq.__next__,
        )
        ocr_tracker = TemporalTracker(
            max_age=cfg.tracker_max_age,
            next_id_fn=track_id_seq.__next__,
        )
        all_detections: list[DetectionBox] = []
        frame_idx = 0
        start_time = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % cfg.video_detect_interval == 0:
                    vision_dets = self.detect_frame(
                        frame,
                        cfg,
                        frame_idx=frame_idx,
                        include_vision=True,
                        include_ocr=False,
                    )
                    vision_boxes = vision_tracker.update(vision_dets, frame_idx=frame_idx)
                else:
                    vision_boxes = vision_tracker.predict(frame_idx=frame_idx)

                if frame_idx % cfg.ocr_keyframe_interval == 0:
                    ocr_dets = self.detect_frame(
                        frame,
                        cfg,
                        frame_idx=frame_idx,
                        include_vision=False,
                        include_ocr=True,
                    )
                    ocr_boxes = ocr_tracker.update(ocr_dets, frame_idx=frame_idx)
                else:
                    ocr_boxes = ocr_tracker.predict(frame_idx=frame_idx)

                frame_boxes = [*vision_boxes, *ocr_boxes]
                all_detections.extend(frame_boxes)
                redacted_frame = render_redactions(frame, frame_boxes, cfg, in_place=True)
                writer.write(redacted_frame)
                frame_idx += 1
                if progress_callback is not None:
                    progress_callback(frame_idx, max(est_frames, frame_idx))
        finally:
            cap.release()
            writer.release()

        try:
            if frame_idx == 0:
                raise ValueError(f"Video contains zero readable frames: '{src_path}'")

            saved_path, audio_preserved = finalize_video_with_ffmpeg(
                temp_raw_path,
                src_path,
                dst_path,
                preserve_audio=cfg.preserve_audio,
                strip_metadata=cfg.strip_exif,
                codec=self.settings.output_video_codec,
            )
        finally:
            temp_raw_path.unlink(missing_ok=True)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        audit_report = build_audit_report(
            job_id=resolved_job_id,
            filename=src_path.name,
            width=width,
            height=height,
            config=cfg,
            detections=all_detections,
            processing_time_ms=elapsed_ms,
            media_type="video",
            total_frames=frame_idx,
            fps=round(fps, 3),
            audio_preserved=audio_preserved,
        )
        self._write_audit_json(audit_report, audit_output_path)

        response = JobResponse(
            job_id=resolved_job_id,
            status="done",
            media_type="video",
            output_path=str(saved_path),
            detections=all_detections,
            summary_by_category=audit_report.summary_by_category,
        )
        if self.repository is not None:
            self.repository.save_completed_job(response, audit_report, input_path=src_path)
        return response, audit_report

    def redact_media(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: RedactionConfig | None = None,
        *,
        audit_output_path: str | Path | None = None,
        job_id: str | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[JobResponse, AuditLogReport]:
        """Auto-dispatch image or video redaction based on file extension."""
        src_path = Path(input_path)
        suffix = src_path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            return self.redact_image(
                src_path,
                output_path,
                config,
                audit_output_path=audit_output_path,
                job_id=job_id,
            )
        if suffix in VIDEO_EXTENSIONS:
            return self.redact_video(
                src_path,
                output_path,
                config,
                audit_output_path=audit_output_path,
                job_id=job_id,
                progress_callback=progress_callback,
            )
        supported = ", ".join(sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS))
        raise ValueError(f"Unsupported media extension '{suffix}'. Supported: {supported}")

    def rerender_image(
        self,
        input_path: str | Path,
        output_path: str | Path,
        detections: Sequence[DetectionBox],
        config: RedactionConfig,
    ) -> Path:
        """Re-render image redactions from saved boxes without re-running detectors."""
        src_path = Path(input_path)
        self._validate_media_input(src_path, IMAGE_EXTENSIONS, "image")
        frame, _ = load_image_bgr(src_path)
        redacted_frame = render_redactions(frame, detections, config)
        return save_sanitized_image(
            redacted_frame,
            Path(output_path),
            strip_exif=config.strip_exif,
        )

    def rerender_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        detections: Sequence[DetectionBox],
        config: RedactionConfig,
    ) -> tuple[Path, bool]:
        """Re-render video redactions from saved per-frame boxes without re-running detectors."""
        src_path = Path(input_path)
        dst_path = Path(output_path)
        self._validate_media_input(src_path, VIDEO_EXTENSIONS, "video")

        boxes_by_frame: dict[int, list[DetectionBox]] = defaultdict(list)
        for box in detections:
            boxes_by_frame[box.frame_idx].append(box)

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: '{src_path}'")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.settings.temp_dir.mkdir(parents=True, exist_ok=True)
        temp_raw_path = self.settings.temp_dir / f"rerender_{uuid4().hex[:8]}.mp4"
        writer = cv2.VideoWriter(
            str(temp_raw_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to initialize VideoWriter at '{temp_raw_path}'")

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_boxes = boxes_by_frame.get(frame_idx, [])
                redacted = render_redactions(frame, frame_boxes, config, in_place=True)
                writer.write(redacted)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        try:
            return finalize_video_with_ffmpeg(
                temp_raw_path,
                src_path,
                dst_path,
                preserve_audio=config.preserve_audio,
                strip_metadata=config.strip_exif,
                codec=self.settings.output_video_codec,
            )
        finally:
            temp_raw_path.unlink(missing_ok=True)

    def apply_overrides_and_rerender(
        self,
        job_id: str,
        overrides: ManualOverrideRequest,
        *,
        output_path: str | Path | None = None,
        audit_output_path: str | Path | None = None,
    ) -> tuple[JobResponse, AuditLogReport]:
        """Apply manual overrides in SQLite and fast-rerender without re-running detectors."""
        if self.repository is None:
            raise RuntimeError("RedactionRepository must be configured to apply saved overrides")

        stored = self.repository.get_job(job_id)
        if stored is None:
            raise KeyError(f"Job '{job_id}' not found")

        target_output = (
            Path(output_path)
            if output_path is not None
            else Path(
                stored.output_path
                or (self.settings.output_dir / f"{job_id}_override{Path(stored.input_path).suffix}")
            )
        )

        start_time = time.perf_counter()
        updated = self.repository.apply_overrides(
            job_id,
            overrides,
            new_output_path=target_output,
        )

        audio_preserved = False
        if updated.media_type == "image":
            saved_path = self.rerender_image(
                updated.input_path,
                target_output,
                updated.detections,
                updated.config,
            )
        else:
            saved_path, audio_preserved = self.rerender_video(
                updated.input_path,
                target_output,
                updated.detections,
                updated.config,
            )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        audit_report = build_audit_report(
            job_id=updated.job_id,
            filename=updated.original_filename,
            width=updated.width,
            height=updated.height,
            config=updated.config,
            detections=updated.detections,
            processing_time_ms=elapsed_ms,
            media_type=updated.media_type,
            total_frames=updated.total_frames,
            fps=updated.fps,
            audio_preserved=audio_preserved,
        )
        self._write_audit_json(audit_report, audit_output_path)

        response = JobResponse(
            job_id=updated.job_id,
            status="done",
            media_type=updated.media_type,
            output_path=str(saved_path),
            detections=updated.detections,
            summary_by_category=updated.summary_by_category,
        )
        return response, audit_report
