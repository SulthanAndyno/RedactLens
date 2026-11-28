"""SQLite repository for presets, redaction jobs, detections, and Zero-PII summaries."""

import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.schemas import (
    AuditLogReport,
    CategorySummary,
    DetectionBox,
    JobResponse,
    JobStatus,
    ManualOverrideRequest,
    MediaType,
    PresetDefinition,
    RedactionConfig,
)
from src.storage.database import get_connection, init_db


def _aggregate_summaries(detections: Sequence[DetectionBox]) -> dict[str, CategorySummary]:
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


def _row_to_detection(row: sqlite3.Row) -> DetectionBox:
    return DetectionBox(
        id=row["id"],
        frame_idx=row["frame_idx"],
        track_id=row["track_id"],
        category=row["category"],
        source=row["source"],
        bbox=(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
        confidence=float(row["confidence"]),
        is_redacted=bool(row["is_redacted"]),
        is_manual=bool(row["is_manual"]),
    )


@dataclass(slots=True)
class StoredJob:
    """Full persisted redaction job record with config, detections, and summaries."""

    job_id: str
    preset_id: str | None
    original_filename: str
    media_type: MediaType
    width: int
    height: int
    total_frames: int
    fps: float | None
    status: JobStatus
    config: RedactionConfig
    input_path: str
    output_path: str | None
    processing_time_ms: float
    created_at: str
    detections: list[DetectionBox]
    summary_by_category: dict[str, CategorySummary]


class RedactionRepository:
    """Data-access layer for local SQLite persistence."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def list_presets(self) -> list[PresetDefinition]:
        """Return all configured presets sorted by built-in flag then name."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, name, description, default_config_json, is_builtin
                FROM presets
                ORDER BY is_builtin DESC, name ASC
                """
            ).fetchall()

        return [
            PresetDefinition(
                id=row["id"],
                name=row["name"],
                description=row["description"],
                default_config=RedactionConfig.model_validate_json(row["default_config_json"]),
                is_builtin=bool(row["is_builtin"]),
            )
            for row in rows
        ]

    @staticmethod
    def _replace_summaries(
        conn: sqlite3.Connection,
        job_id: str,
        summaries: dict[str, CategorySummary],
    ) -> None:
        conn.execute("DELETE FROM audit_summaries WHERE job_id = ?", (job_id,))
        conn.executemany(
            """
            INSERT INTO audit_summaries (
                id, job_id, category, total_detected,
                total_redacted, total_overridden, avg_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    f"sum_{uuid4().hex[:10]}",
                    job_id,
                    category,
                    stats.total_detected,
                    stats.total_redacted,
                    stats.total_overridden,
                    stats.avg_confidence,
                )
                for category, stats in summaries.items()
            ],
        )

    def save_completed_job(
        self,
        job: JobResponse,
        audit: AuditLogReport,
        *,
        input_path: str | Path,
        preset_id: str | None = None,
    ) -> None:
        """Persist a completed redaction job, its detections, and category summaries."""
        width_str, height_str = audit.media.resolution.split("x", maxsplit=1)
        width, height = int(width_str), int(height_str)

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO redaction_jobs (
                    id, preset_id, original_filename, media_type, width, height,
                    total_frames, fps, status, config_snapshot_json, input_path,
                    output_path, processing_time_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    output_path = excluded.output_path,
                    processing_time_ms = excluded.processing_time_ms
                """,
                (
                    job.job_id,
                    preset_id,
                    audit.media.filename,
                    audit.media.media_type,
                    width,
                    height,
                    audit.media.total_frames,
                    audit.media.fps,
                    job.status,
                    audit.config_applied.model_dump_json(),
                    str(input_path),
                    job.output_path,
                    audit.media.processing_time_ms,
                    audit.created_at.isoformat(),
                ),
            )

            conn.execute("DELETE FROM detection_items WHERE job_id = ?", (job.job_id,))
            conn.executemany(
                """
                INSERT INTO detection_items (
                    id, job_id, frame_idx, track_id, category, source,
                    x1, y1, x2, y2, confidence, is_redacted, is_manual
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        det.id,
                        job.job_id,
                        det.frame_idx,
                        det.track_id,
                        det.category,
                        det.source,
                        det.bbox[0],
                        det.bbox[1],
                        det.bbox[2],
                        det.bbox[3],
                        det.confidence,
                        1 if det.is_redacted else 0,
                        1 if det.is_manual else 0,
                    )
                    for det in job.detections
                ],
            )
            self._replace_summaries(conn, job.job_id, audit.summary_by_category)
            conn.commit()

    def get_job(self, job_id: str) -> StoredJob | None:
        """Load a persisted job with all detection items and category summaries."""
        with get_connection(self.db_path) as conn:
            job_row = conn.execute(
                "SELECT * FROM redaction_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job_row is None:
                return None

            det_rows = conn.execute(
                """
                SELECT * FROM detection_items
                WHERE job_id = ?
                ORDER BY frame_idx ASC, id ASC
                """,
                (job_id,),
            ).fetchall()

            sum_rows = conn.execute(
                "SELECT * FROM audit_summaries WHERE job_id = ? ORDER BY category ASC",
                (job_id,),
            ).fetchall()

        detections = [_row_to_detection(row) for row in det_rows]
        summaries = {
            row["category"]: CategorySummary(
                total_detected=row["total_detected"],
                total_redacted=row["total_redacted"],
                total_overridden=row["total_overridden"],
                avg_confidence=float(row["avg_confidence"]),
            )
            for row in sum_rows
        }

        return StoredJob(
            job_id=job_row["id"],
            preset_id=job_row["preset_id"],
            original_filename=job_row["original_filename"],
            media_type=job_row["media_type"],
            width=int(job_row["width"]),
            height=int(job_row["height"]),
            total_frames=int(job_row["total_frames"]),
            fps=float(job_row["fps"]) if job_row["fps"] is not None else None,
            status=job_row["status"],
            config=RedactionConfig.model_validate_json(job_row["config_snapshot_json"]),
            input_path=job_row["input_path"],
            output_path=job_row["output_path"],
            processing_time_ms=float(job_row["processing_time_ms"]),
            created_at=job_row["created_at"],
            detections=detections,
            summary_by_category=summaries,
        )

    def list_jobs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """List recent jobs ordered newest first for UI history display."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, original_filename, media_type, status,
                       output_path, processing_time_ms, created_at
                FROM redaction_jobs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def apply_overrides(
        self,
        job_id: str,
        overrides: ManualOverrideRequest,
        *,
        new_output_path: str | Path | None = None,
    ) -> StoredJob:
        """Persist toggle/manual-box overrides and recompute audit summaries atomically."""
        with get_connection(self.db_path) as conn:
            exists = conn.execute(
                "SELECT 1 FROM redaction_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Job '{job_id}' not found")

            for toggle in overrides.toggles:
                conn.execute(
                    """
                    UPDATE detection_items
                    SET is_redacted = ?
                    WHERE id = ? AND job_id = ?
                    """,
                    (1 if toggle.is_redacted else 0, toggle.detection_id, job_id),
                )

            for manual in overrides.manual_boxes:
                conn.execute(
                    """
                    INSERT INTO detection_items (
                        id, job_id, frame_idx, track_id, category, source,
                        x1, y1, x2, y2, confidence, is_redacted, is_manual
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"manual_{uuid4().hex[:8]}",
                        job_id,
                        manual.frame_idx,
                        None,
                        manual.category,
                        "manual",
                        manual.bbox[0],
                        manual.bbox[1],
                        manual.bbox[2],
                        manual.bbox[3],
                        1.0,
                        1,
                        1,
                    ),
                )

            if new_output_path is not None:
                conn.execute(
                    "UPDATE redaction_jobs SET output_path = ? WHERE id = ?",
                    (str(new_output_path), job_id),
                )

            det_rows = conn.execute(
                "SELECT * FROM detection_items WHERE job_id = ?",
                (job_id,),
            ).fetchall()
            detections = [_row_to_detection(row) for row in det_rows]
            summaries = _aggregate_summaries(detections)
            self._replace_summaries(conn, job_id, summaries)
            conn.commit()

        updated = self.get_job(job_id)
        assert updated is not None
        return updated

    def delete_job(self, job_id: str) -> bool:
        """Delete a job and cascade-remove its detections and summaries."""
        with get_connection(self.db_path) as conn:
            cur = conn.execute("DELETE FROM redaction_jobs WHERE id = ?", (job_id,))
            conn.commit()
            return cur.rowcount > 0
