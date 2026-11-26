"""Pydantic data contracts and Zero-PII schemas for RedactLens."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

BlurType = Literal["mosaic", "gaussian_blur", "solid_box"]
DetectionSource = Literal["vision", "ocr", "manual"]
PIITarget = Literal["face", "license_plate", "nik", "phone", "email", "bank_card", "custom"]
JobStatus = Literal["pending", "processing", "done", "failed"]
MediaType = Literal["image", "video"]


def _validate_bbox(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Ensure bounding box coordinates are non-negative with positive width and height."""
    x1, y1, x2, y2 = bbox
    if x1 < 0 or y1 < 0:
        raise ValueError("Bounding box coordinates must be non-negative")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must satisfy x2 > x1 and y2 > y1")
    return bbox


ValidBBox = Annotated[tuple[float, float, float, float], AfterValidator(_validate_bbox)]


class RedactionConfig(BaseModel):
    """Runtime configuration controlling detection, tracking, and rendering."""

    blur_type: BlurType = "mosaic"
    intensity: int = Field(default=18, ge=4, le=60)
    padding_ratio: float = Field(default=0.12, ge=0.0, le=0.40)
    confidence_threshold: float = Field(default=0.45, ge=0.15, le=0.95)
    strip_exif: bool = True
    preserve_audio: bool = True
    video_detect_interval: int = Field(default=2, ge=1)
    ocr_keyframe_interval: int = Field(default=5, ge=1)
    tracker_max_age: int = Field(default=5, ge=0)
    targets: list[PIITarget] = Field(
        default_factory=lambda: ["face", "license_plate", "nik", "phone", "email"],
        min_length=1,
    )

    @field_validator("targets")
    @classmethod
    def _deduplicate_targets(cls, values: list[PIITarget]) -> list[PIITarget]:
        return list(dict.fromkeys(values))


class DetectionBox(BaseModel):
    """Single detected or manual redaction region without raw PII text."""

    model_config = ConfigDict(extra="forbid")

    id: str
    frame_idx: int = Field(default=0, ge=0)
    track_id: int | None = None
    category: PIITarget
    source: DetectionSource
    bbox: ValidBBox
    confidence: float = Field(ge=0.0, le=1.0)
    is_redacted: bool = True
    is_manual: bool = False


class ToggleOverride(BaseModel):
    """Toggle redaction state for an existing detected region."""

    detection_id: str
    is_redacted: bool


class ManualBoxInput(BaseModel):
    """User-drawn manual redaction region."""

    frame_idx: int = Field(default=0, ge=0)
    category: PIITarget = "custom"
    bbox: ValidBBox


class ManualOverrideRequest(BaseModel):
    """Payload for adjusting redactions before final export."""

    toggles: list[ToggleOverride] = Field(default_factory=list)
    manual_boxes: list[ManualBoxInput] = Field(default_factory=list)


class MediaAuditMetadata(BaseModel):
    """Non-sensitive media metadata recorded in the audit log."""

    filename: str
    media_type: MediaType
    resolution: str
    total_frames: int = Field(ge=1)
    fps: float | None = Field(default=None, gt=0)
    exif_stripped: bool
    audio_preserved: bool
    processing_time_ms: float = Field(ge=0.0)


class CategorySummary(BaseModel):
    """Aggregated redaction counts per PII category."""

    total_detected: int = Field(ge=0)
    total_redacted: int = Field(ge=0)
    total_overridden: int = Field(ge=0)
    avg_confidence: float = Field(ge=0.0, le=1.0)


class AuditLogReport(BaseModel):
    """Zero-PII audit report exported per processed job."""

    schema_version: str = "1.0"
    job_id: str
    created_at: datetime
    media: MediaAuditMetadata
    config_applied: RedactionConfig
    summary_by_category: dict[str, CategorySummary]
    detections: list[DetectionBox]


class PresetDefinition(BaseModel):
    """Named redaction configuration preset."""

    id: str
    name: str
    description: str = ""
    default_config: RedactionConfig
    is_builtin: bool = True


class JobResponse(BaseModel):
    """Service response summarizing a completed or active redaction job."""

    job_id: str
    status: JobStatus
    media_type: MediaType
    output_path: str | None = None
    detections: list[DetectionBox] = Field(default_factory=list)
    summary_by_category: dict[str, CategorySummary] = Field(default_factory=dict)
