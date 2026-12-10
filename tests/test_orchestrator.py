"""Integration and unit tests for RedactionOrchestrator image pipeline."""

import json

import cv2
import numpy as np
import pytest
from PIL import Image

from src.detectors.face_detector import FaceDetector
from src.detectors.plate_detector import PlateDetector
from src.pipeline.media_sanitizer import image_has_metadata
from src.pipeline.orchestrator import RedactionOrchestrator, build_category_summaries
from src.schemas import (
    DetectionBox,
    ManualBoxInput,
    ManualOverrideRequest,
    RedactionConfig,
    ToggleOverride,
)
from src.storage.repository import RedactionRepository


class _StubYuNetOneFace:
    def setInputSize(self, _size: tuple[int, int]) -> None:
        return None

    def setScoreThreshold(self, _threshold: float) -> None:
        return None

    def detect(self, _image: np.ndarray) -> tuple[int, np.ndarray]:
        row = np.array([[520.0, 20.0, 80.0, 80.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.92]])
        return 1, row


def test_build_category_summaries_aggregates_counts_and_overrides() -> None:
    boxes = [
        DetectionBox(
            id="f1",
            category="face",
            source="vision",
            bbox=(0.0, 0.0, 10.0, 10.0),
            confidence=0.90,
            is_redacted=True,
        ),
        DetectionBox(
            id="f2",
            category="face",
            source="vision",
            bbox=(20.0, 20.0, 40.0, 40.0),
            confidence=0.80,
            is_redacted=False,
        ),
    ]

    summary = build_category_summaries(boxes)
    assert summary["face"].total_detected == 2
    assert summary["face"].total_redacted == 1
    assert summary["face"].total_overridden == 1
    assert summary["face"].avg_confidence == pytest.approx(0.85)


def test_orchestrator_redact_image_end_to_end_and_rerender_override(tmp_path) -> None:
    src_path = tmp_path / "doc_with_exif.jpg"
    out_path = tmp_path / "doc_safe.jpg"
    rerender_path = tmp_path / "doc_override.jpg"
    audit_path = tmp_path / "audit.json"

    # Synthetic document with printed Indonesian PII + top-right face region.
    canvas = np.full((300, 720, 3), 255, dtype=np.uint8)
    cv2.putText(
        canvas,
        "NIK: 3273011205990001",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
    )
    cv2.putText(
        canvas,
        "HP: 081234567890",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
    )
    cv2.rectangle(canvas, (520, 20), (600, 100), (40, 80, 160), -1)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    exif = Image.Exif()
    exif[0x010F] = "DemoPhone"
    Image.fromarray(rgb).save(src_path, exif=exif.tobytes(), quality=95)
    assert image_has_metadata(src_path) is True

    orchestrator = RedactionOrchestrator(
        face_detector=FaceDetector(backend="yunet", yunet_model=_StubYuNetOneFace()),
        plate_detector=PlateDetector(device="cpu", allow_missing=True),
    )
    cfg = RedactionConfig(
        blur_type="solid_box",
        padding_ratio=0.10,
        targets=["face", "nik", "phone"],
    )

    job, audit = orchestrator.redact_image(
        src_path,
        out_path,
        cfg,
        audit_output_path=audit_path,
        job_id="job_test_01",
    )

    assert job.status == "done"
    assert job.job_id == "job_test_01"
    assert out_path.exists()
    assert image_has_metadata(out_path) is False
    assert {"face", "nik", "phone"}.issubset(set(audit.summary_by_category))

    audit_raw = audit_path.read_text(encoding="utf-8")
    parsed = json.loads(audit_raw)
    assert parsed["media"]["exif_stripped"] is True
    assert "3273011205990001" not in audit_raw
    assert "081234567890" not in audit_raw

    # Test fast override re-render by un-redacting the face box.
    overridden_boxes = [
        box.model_copy(update={"is_redacted": False}) if box.category == "face" else box
        for box in job.detections
    ]
    orchestrator.rerender_image(src_path, rerender_path, overridden_boxes, cfg)
    assert rerender_path.exists()

    # Face ROI should remain colored (not solid black) when overridden.
    rerendered_bgr = cv2.imread(str(rerender_path))
    assert rerendered_bgr is not None
    assert np.mean(rerendered_bgr[35:85, 535:585]) > 30.0


def test_orchestrator_rejects_missing_or_unsupported_input(tmp_path) -> None:
    orchestrator = RedactionOrchestrator(allow_missing_weights=True)
    with pytest.raises(FileNotFoundError):
        orchestrator.redact_image(tmp_path / "missing.jpg", tmp_path / "out.jpg")

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported image extension"):
        orchestrator.redact_image(bad_file, tmp_path / "out.jpg")


def test_orchestrator_redact_video_end_to_end_with_tracking(tmp_path) -> None:
    src_video = tmp_path / "clip.mp4"
    out_video = tmp_path / "clip_safe.mp4"
    rerendered_video = tmp_path / "clip_rerendered.mp4"
    audit_path = tmp_path / "clip_audit.json"

    writer = cv2.VideoWriter(
        str(src_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (640, 360),
    )
    for _ in range(4):
        frame = np.full((360, 640, 3), 255, dtype=np.uint8)
        cv2.rectangle(frame, (520, 20), (600, 100), (40, 80, 160), -1)
        writer.write(frame)
    writer.release()

    orchestrator = RedactionOrchestrator(
        face_detector=FaceDetector(backend="yunet", yunet_model=_StubYuNetOneFace()),
        plate_detector=PlateDetector(device="cpu", allow_missing=True),
    )
    cfg = RedactionConfig(
        blur_type="solid_box",
        video_detect_interval=2,
        tracker_max_age=3,
        targets=["face"],
    )

    job, audit = orchestrator.redact_media(
        src_video,
        out_video,
        cfg,
        audit_output_path=audit_path,
    )

    assert job.status == "done"
    assert job.media_type == "video"
    assert out_video.exists()
    assert audit.media.total_frames == 4
    assert audit.summary_by_category["face"].total_detected == 4
    assert all(det.track_id == 1 for det in job.detections)

    # Fast re-render with all boxes un-redacted.
    unredacted = [det.model_copy(update={"is_redacted": False}) for det in job.detections]
    rerender_path, _ = orchestrator.rerender_video(src_video, rerendered_video, unredacted, cfg)
    assert rerender_path.exists()


def test_orchestrator_persists_to_sqlite_and_applies_overrides(tmp_path) -> None:
    src_path = tmp_path / "persisted.jpg"
    out_path = tmp_path / "persisted_safe.jpg"
    override_path = tmp_path / "persisted_override.jpg"
    audit_path = tmp_path / "persisted_audit.json"
    repo = RedactionRepository(tmp_path / "app.db")

    canvas = np.full((240, 640, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (520, 20), (600, 100), (40, 80, 160), -1)
    cv2.imwrite(str(src_path), canvas)

    orchestrator = RedactionOrchestrator(
        face_detector=FaceDetector(backend="yunet", yunet_model=_StubYuNetOneFace()),
        plate_detector=PlateDetector(device="cpu", allow_missing=True),
        repository=repo,
    )
    cfg = RedactionConfig(blur_type="solid_box", targets=["face"])
    job, _ = orchestrator.redact_media(src_path, out_path, cfg, job_id="job_db_01")

    assert len(job.detections) == 1
    face_id = job.detections[0].id

    updated_job, updated_audit = orchestrator.apply_overrides_and_rerender(
        "job_db_01",
        ManualOverrideRequest(
            toggles=[ToggleOverride(detection_id=face_id, is_redacted=False)],
            manual_boxes=[ManualBoxInput(frame_idx=0, category="custom", bbox=(10, 10, 50, 50))],
        ),
        output_path=override_path,
        audit_output_path=audit_path,
    )

    assert override_path.exists()
    assert audit_path.exists()
    assert updated_job.summary_by_category["face"].total_overridden == 1
    assert updated_audit.summary_by_category["custom"].total_redacted == 1


def test_orchestrator_video_keeps_ocr_tracks_across_keyframes_and_reports_progress(
    tmp_path,
) -> None:
    src_video = tmp_path / "ocr_clip.mp4"
    out_video = tmp_path / "ocr_clip_safe.mp4"

    writer = cv2.VideoWriter(
        str(src_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (640, 360),
    )
    for _ in range(6):
        frame = np.full((360, 640, 3), 255, dtype=np.uint8)
        cv2.rectangle(frame, (520, 20), (600, 100), (40, 80, 160), -1)
        cv2.putText(
            frame,
            "HP: 081234567890",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2,
        )
        writer.write(frame)
    writer.release()

    orchestrator = RedactionOrchestrator(
        face_detector=FaceDetector(backend="yunet", yunet_model=_StubYuNetOneFace()),
        plate_detector=PlateDetector(device="cpu", allow_missing=True),
    )
    # Previously, tracker_max_age=1 with video_detect_interval=1 and ocr_keyframe_interval=5
    # expired OCR tracks on frame 2 before frame 5 even ran OCR again.
    cfg = RedactionConfig(
        blur_type="solid_box",
        video_detect_interval=1,
        ocr_keyframe_interval=5,
        tracker_max_age=1,
        targets=["face", "phone"],
    )
    progress_calls: list[tuple[int, int]] = []
    job, _ = orchestrator.redact_media(
        src_video,
        out_video,
        cfg,
        progress_callback=lambda cur, tot: progress_calls.append((cur, tot)),
    )

    assert len(progress_calls) == 6
    assert progress_calls[-1][0] == 6
    assert job.summary_by_category["face"].total_detected == 6
    assert job.summary_by_category["phone"].total_detected == 6
    # Ensure distinct track IDs between face and phone tracks.
    face_tids = {d.track_id for d in job.detections if d.category == "face"}
    phone_tids = {d.track_id for d in job.detections if d.category == "phone"}
    assert face_tids.isdisjoint(phone_tids)
