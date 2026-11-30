"""Unit tests for pure UI helper functions in src.ui.app."""

import json
import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.schemas import DetectionBox, RedactionConfig
from src.storage.repository import StoredJob
from src.ui.app import (
    build_audit_json_from_stored,
    build_override_request,
    filter_detections_by_category,
    format_detection_label,
    resolve_sample_path,
    save_uploaded_bytes,
)


def test_save_uploaded_bytes_sanitizes_path_traversal(tmp_path) -> None:
    saved = save_uploaded_bytes("../../secret/photo.jpg", b"abc123", tmp_path)
    assert saved.parent == tmp_path
    assert saved.name.endswith("_photo.jpg")
    assert saved.read_bytes() == b"abc123"


def test_format_detection_label_includes_category_confidence_and_track() -> None:
    det = DetectionBox(
        id="face_1",
        frame_idx=3,
        track_id=2,
        category="face",
        source="vision",
        bbox=(10.4, 20.6, 50.2, 60.8),
        confidence=0.92,
    )
    label = format_detection_label(det)
    assert "Frame 3" in label
    assert "face" in label
    assert "92%" in label
    assert "track #2" in label


def test_build_override_request_tracks_only_changed_toggles_and_manual_box() -> None:
    dets = [
        DetectionBox(
            id="d1",
            category="face",
            source="vision",
            bbox=(0.0, 0.0, 20.0, 20.0),
            confidence=0.9,
            is_redacted=True,
        ),
        DetectionBox(
            id="d2",
            category="nik",
            source="ocr",
            bbox=(30.0, 10.0, 90.0, 30.0),
            confidence=0.85,
            is_redacted=True,
        ),
    ]
    req = build_override_request(
        dets,
        {"d1": False, "d2": True},
        manual_bbox=(5.0, 5.0, 15.0, 15.0),
        manual_frame_idx=0,
    )
    assert len(req.toggles) == 1
    assert req.toggles[0].detection_id == "d1"
    assert req.toggles[0].is_redacted is False
    assert len(req.manual_boxes) == 1
    assert req.manual_boxes[0].category == "custom"


def test_build_audit_json_from_stored_produces_valid_zero_pii_json() -> None:
    stored = StoredJob(
        job_id="job_ui_1",
        preset_id=None,
        original_filename="demo.jpg",
        media_type="image",
        width=640,
        height=480,
        total_frames=1,
        fps=None,
        status="done",
        config=RedactionConfig(),
        input_path="data/temp/demo.jpg",
        output_path="data/outputs/demo_safe.jpg",
        processing_time_ms=150.0,
        created_at="2026-11-28T10:00:00+07:00",
        detections=[],
        summary_by_category={},
    )
    payload = json.loads(build_audit_json_from_stored(stored))
    assert payload["job_id"] == "job_ui_1"
    assert payload["media"]["resolution"] == "640x480"


def test_streamlit_app_imports_without_pythonpath_and_renders() -> None:
    app_path = Path("src/ui/app.py").resolve()
    # Simulate `streamlit run src/ui/app.py` where cwd may not be on sys.path.
    proc = subprocess.run(
        [sys.executable, str(app_path)],
        cwd="/tmp",
        env={"PATH": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert "ModuleNotFoundError" not in proc.stderr

    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception


def test_filter_detections_and_resolve_sample_path(tmp_path) -> None:
    dets = [
        DetectionBox(
            id="f1",
            category="face",
            source="vision",
            bbox=(0.0, 0.0, 10.0, 10.0),
            confidence=0.9,
        ),
        DetectionBox(
            id="n1",
            category="nik",
            source="ocr",
            bbox=(20.0, 20.0, 80.0, 40.0),
            confidence=0.95,
        ),
    ]
    assert len(filter_detections_by_category(dets, "All")) == 2
    assert [d.id for d in filter_detections_by_category(dets, "nik")] == ["n1"]

    samples_dir = tmp_path / "data" / "samples"
    samples_dir.mkdir(parents=True)
    sample_file = samples_dir / "dummy_dokumen.png"
    sample_file.write_bytes(b"png")

    assert resolve_sample_path("dummy_dokumen.png", base_dir=tmp_path) == sample_file
    assert resolve_sample_path("../../etc/passwd", base_dir=tmp_path) is None
