"""Unit and end-to-end tests for scripts.cli."""

import json

import cv2
import numpy as np

from scripts.cli import build_config_from_args, build_parser, main
from src.pipeline.orchestrator import RedactionOrchestrator


def test_cli_presets_command_lists_builtin_presets(capsys) -> None:
    exit_code = main(["presets"])
    assert exit_code == 0

    captured = capsys.readouterr()
    presets = json.loads(captured.out)
    preset_ids = {item["id"] for item in presets}
    assert {"preset_medsos", "preset_dokumen", "preset_dashcam"} == preset_ids


def test_build_config_from_args_merges_preset_and_overrides() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "redact",
            "--input",
            "dummy.jpg",
            "--preset",
            "preset_dokumen",
            "--blur-type",
            "mosaic",
            "--targets",
            "nik,phone",
            "--no-strip-exif",
        ]
    )
    cfg = build_config_from_args(args)
    assert cfg.blur_type == "mosaic"
    assert cfg.targets == ["nik", "phone"]
    assert cfg.strip_exif is False
    # Preserved from preset_dokumen
    assert cfg.padding_ratio == 0.15


def test_cli_redact_image_end_to_end(tmp_path, capsys) -> None:
    src_path = tmp_path / "sample.png"
    out_path = tmp_path / "out_safe.png"
    audit_path = tmp_path / "out_audit.json"

    img = np.full((180, 640, 3), 255, dtype=np.uint8)
    cv2.putText(
        img,
        "NIK: 3273011205990001",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
    )
    cv2.imwrite(str(src_path), img)

    orchestrator = RedactionOrchestrator(allow_missing_weights=True)
    exit_code = main(
        [
            "redact",
            "--input",
            str(src_path),
            "--output",
            str(out_path),
            "--audit-out",
            str(audit_path),
            "--targets",
            "nik",
            "--blur-type",
            "solid_box",
        ],
        orchestrator=orchestrator,
    )
    assert exit_code == 0
    assert out_path.exists()
    assert audit_path.exists()

    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["status"] == "done"
    assert stdout_payload["total_detections"] == 1
    assert "nik" in stdout_payload["summary_by_category"]

    audit_raw = audit_path.read_text(encoding="utf-8")
    assert "3273011205990001" not in audit_raw


def test_cli_redact_missing_file_returns_nonzero(tmp_path, capsys) -> None:
    exit_code = main(["redact", "--input", str(tmp_path / "nope.jpg")])
    assert exit_code == 1
    assert "Error:" in capsys.readouterr().err
