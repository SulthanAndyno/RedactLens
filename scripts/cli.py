"""CLI entrypoint for running local photo PII redaction and inspecting presets."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from src.config import BUILTIN_PRESETS, default_redaction_config, get_preset, get_settings
from src.pipeline.orchestrator import RedactionOrchestrator
from src.schemas import PIITarget, RedactionConfig


def _parse_targets(raw_targets: str) -> list[PIITarget]:
    targets = [item.strip() for item in raw_targets.split(",") if item.strip()]
    if not targets:
        raise ValueError("--targets must specify at least one valid PII target")
    return targets  # type: ignore[return-value]


def build_config_from_args(args: argparse.Namespace) -> RedactionConfig:
    """Build a validated RedactionConfig from preset defaults and CLI overrides."""
    base = get_preset(args.preset) if args.preset else default_redaction_config()
    updates: dict[str, object] = {}

    if args.blur_type is not None:
        updates["blur_type"] = args.blur_type
    if args.intensity is not None:
        updates["intensity"] = args.intensity
    if args.padding is not None:
        updates["padding_ratio"] = args.padding
    if args.confidence is not None:
        updates["confidence_threshold"] = args.confidence
    if args.no_strip_exif:
        updates["strip_exif"] = False
    if args.targets is not None:
        updates["targets"] = _parse_targets(args.targets)

    if not updates:
        return base
    merged = {**base.model_dump(), **updates}
    return RedactionConfig.model_validate(merged)


def build_parser() -> argparse.ArgumentParser:
    """Construct the RedactLens CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="redactlens",
        description="Privacy-first local Computer Vision & OCR PII auto-redaction CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    redact_parser = subparsers.add_parser("redact", help="Redact PII from an input image.")
    redact_parser.add_argument("--input", required=True, type=Path, help="Input image path.")
    redact_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path (default: data/outputs/<stem>_redacted<ext>).",
    )
    redact_parser.add_argument(
        "--preset",
        choices=sorted(BUILTIN_PRESETS),
        default=None,
        help="Optional built-in preset name.",
    )
    redact_parser.add_argument(
        "--blur-type",
        choices=["mosaic", "gaussian_blur", "solid_box"],
        default=None,
        help="Override redaction style.",
    )
    redact_parser.add_argument("--intensity", type=int, default=None, help="Blur/mosaic intensity.")
    redact_parser.add_argument("--padding", type=float, default=None, help="BBox padding ratio.")
    redact_parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Detection confidence threshold.",
    )
    redact_parser.add_argument(
        "--targets",
        type=str,
        default=None,
        help="Comma-separated PII targets (e.g. face,license_plate,nik,phone,email).",
    )
    redact_parser.add_argument(
        "--no-strip-exif",
        action="store_true",
        help="Keep original EXIF metadata instead of stripping it.",
    )
    redact_parser.add_argument(
        "--audit-out",
        type=Path,
        default=None,
        help="Audit log JSON path (default: <output_stem>_audit.json alongside output).",
    )
    redact_parser.add_argument(
        "--strict-weights",
        action="store_true",
        help="Fail immediately if face or plate model weights are missing.",
    )

    subparsers.add_parser("presets", help="List built-in redaction presets.")
    return parser


def _handle_presets() -> int:
    payload = [
        {
            "id": preset.id,
            "name": preset.name,
            "description": preset.description,
            "blur_type": preset.default_config.blur_type,
            "targets": preset.default_config.targets,
        }
        for preset in BUILTIN_PRESETS.values()
    ]
    print(json.dumps(payload, indent=2))
    return 0


def _handle_redact(
    args: argparse.Namespace,
    *,
    orchestrator: RedactionOrchestrator | None = None,
) -> int:
    settings = get_settings()
    config = build_config_from_args(args)

    input_path: Path = args.input
    output_path: Path = (
        args.output
        if args.output is not None
        else settings.output_dir / f"{input_path.stem}_redacted{input_path.suffix}"
    )
    audit_path: Path = (
        args.audit_out
        if args.audit_out is not None
        else output_path.with_name(f"{output_path.stem}_audit.json")
    )

    runner = orchestrator or RedactionOrchestrator(
        settings=settings,
        allow_missing_weights=not args.strict_weights,
    )
    job, audit = runner.redact_media(
        input_path,
        output_path,
        config,
        audit_output_path=audit_path,
    )

    summary = {
        "job_id": job.job_id,
        "status": job.status,
        "media_type": job.media_type,
        "output_path": job.output_path,
        "audit_path": str(audit_path),
        "total_detections": len(job.detections),
        "processing_time_ms": audit.media.processing_time_ms,
        "summary_by_category": {
            cat: stats.model_dump() for cat, stats in job.summary_by_category.items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    orchestrator: RedactionOrchestrator | None = None,
) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "presets":
            return _handle_presets()
        if args.command == "redact":
            return _handle_redact(args, orchestrator=orchestrator)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
