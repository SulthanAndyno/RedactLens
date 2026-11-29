"""Benchmark script measuring Recall, Precision, Latency, Video FPS, and Peak VRAM."""

import argparse
import json
import tempfile
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from src.pipeline.box_fusion import BBoxTuple, compute_iou
from src.pipeline.orchestrator import RedactionOrchestrator
from src.schemas import DetectionBox, PIITarget, RedactionConfig


@dataclass(frozen=True, slots=True)
class GroundTruthBox:
    """Single annotated ground-truth region for benchmark evaluation."""

    category: PIITarget
    bbox: BBoxTuple
    frame_idx: int = 0


@dataclass(frozen=True, slots=True)
class CategoryMetrics:
    """Precision/Recall counts for a single PII category."""

    tp: int
    fp: int
    fn: int

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return (self.tp / denom) if denom > 0 else 1.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return (self.tp / denom) if denom > 0 else 1.0


def evaluate_predictions(
    predictions: Sequence[DetectionBox],
    ground_truth: Sequence[GroundTruthBox],
    *,
    iou_threshold: float = 0.25,
) -> dict[str, CategoryMetrics]:
    """Match predicted DetectionBoxes against ground truth per (frame_idx, category)."""
    preds_by_group: dict[tuple[int, str], list[DetectionBox]] = defaultdict(list)
    gt_by_group: dict[tuple[int, str], list[GroundTruthBox]] = defaultdict(list)

    for pred in predictions:
        preds_by_group[(pred.frame_idx, pred.category)].append(pred)
    for gt in ground_truth:
        gt_by_group[(gt.frame_idx, gt.category)].append(gt)

    all_categories = sorted(
        {p.category for p in predictions} | {g.category for g in ground_truth}
    )
    counts: dict[str, list[int]] = {cat: [0, 0, 0] for cat in all_categories}

    all_groups = set(preds_by_group) | set(gt_by_group)
    for frame_idx, category in all_groups:
        preds = sorted(
            preds_by_group.get((frame_idx, category), []),
            key=lambda item: item.confidence,
            reverse=True,
        )
        gts = gt_by_group.get((frame_idx, category), [])
        matched_gt: set[int] = set()
        tp = 0

        for pred in preds:
            best_idx = -1
            best_iou = 0.0
            for idx, gt in enumerate(gts):
                if idx in matched_gt:
                    continue
                iou = compute_iou(pred.bbox, gt.bbox)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                matched_gt.add(best_idx)
                tp += 1

        fp = len(preds) - tp
        fn = len(gts) - len(matched_gt)
        counts[category][0] += tp
        counts[category][1] += fp
        counts[category][2] += fn

    return {
        cat: CategoryMetrics(tp=vals[0], fp=vals[1], fn=vals[2])
        for cat, vals in counts.items()
    }


def _generate_synthetic_samples(
    work_dir: Path,
    *,
    num_images: int = 4,
    num_video_frames: int = 12,
) -> tuple[list[tuple[Path, list[GroundTruthBox]]], Path]:
    """Generate non-sensitive synthetic 1080p images and a 720p video clip."""
    samples: list[tuple[Path, list[GroundTruthBox]]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX

    for idx in range(num_images):
        img_path = work_dir / f"synth_doc_{idx}.png"
        canvas = np.full((1080, 1920, 3), 255, dtype=np.uint8)

        # Synthetic non-real PII lines + one negative control receipt number.
        lines = [
            ("nik", f"NIK: 3273011{idx}0599000{idx + 1}", (80, 180)),
            ("phone", f"HP: 08123456789{idx}", (80, 300)),
            ("email", f"EMAIL: demo{idx}@example.co.id", (80, 420)),
        ]
        gts: list[GroundTruthBox] = []
        for cat, text, (ox, oy) in lines:
            cv2.putText(canvas, text, (ox, oy), font, 1.2, (0, 0, 0), 3)
            (tw, th), baseline = cv2.getTextSize(text, font, 1.2, 3)
            gts.append(
                GroundTruthBox(
                    category=cat,  # type: ignore[arg-type]
                    bbox=(float(ox), float(oy - th - 6), float(ox + tw), float(oy + baseline + 6)),
                )
            )

        cv2.putText(canvas, "NO. RESI: 8800997788665544", (80, 560), font, 1.2, (0, 0, 0), 3)
        cv2.imwrite(str(img_path), canvas)
        samples.append((img_path, gts))

    video_path = work_dir / "synth_clip.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        24.0,
        (1280, 720),
    )
    for f_idx in range(num_video_frames):
        frame = np.full((720, 1280, 3), 245, dtype=np.uint8)
        x_shift = 60 + f_idx * 10
        cv2.putText(frame, "HP: 081234567890", (x_shift, 200), font, 1.1, (0, 0, 0), 2)
        writer.write(frame)
    writer.release()

    return samples, video_path


def run_synthetic_benchmark(
    *,
    num_images: int = 4,
    num_video_frames: int = 12,
    orchestrator: RedactionOrchestrator | None = None,
) -> dict[str, object]:
    """Run an end-to-end synthetic benchmark returning quality and latency metrics."""
    runner = orchestrator or RedactionOrchestrator(allow_missing_weights=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        samples, video_path = _generate_synthetic_samples(
            work_dir,
            num_images=num_images,
            num_video_frames=num_video_frames,
        )

        img_cfg = RedactionConfig(
            blur_type="solid_box",
            padding_ratio=0.12,
            targets=["nik", "phone", "email"],
        )
        all_preds: list[DetectionBox] = []
        all_gts: list[GroundTruthBox] = []
        latencies_ms: list[float] = []

        for idx, (img_path, gts) in enumerate(samples):
            out_path = work_dir / f"out_{idx}.png"
            t0 = time.perf_counter()
            job, _ = runner.redact_image(img_path, out_path, img_cfg)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            for det in job.detections:
                all_preds.append(det.model_copy(update={"frame_idx": idx}))
            for gt in gts:
                all_gts.append(
                    GroundTruthBox(category=gt.category, bbox=gt.bbox, frame_idx=idx)
                )

        cat_metrics = evaluate_predictions(all_preds, all_gts, iou_threshold=0.20)

        vid_cfg = RedactionConfig(
            blur_type="mosaic",
            video_detect_interval=2,
            ocr_keyframe_interval=4,
            targets=["face", "phone"],
        )
        vid_out = work_dir / "out_clip.mp4"
        vt0 = time.perf_counter()
        _, vid_audit = runner.redact_video(video_path, vid_out, vid_cfg)
        vid_elapsed_s = max(1e-6, time.perf_counter() - vt0)
        video_fps = vid_audit.media.total_frames / vid_elapsed_s

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    return {
        "device": runner.settings.vision_device,
        "cuda_available": torch.cuda.is_available(),
        "image_samples": num_images,
        "image_mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
        "video_frames": vid_audit.media.total_frames,
        "video_effective_fps": round(video_fps, 2),
        "peak_vram_mib": peak_vram_mib,
        "categories": {
            cat: {
                "tp": m.tp,
                "fp": m.fp,
                "fn": m.fn,
                "recall": round(m.recall, 4),
                "precision": round(m.precision, 4),
            }
            for cat, m in cat_metrics.items()
        },
    }


def format_markdown_report(report: dict[str, object]) -> str:
    """Format benchmark dictionary into a README-ready Markdown summary."""
    lines = [
        "### Benchmark Summary",
        f"- **CUDA Available:** `{report['cuda_available']}` (`{report['device']}`)",
        f"- **Image Mean Latency (1080p):** `{report['image_mean_latency_ms']} ms` "
        f"({report['image_samples']} images)",
        f"- **Video Effective Throughput (720p):** `{report['video_effective_fps']} FPS` "
        f"({report['video_frames']} frames)",
        f"- **Peak PyTorch CUDA VRAM:** `{report['peak_vram_mib']} MiB`",
        "",
        "| Category | TP | FP | FN | Recall | Precision |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    categories: dict[str, dict[str, float | int]] = report["categories"]  # type: ignore[assignment]
    for cat, stats in categories.items():
        lines.append(
            f"| {cat} | {stats['tp']} | {stats['fp']} | {stats['fn']} | "
            f"{stats['recall']:.1%} | {stats['precision']:.1%} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running synthetic RedactLens benchmarks."""
    parser = argparse.ArgumentParser(description="Run RedactLens CV/OCR benchmark.")
    parser.add_argument("--images", type=int, default=4, help="Number of synthetic 1080p images.")
    parser.add_argument("--frames", type=int, default=12, help="Number of synthetic 720p frames.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    report = run_synthetic_benchmark(num_images=args.images, num_video_frames=args.frames)
    print(format_markdown_report(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
