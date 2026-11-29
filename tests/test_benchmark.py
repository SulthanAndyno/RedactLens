"""Unit and end-to-end tests for scripts.benchmark."""

from scripts.benchmark import (
    GroundTruthBox,
    evaluate_predictions,
    format_markdown_report,
    run_synthetic_benchmark,
)
from src.schemas import DetectionBox


def test_evaluate_predictions_computes_tp_fp_fn() -> None:
    preds = [
        DetectionBox(
            id="p1",
            category="nik",
            source="ocr",
            bbox=(10.0, 10.0, 100.0, 40.0),
            confidence=0.95,
        ),
        DetectionBox(
            id="p2",
            category="nik",
            source="ocr",
            bbox=(300.0, 300.0, 380.0, 330.0),
            confidence=0.80,
        ),
    ]
    gts = [
        GroundTruthBox(category="nik", bbox=(12.0, 10.0, 98.0, 40.0)),
        GroundTruthBox(category="phone", bbox=(10.0, 80.0, 120.0, 110.0)),
    ]

    metrics = evaluate_predictions(preds, gts, iou_threshold=0.50)
    assert metrics["nik"].tp == 1
    assert metrics["nik"].fp == 1
    assert metrics["nik"].fn == 0
    assert metrics["nik"].recall == 1.0
    assert metrics["nik"].precision == 0.5
    assert metrics["phone"].fn == 1
    assert metrics["phone"].recall == 0.0


def test_run_synthetic_benchmark_end_to_end() -> None:
    report = run_synthetic_benchmark(num_images=2, num_video_frames=6)
    assert report["image_samples"] == 2
    assert report["video_frames"] == 6
    assert report["image_mean_latency_ms"] > 0
    assert report["video_effective_fps"] > 0

    categories = report["categories"]
    assert {"nik", "phone", "email"}.issubset(set(categories))
    assert categories["nik"]["recall"] == 1.0
    assert categories["email"]["recall"] == 1.0

    md = format_markdown_report(report)
    assert "| Category | TP | FP | FN | Recall | Precision |" in md
