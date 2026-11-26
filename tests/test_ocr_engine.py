"""Unit and synthetic integration tests for OCREngine and OCRPiiDetector."""

import cv2
import numpy as np
import pytest

from src.detectors.ocr_engine import OCREngine, OCRPiiDetector, polygon_to_bbox


class _StubRapidOCR:
    def __init__(self, items: list[list[object]] | None) -> None:
        self._items = items
        self.shapes: list[tuple[int, ...]] = []

    def __call__(self, image: np.ndarray) -> tuple[list[list[object]] | None, list[float]]:
        self.shapes.append(image.shape)
        return self._items, [0.01, 0.01, 0.01]


def test_polygon_to_bbox_computes_axis_aligned_bounds() -> None:
    poly = [[10.0, 22.0], [110.0, 18.0], [112.0, 48.0], [8.0, 50.0]]
    assert polygon_to_bbox(poly) == (8.0, 18.0, 112.0, 50.0)

    with pytest.raises(ValueError, match="empty"):
        polygon_to_bbox([])


def test_ocr_engine_scales_tokens_back_to_original_resolution() -> None:
    # 3200x1600 resized to max_side=1600 => 1600x800 (scale = 2.0)
    stub = _StubRapidOCR(
        [
            [[[20.0, 10.0], [200.0, 10.0], [200.0, 30.0], [20.0, 30.0]], "3273011205990001", 0.96],
            [[[10.0, 50.0], [80.0, 50.0], [80.0, 70.0], [10.0, 70.0]], "   ", 0.99],
        ]
    )
    engine = OCREngine(max_infer_side=1600, engine=stub)
    frame = np.zeros((1600, 3200, 3), dtype=np.uint8)

    tokens = engine.extract_tokens(frame)
    assert stub.shapes == [(800, 1600, 3)]
    assert len(tokens) == 1
    assert tokens[0].text == "3273011205990001"
    assert tokens[0].bbox == (40.0, 20.0, 400.0, 60.0)


def test_ocr_engine_handles_empty_ocr_output() -> None:
    engine = OCREngine(engine=_StubRapidOCR(None))
    assert engine.extract_tokens(np.zeros((100, 100, 3), dtype=np.uint8)) == []


def test_ocr_pii_detector_real_synthetic_image_end_to_end() -> None:
    img = np.full((260, 720, 3), 255, dtype=np.uint8)
    lines = [
        ("NIK: 3273011205990001", (20, 55)),
        ("HP: 081234567890", (20, 115)),
        ("EMAIL: user.demo@example.com", (20, 175)),
        ("TOTAL: 50000", (20, 235)),
    ]
    for text, origin in lines:
        cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    detector = OCRPiiDetector()
    detections = detector.detect(img, frame_idx=0)
    categories = {d.category for d in detections}

    assert {"nik", "phone", "email"}.issubset(categories)
    assert len(detections) == 3

    serialized = " ".join(d.model_dump_json() for d in detections)
    assert "3273011205990001" not in serialized
    assert "081234567890" not in serialized
    assert "user.demo" not in serialized
