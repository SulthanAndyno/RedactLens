"""OCR engine wrapper powered by RapidOCR (PP-OCRv4 ONNX) and PIIAnalyzer."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.detectors.base import (
    BaseDetector,
    ensure_bgr,
    resize_for_inference,
    scale_bbox_to_original,
    validate_frame,
)
from src.detectors.pii_analyzer import OCRToken, PIIAnalyzer
from src.schemas import DetectionBox, PIITarget


def polygon_to_bbox(polygon: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Convert an OCR polygon of 2D points into an axis-aligned ``(x1, y1, x2, y2)`` bbox."""
    if not polygon:
        raise ValueError("OCR polygon cannot be empty")
    xs = [float(pt[0]) for pt in polygon]
    ys = [float(pt[1]) for pt in polygon]
    return (min(xs), min(ys), max(xs), max(ys))


class OCREngine:
    """CPU-friendly ONNX OCR extractor keeping RTX 3050 VRAM free for vision models."""

    def __init__(
        self,
        *,
        max_infer_side: int = 1600,
        engine: Any | None = None,
    ) -> None:
        self.max_infer_side = max_infer_side
        self._engine = engine

    def _load_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract_tokens(self, frame: np.ndarray) -> list[OCRToken]:
        """Run OCR on a frame and return ephemeral ``OCRToken`` items at original scale."""
        orig_w, orig_h = validate_frame(frame)
        bgr = ensure_bgr(frame)
        infer_frame, scale_x, scale_y = resize_for_inference(bgr, max_side=self.max_infer_side)

        engine = self._load_engine()
        raw_results, _ = engine(infer_frame)
        if not raw_results:
            return []

        tokens: list[OCRToken] = []
        for item in raw_results:
            if len(item) < 3:
                continue
            polygon, text, conf = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue

            raw_bbox = polygon_to_bbox(polygon)
            mapped = scale_bbox_to_original(
                raw_bbox,
                scale_x=scale_x,
                scale_y=scale_y,
                orig_width=orig_w,
                orig_height=orig_h,
            )
            if mapped is None:
                continue

            tokens.append(
                OCRToken(
                    text=text,
                    bbox=mapped,
                    confidence=max(0.0, min(1.0, conf)),
                )
            )
        return tokens


class OCRPiiDetector(BaseDetector):
    """Combined OCR + Indonesian PII classifier emitting Zero-PII DetectionBox items."""

    category = "nik"
    source = "ocr"

    def __init__(
        self,
        *,
        ocr_engine: OCREngine | None = None,
        analyzer: PIIAnalyzer | None = None,
        targets: Sequence[PIITarget] | None = None,
        default_confidence: float = 0.45,
    ) -> None:
        self.ocr_engine = ocr_engine or OCREngine()
        self.analyzer = analyzer or PIIAnalyzer(default_confidence=default_confidence)
        self.targets = list(targets) if targets is not None else ["nik", "phone", "email"]
        self.default_confidence = default_confidence

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_idx: int = 0,
        confidence_threshold: float | None = None,
        targets: Sequence[PIITarget] | None = None,
    ) -> list[DetectionBox]:
        tokens = self.ocr_engine.extract_tokens(frame)
        if not tokens:
            return []
        active_targets = targets if targets is not None else self.targets
        conf = self.default_confidence if confidence_threshold is None else confidence_threshold
        return self.analyzer.analyze(
            tokens,
            targets=active_targets,
            frame_idx=frame_idx,
            confidence_threshold=conf,
        )
