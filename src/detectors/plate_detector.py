"""License plate detector powered by YoloVisionDetector."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.detectors.yolo_detector import YoloVisionDetector

DEFAULT_PLATE_WEIGHTS: tuple[Path, ...] = (
    Path("models/license_plate_yolo.pt"),
    Path("models/license_plate_yolo.onnx"),
)


def _resolve_plate_weights(model_path: str | Path | None) -> Path:
    if model_path is not None:
        return Path(model_path)
    for candidate in DEFAULT_PLATE_WEIGHTS:
        if candidate.exists():
            return candidate
    return DEFAULT_PLATE_WEIGHTS[0]


class PlateDetector(YoloVisionDetector):
    """Detect vehicle license plates with CUDA FP16 support and adaptive scaling."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        device: str = "cuda:0",
        half_precision: bool = True,
        max_infer_side: int = 1280,
        default_confidence: float = 0.45,
        target_class_ids: Iterable[int] | None = None,
        target_class_names: Iterable[str] | None = None,
        allow_missing: bool = False,
        model: Any | None = None,
    ) -> None:
        super().__init__(
            category="license_plate",
            model_path=_resolve_plate_weights(model_path),
            device=device,
            half_precision=half_precision,
            max_infer_side=max_infer_side,
            default_confidence=default_confidence,
            target_class_ids=target_class_ids,
            target_class_names=target_class_names,
            allow_missing=allow_missing,
            model=model,
        )
