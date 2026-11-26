"""Bounding box deduplication (per-category NMS) and safe symmetric padding."""

from collections import defaultdict
from collections.abc import Sequence

from src.schemas import DetectionBox, PIITarget

BBoxTuple = tuple[float, float, float, float]


def compute_iou(box_a: BBoxTuple, box_b: BBoxTuple) -> float:
    """Compute Intersection-over-Union (IoU) between two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def pad_bbox(
    bbox: BBoxTuple,
    padding_ratio: float,
    frame_width: int,
    frame_height: int,
) -> BBoxTuple | None:
    """Expand bbox width and height symmetrically by ``padding_ratio`` and clamp to frame."""
    if frame_width <= 0 or frame_height <= 0:
        return None
    if padding_ratio < 0.0:
        raise ValueError("padding_ratio must be non-negative")

    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    dx = (w * padding_ratio) * 0.5
    dy = (h * padding_ratio) * 0.5

    nx1 = max(0.0, min(float(frame_width), x1 - dx))
    ny1 = max(0.0, min(float(frame_height), y1 - dy))
    nx2 = max(0.0, min(float(frame_width), x2 + dx))
    ny2 = max(0.0, min(float(frame_height), y2 + dy))

    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return (round(nx1, 2), round(ny1, 2), round(nx2, 2), round(ny2, 2))


def fuse_detections(
    detections: Sequence[DetectionBox],
    *,
    frame_width: int,
    frame_height: int,
    padding_ratio: float = 0.12,
    iou_threshold: float = 0.50,
) -> list[DetectionBox]:
    """Deduplicate overlapping same-category boxes via NMS and apply safe padding."""
    if not detections:
        return []
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive")
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("iou_threshold must be between 0.0 and 1.0")

    grouped: dict[tuple[int, PIITarget], list[DetectionBox]] = defaultdict(list)
    for det in detections:
        grouped[(det.frame_idx, det.category)].append(det)

    fused: list[DetectionBox] = []
    for key in sorted(grouped):
        candidates = sorted(grouped[key], key=lambda item: item.confidence, reverse=True)
        kept: list[DetectionBox] = []
        for candidate in candidates:
            if any(
                compute_iou(candidate.bbox, existing.bbox) > iou_threshold
                for existing in kept
            ):
                continue
            kept.append(candidate)

        for item in kept:
            padded = pad_bbox(item.bbox, padding_ratio, frame_width, frame_height)
            if padded is None:
                continue
            fused.append(item.model_copy(update={"bbox": padded}))

    return fused
