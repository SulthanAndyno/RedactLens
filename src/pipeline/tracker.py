"""Temporal bounding-box tracker for anti-flicker video redaction."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.detectors.base import make_detection_box
from src.pipeline.box_fusion import BBoxTuple, compute_iou
from src.schemas import DetectionBox, DetectionSource, PIITarget


@dataclass(slots=True)
class _TrackState:
    track_id: int
    category: PIITarget
    source: DetectionSource
    bbox: BBoxTuple
    confidence: float
    age: int = 0
    last_seen_frame: int = 0


def _ema_bbox(prev_bbox: BBoxTuple, new_bbox: BBoxTuple, alpha: float) -> BBoxTuple:
    inv = 1.0 - alpha
    return (
        round(alpha * new_bbox[0] + inv * prev_bbox[0], 2),
        round(alpha * new_bbox[1] + inv * prev_bbox[1], 2),
        round(alpha * new_bbox[2] + inv * prev_bbox[2], 2),
        round(alpha * new_bbox[3] + inv * prev_bbox[3], 2),
    )


class TemporalTracker:
    """Maintains stable track IDs, EMA smoothing, and persistence across video frames."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.30,
        max_age: int = 5,
        ema_alpha: float = 0.65,
        next_id_fn: Callable[[], int] | None = None,
    ) -> None:
        if not (0.0 <= iou_threshold <= 1.0):
            raise ValueError("iou_threshold must be between 0.0 and 1.0")
        if max_age < 0:
            raise ValueError("max_age must be non-negative")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be in (0.0, 1.0]")

        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.ema_alpha = ema_alpha
        self._next_track_id = 1
        self._next_id_fn = next_id_fn
        self._tracks: dict[int, _TrackState] = {}

    def reset(self) -> None:
        """Clear all active tracks and reset track ID assignment."""
        self._tracks.clear()
        self._next_track_id = 1

    def _emit_active_boxes(self, *, frame_idx: int) -> list[DetectionBox]:
        boxes: list[DetectionBox] = []
        for track_id in sorted(self._tracks):
            track = self._tracks[track_id]
            boxes.append(
                make_detection_box(
                    category=track.category,
                    source=track.source,
                    bbox=track.bbox,
                    confidence=track.confidence,
                    frame_idx=frame_idx,
                    track_id=track.track_id,
                )
            )
        return boxes

    def update(
        self,
        detections: Sequence[DetectionBox],
        *,
        frame_idx: int,
    ) -> list[DetectionBox]:
        """Match detections on a detection frame against active tracks and age missed ones."""
        # Build candidate (iou, track_id, det_idx) pairs within the same category.
        pairs: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            for track_id, track in self._tracks.items():
                if track.category != det.category:
                    continue
                iou = compute_iou(track.bbox, det.bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, track_id, det_idx))

        pairs.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for _iou, track_id, det_idx in pairs:
            if track_id in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(track_id)
            matched_dets.add(det_idx)

            track = self._tracks[track_id]
            det = detections[det_idx]
            track.bbox = _ema_bbox(track.bbox, det.bbox, self.ema_alpha)
            track.confidence = det.confidence
            track.source = det.source
            track.age = 0
            track.last_seen_frame = frame_idx

        # Age unmatched tracks and prune expired ones.
        expired_ids: list[int] = []
        for track_id, track in self._tracks.items():
            if track_id in matched_tracks:
                continue
            track.age += 1
            if track.age > self.max_age:
                expired_ids.append(track_id)

        for track_id in expired_ids:
            del self._tracks[track_id]

        # Register newly appeared detections.
        for det_idx, det in enumerate(detections):
            if det_idx in matched_dets:
                continue
            if self._next_id_fn is not None:
                tid = self._next_id_fn()
            else:
                tid = self._next_track_id
                self._next_track_id += 1
            self._tracks[tid] = _TrackState(
                track_id=tid,
                category=det.category,
                source=det.source,
                bbox=det.bbox,
                confidence=det.confidence,
                age=0,
                last_seen_frame=frame_idx,
            )

        return self._emit_active_boxes(frame_idx=frame_idx)

    def predict(self, *, frame_idx: int) -> list[DetectionBox]:
        """Return currently active tracks for an intermediate skipped video frame."""
        return self._emit_active_boxes(frame_idx=frame_idx)
