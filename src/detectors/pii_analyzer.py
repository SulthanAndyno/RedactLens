"""Indonesian PII text analyzer with regex, structural validation, and context scoring."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from src.detectors.base import make_detection_box
from src.schemas import DetectionBox, PIITarget

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+62|62|0)[\s.\-]?8[1-9][0-9\s.\-]{6,13}(?!\d)")
_NIK_CANDIDATE_RE = re.compile(r"(?<!\d)[1-9](?:[\s.\-]?\d){15}(?!\d)")
_ACCOUNT_CANDIDATE_RE = re.compile(r"(?<!\d)\d(?:[\d\s\-]{8,21}\d)(?!\d)")

_NIK_KEYWORDS = ("nik", "ktp", "no. induk", "no induk", "nomor induk", "kartu keluarga", "kk")
_PHONE_KEYWORDS = ("hp", "no hp", "no. hp", "telp", "telepon", "wa", "whatsapp", "phone", "call")
_BANK_KEYWORDS = (
    "rek",
    "rekening",
    "no rek",
    "no. rek",
    "bca",
    "bri",
    "bni",
    "mandiri",
    "bsi",
    "cimb",
    "card",
    "kartu",
    "debit",
    "kredit",
    "va",
    "virtual account",
)


@dataclass(frozen=True, slots=True)
class OCRToken:
    """Ephemeral OCR result held only in memory during PII classification."""

    text: str
    bbox: tuple[float, float, float, float]
    confidence: float


def _digits_only(text: str) -> str:
    return re.sub(r"\D", "", text)


def is_valid_nik_structure(digits: str) -> bool:
    """Check 16-digit Indonesian NIK province and DDMMYY birth-date structure."""
    if len(digits) != 16 or not digits.isdigit():
        return False

    province = int(digits[0:2])
    if province < 11 or province > 99:
        return False

    day = int(digits[6:8])
    if day > 40:
        day -= 40
    month = int(digits[8:10])
    return 1 <= day <= 31 and 1 <= month <= 12


def passes_luhn(digits: str) -> bool:
    """Validate payment card numbers using the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _has_nearby_keyword(
    target: OCRToken,
    tokens: Sequence[OCRToken],
    keywords: tuple[str, ...],
) -> bool:
    """Check whether the token itself or a nearby token contains a context keyword."""
    lowered_self = target.text.lower()
    if any(kw in lowered_self for kw in keywords):
        return True

    tx, ty = _bbox_center(target.bbox)
    target_h = max(12.0, target.bbox[3] - target.bbox[1])
    target_w = max(24.0, target.bbox[2] - target.bbox[0])
    max_dy = target_h * 2.5
    max_dx = max(target_w * 2.5, 320.0)

    for other in tokens:
        if other is target:
            continue
        ox, oy = _bbox_center(other.bbox)
        if abs(oy - ty) <= max_dy and abs(ox - tx) <= max_dx:
            lowered_other = other.text.lower()
            if any(kw in lowered_other for kw in keywords):
                return True
    return False


def _vertical_overlap_ratio(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    inter_y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    min_h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
    return inter_y / min_h


def _is_mergeable_fragment(text: str) -> bool:
    """Return True if a token looks like a split numeric/phone PII fragment."""
    stripped = text.strip()
    if not stripped or len(stripped) > 20:
        return False
    digit_count = sum(ch.isdigit() for ch in stripped)
    if digit_count == 0:
        return False
    # Allow digits with common separators/plus prefix, avoiding full prose words.
    allowed_chars = set("0123456789+-. ()")
    return all(ch in allowed_chars for ch in stripped)


def merge_horizontal_fragments(tokens: Sequence[OCRToken]) -> list[OCRToken]:
    """Merge horizontally adjacent numeric/phone fragments on the same text line."""
    candidates = [t for t in tokens if _is_mergeable_fragment(t.text)]
    if len(candidates) < 2:
        return []

    # Group into horizontal text lines by vertical overlap first (handles +/- few px jitter),
    # then sort left-to-right within each line before splitting on large horizontal gaps.
    lines: list[list[OCRToken]] = []
    for token in sorted(candidates, key=lambda t: (t.bbox[1], t.bbox[0])):
        placed = False
        for line in lines:
            if _vertical_overlap_ratio(line[0].bbox, token.bbox) >= 0.45:
                line.append(token)
                placed = True
                break
        if not placed:
            lines.append([token])

    merged_groups: list[list[OCRToken]] = []
    for line in lines:
        line.sort(key=lambda t: t.bbox[0])
        current_group: list[OCRToken] = [line[0]]
        for token in line[1:]:
            prev = current_group[-1]
            max_h = max(12.0, prev.bbox[3] - prev.bbox[1], token.bbox[3] - token.bbox[1])
            gap_x = token.bbox[0] - prev.bbox[2]
            if -0.25 * max_h <= gap_x <= 2.2 * max_h:
                current_group.append(token)
            else:
                merged_groups.append(current_group)
                current_group = [token]
        merged_groups.append(current_group)

    merged_tokens: list[OCRToken] = []
    for group in merged_groups:
        if len(group) < 2:
            continue
        merged_text = " ".join(t.text.strip() for t in group)
        x1 = min(t.bbox[0] for t in group)
        y1 = min(t.bbox[1] for t in group)
        x2 = max(t.bbox[2] for t in group)
        y2 = max(t.bbox[3] for t in group)
        min_conf = min(t.confidence for t in group)
        merged_tokens.append(
            OCRToken(text=merged_text, bbox=(x1, y1, x2, y2), confidence=min_conf)
        )
    return merged_tokens


class PIIAnalyzer:
    """Classify Indonesian PII tokens into Zero-PII DetectionBox instances."""

    def __init__(self, default_confidence: float = 0.45) -> None:
        self.default_confidence = default_confidence

    def _classify_token(
        self,
        token: OCRToken,
        all_tokens: Sequence[OCRToken],
        active_targets: set[PIITarget],
    ) -> list[tuple[PIITarget, float]]:
        text = token.text.strip()
        if not text:
            return []

        base_conf = max(0.0, min(1.0, float(token.confidence)))
        matches: list[tuple[PIITarget, float]] = []

        if "email" in active_targets and _EMAIL_RE.search(text):
            matches.append(("email", min(1.0, max(base_conf, 0.90))))

        if "nik" in active_targets:
            for match in _NIK_CANDIDATE_RE.finditer(text):
                digits = _digits_only(match.group(0))
                if len(digits) != 16:
                    continue
                valid_struct = is_valid_nik_structure(digits)
                has_ctx = _has_nearby_keyword(token, all_tokens, _NIK_KEYWORDS)
                if valid_struct or has_ctx:
                    score = min(1.0, base_conf + (0.10 if has_ctx else 0.0))
                    matches.append(("nik", score))
                    break

        if "phone" in active_targets:
            for match in _PHONE_RE.finditer(text):
                digits = _digits_only(match.group(0))
                if 9 <= len(digits) <= 14:
                    has_ctx = _has_nearby_keyword(token, all_tokens, _PHONE_KEYWORDS)
                    score = min(1.0, base_conf + (0.08 if has_ctx else 0.0))
                    matches.append(("phone", score))
                    break

        if "bank_card" in active_targets:
            has_ctx = _has_nearby_keyword(token, all_tokens, _BANK_KEYWORDS)
            for match in _ACCOUNT_CANDIDATE_RE.finditer(text):
                digits = _digits_only(match.group(0))
                if len(digits) == 16 and is_valid_nik_structure(digits):
                    continue
                if (has_ctx and 10 <= len(digits) <= 19) or passes_luhn(digits):
                    score = min(1.0, base_conf + (0.08 if has_ctx else 0.0))
                    matches.append(("bank_card", score))
                    break

        return matches

    def analyze(
        self,
        tokens: Sequence[OCRToken],
        *,
        targets: Sequence[PIITarget] | None = None,
        frame_idx: int = 0,
        confidence_threshold: float | None = None,
    ) -> list[DetectionBox]:
        """Convert ephemeral OCR tokens into Zero-PII ``DetectionBox`` detections."""
        active_targets: set[PIITarget] = set(
            targets if targets is not None else ("nik", "phone", "email", "bank_card")
        )
        threshold = (
            self.default_confidence if confidence_threshold is None else confidence_threshold
        )

        detections: list[DetectionBox] = []
        unmatched_tokens: list[OCRToken] = []

        # Pass 1: classify individual tokens first to preserve tightest bboxes.
        for token in tokens:
            if token.confidence < threshold:
                continue
            classified = self._classify_token(token, tokens, active_targets)
            matched_any = False
            for category, score in classified:
                if score < threshold:
                    continue
                matched_any = True
                detections.append(
                    make_detection_box(
                        category=category,
                        source="ocr",
                        bbox=token.bbox,
                        confidence=score,
                        frame_idx=frame_idx,
                    )
                )
            if not matched_any:
                unmatched_tokens.append(token)

        # Pass 2: merge split horizontal numeric/phone fragments and re-classify.
        for merged in merge_horizontal_fragments(unmatched_tokens):
            for category, score in self._classify_token(merged, tokens, active_targets):
                if score < threshold:
                    continue
                detections.append(
                    make_detection_box(
                        category=category,
                        source="ocr",
                        bbox=merged.bbox,
                        confidence=score,
                        frame_idx=frame_idx,
                    )
                )

        return detections
