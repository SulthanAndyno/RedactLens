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


class PIIAnalyzer:
    """Classify Indonesian PII tokens into Zero-PII DetectionBox instances."""

    def __init__(self, default_confidence: float = 0.45) -> None:
        self.default_confidence = default_confidence

    def _classify_token(
        self,
        token: OCRToken,
        all_tokens: Sequence[OCRToken],
        active_targets: set[PIITarget],
    ) -> tuple[PIITarget, float] | None:
        text = token.text.strip()
        if not text:
            return None

        base_conf = max(0.0, min(1.0, float(token.confidence)))

        if "email" in active_targets and _EMAIL_RE.search(text):
            return ("email", min(1.0, max(base_conf, 0.90)))

        if "nik" in active_targets:
            for match in _NIK_CANDIDATE_RE.finditer(text):
                digits = _digits_only(match.group(0))
                if len(digits) != 16:
                    continue
                valid_struct = is_valid_nik_structure(digits)
                has_ctx = _has_nearby_keyword(token, all_tokens, _NIK_KEYWORDS)
                if valid_struct or has_ctx:
                    score = min(1.0, base_conf + (0.10 if has_ctx else 0.0))
                    return ("nik", score)

        if "phone" in active_targets:
            for match in _PHONE_RE.finditer(text):
                digits = _digits_only(match.group(0))
                if 9 <= len(digits) <= 14:
                    has_ctx = _has_nearby_keyword(token, all_tokens, _PHONE_KEYWORDS)
                    score = min(1.0, base_conf + (0.08 if has_ctx else 0.0))
                    return ("phone", score)

        if "bank_card" in active_targets:
            has_ctx = _has_nearby_keyword(token, all_tokens, _BANK_KEYWORDS)
            for match in _ACCOUNT_CANDIDATE_RE.finditer(text):
                digits = _digits_only(match.group(0))
                if len(digits) == 16 and is_valid_nik_structure(digits):
                    continue
                if (has_ctx and 10 <= len(digits) <= 19) or passes_luhn(digits):
                    score = min(1.0, base_conf + (0.08 if has_ctx else 0.0))
                    return ("bank_card", score)

        return None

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
        for token in tokens:
            if token.confidence < threshold:
                continue
            classified = self._classify_token(token, tokens, active_targets)
            if classified is None:
                continue

            category, score = classified
            if score < threshold:
                continue

            detections.append(
                make_detection_box(
                    category=category,
                    source="ocr",
                    bbox=token.bbox,
                    confidence=score,
                    frame_idx=frame_idx,
                )
            )
        return detections
