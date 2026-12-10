"""Unit tests for Indonesian PII regex, validation, and anti-false-positive rules."""

from src.detectors.pii_analyzer import (
    OCRToken,
    PIIAnalyzer,
    is_valid_nik_structure,
    passes_luhn,
)


def test_nik_structure_validation_handles_male_female_and_invalid_dates() -> None:
    # Male birth date 12-05-1999 (prov 32)
    assert is_valid_nik_structure("3273011205990001") is True
    # Female birth date +40 => 52-05-1999
    assert is_valid_nik_structure("3273015205990002") is True
    # Invalid day=77, month=77
    assert is_valid_nik_structure("9999887777660001") is False


def test_luhn_check_valid_and_invalid() -> None:
    assert passes_luhn("4532015112830366") is True
    assert passes_luhn("4532015112830367") is False


def test_pii_analyzer_detects_nik_phone_email_and_drops_raw_text() -> None:
    analyzer = PIIAnalyzer()
    tokens = [
        OCRToken(text="NIK:", bbox=(10.0, 10.0, 60.0, 35.0), confidence=0.95),
        OCRToken(text="3273-0112-0599-0001", bbox=(70.0, 10.0, 290.0, 35.0), confidence=0.88),
        OCRToken(text="327301 520599 0002", bbox=(70.0, 36.0, 290.0, 48.0), confidence=0.87),
        OCRToken(text="+62 812-3456-7890", bbox=(10.0, 50.0, 230.0, 75.0), confidence=0.91),
        OCRToken(text="user.test@example.co.id", bbox=(10.0, 90.0, 260.0, 115.0), confidence=0.93),
    ]

    detections = analyzer.analyze(tokens, frame_idx=2)
    categories = [d.category for d in detections]

    assert categories == ["nik", "nik", "phone", "email"]
    assert all(d.source == "ocr" for d in detections)
    assert all(d.frame_idx == 2 for d in detections)

    # Zero-PII guarantee: serialized JSON must never contain raw PII strings.
    serialized = " ".join(d.model_dump_json() for d in detections)
    assert "3273" not in serialized
    assert "812" not in serialized
    assert "user.test" not in serialized


def test_pii_analyzer_suppresses_random_16_digit_receipt_number() -> None:
    analyzer = PIIAnalyzer()
    tokens = [
        OCRToken(text="NO. RESI", bbox=(10.0, 10.0, 100.0, 35.0), confidence=0.95),
        OCRToken(text="8800997788665544", bbox=(110.0, 10.0, 310.0, 35.0), confidence=0.92),
        OCRToken(text="TOTAL RP 125.000", bbox=(10.0, 50.0, 200.0, 75.0), confidence=0.94),
    ]

    detections = analyzer.analyze(tokens)
    assert detections == []


def test_pii_analyzer_detects_bank_account_only_with_context_or_luhn() -> None:
    analyzer = PIIAnalyzer()
    tokens = [
        OCRToken(text="No. Rekening BCA", bbox=(10.0, 10.0, 180.0, 35.0), confidence=0.95),
        OCRToken(text="1234567890", bbox=(190.0, 10.0, 310.0, 35.0), confidence=0.90),
        # Unrelated 10-digit barcode without banking context should be ignored.
        OCRToken(text="9876543210", bbox=(10.0, 250.0, 130.0, 275.0), confidence=0.90),
    ]

    detections = analyzer.analyze(tokens, targets=["bank_card"])
    assert len(detections) == 1
    assert detections[0].category == "bank_card"
    assert detections[0].bbox == (190.0, 10.0, 310.0, 35.0)


def test_pii_analyzer_merges_horizontally_split_nik_and_phone_tokens() -> None:
    analyzer = PIIAnalyzer()
    tokens = [
        # Split 4-chunk NIK on y=20..44
        OCRToken(text="3273", bbox=(50.0, 20.0, 100.0, 44.0), confidence=0.92),
        OCRToken(text="0112", bbox=(110.0, 21.0, 160.0, 44.0), confidence=0.91),
        OCRToken(text="0599", bbox=(170.0, 20.0, 220.0, 45.0), confidence=0.90),
        OCRToken(text="0001", bbox=(230.0, 20.0, 280.0, 44.0), confidence=0.93),
        # Split phone on y=80..104
        OCRToken(text="+62", bbox=(50.0, 80.0, 90.0, 104.0), confidence=0.90),
        OCRToken(text="812", bbox=(98.0, 80.0, 138.0, 104.0), confidence=0.89),
        OCRToken(text="3456", bbox=(146.0, 80.0, 196.0, 104.0), confidence=0.91),
        OCRToken(text="7890", bbox=(204.0, 80.0, 254.0, 104.0), confidence=0.92),
    ]

    detections = analyzer.analyze(tokens, targets=["nik", "phone"])
    assert [d.category for d in detections] == ["nik", "phone"]
    assert detections[0].bbox == (50.0, 20.0, 280.0, 45.0)
    assert detections[1].bbox == (50.0, 80.0, 254.0, 104.0)


def test_pii_analyzer_detects_multiple_categories_inside_single_token() -> None:
    analyzer = PIIAnalyzer()
    tokens = [
        OCRToken(
            text="WA 081234567890 | mail@example.com",
            bbox=(10.0, 10.0, 420.0, 40.0),
            confidence=0.91,
        )
    ]
    detections = analyzer.analyze(tokens, targets=["phone", "email"])
    assert {d.category for d in detections} == {"phone", "email"}
