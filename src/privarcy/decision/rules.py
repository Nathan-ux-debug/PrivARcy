"""Regex-based PII detection rules for OCR'd text.

Deliberately simple, readable patterns rather than a full PII-detection
library — good enough to catch clearly-structured PII (card numbers, SSNs,
emails, phone numbers) in OCR output, with the understanding that OCR
text is noisy (misread characters, missing spaces) so these are
intentionally a bit permissive rather than pixel-perfect format validators.
"""

import re
from typing import List, Tuple

PII_PATTERNS = {
    # 13-19 digits, optionally grouped by spaces/dashes — covers most card
    # network formats. Unseparated 13-19 digit runs are sanity-checked with Luhn
    # in _match_accepted() to cut false positives on timestamps/barcodes.
    "credit_card_number": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    # US Social Security Number format: 123-45-6789
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}\b"),
    # Matches US-style, Philippine (+63 9XX / 09XX), and general international phone numbers.
    "phone_number": re.compile(
        r"(?:\+?63[ -]?9\d{2}[ -]?\d{3}[ -]?\d{4}\b"
        r"|\b09\d{2}[ -]?\d{3}[ -]?\d{4}\b"
        r"|\b(?:\+?1[ -]?)?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}\b"
        r"|\+\d{1,3}[ -]?\(?\d{2,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}\b)"
    ),
    # Passport-like: 1-2 letters followed by 6-9 digits.
    "passport_like": re.compile(r"\b[A-Z]{1,2}\d{6,9}\b"),
    # International Bank Account Number (IBAN).
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[ -]?(?:[A-Z0-9]{4}[ -]?){2,7}[A-Z0-9]{1,4}\b"),
    # Common API keys / bearer secrets shown on developer screens.
    "secret_token": re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16})\b"
    ),
    # Philippine TIN (123-456-789 or 123-456-789-000) / SSS (12-3456789-0) when formatted distinctly.
    "national_id_number": re.compile(
        r"\b(?:\d{2}-\d{7}-\d|\d{3}-\d{3}-\d{3}-\d{3}|\d{4}-\d{4}-\d{4}-\d{4})\b"
    ),
    "date_of_birth": re.compile(
        r"\b(?:DOB|D\.O\.B\.|Date\s+of\s+Birth|Birth\s*Date)\s*[:\-]?\s*"
        r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|[A-Z][a-z]+\s+\d{1,2},?\s+\d{4})\b",
        re.IGNORECASE,
    ),
    "name": re.compile(
        r"\b(?:Full\s+Name|Name)\s*[:\-]\s*"
        r"[A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,3}\b",
        re.IGNORECASE,
    ),
    "address": re.compile(
        r"\b(?:(?:Home|Residential|Mailing)\s+)?Address\s*[:\-]\s*[^\r\n]{5,100}",
        re.IGNORECASE,
    ),
    "government_id": re.compile(
        r"\b(?:Government\s+ID|National\s+ID|PhilSys|PSN|TIN|SSS|UMID|Driver'?s?\s+License|ID\s+Number|Document\s+No\.?)\s*"
        r"[:\-]\s*[A-Z0-9][A-Z0-9 -]{4,24}\b",
        re.IGNORECASE,
    ),
    "account_number": re.compile(
        r"\b(?:Account\s+Number|Account\s+No\.?|Bank\s+Account)\s*"
        r"[:\-]\s*[0-9 -]{6,24}\b",
        re.IGNORECASE,
    ),
    "certificate_or_registration_number": re.compile(
        r"\b(?:Certificate|Registration)\s+(?:No\.?|Number)\s*"
        r"[:\-]\s*[A-Z0-9][A-Z0-9 -]{3,24}\b",
        re.IGNORECASE,
    ),
}


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _match_accepted(name: str, matched_text: str) -> bool:
    if name == "credit_card_number":
        digits = re.sub(r"[^0-9]", "", matched_text)
        if not (13 <= len(digits) <= 19):
            return False
        # Grouped card-like formats (e.g. "4111 1111 1111 1111") stay permissive for noisy OCR;
        # raw ungrouped digit runs require a valid Luhn checksum to avoid timestamp/barcode false positives.
        has_grouping = (" " in matched_text.strip()) or ("-" in matched_text.strip())
        return has_grouping or _luhn_valid(digits)
    return True


def find_sensitive_spans(text: str) -> List[dict]:
    """Return matching sensitive substrings and their character offsets."""
    if not text:
        return []

    spans = [
        {"pattern": name, "start": match.start(), "end": match.end(), "text": match.group()}
        for name, pattern in PII_PATTERNS.items()
        for match in pattern.finditer(text)
        if _match_accepted(name, match.group())
    ]
    return sorted(spans, key=lambda span: (span["start"], span["end"]))


def contains_pii(text: str) -> Tuple[bool, List[str]]:
    """Check OCR'd text against every PII pattern.

    Returns:
        (True/False whether ANY pattern matched, list of pattern names that matched).
    """
    if not text:
        return False, []

    matched = [
        name
        for name, pattern in PII_PATTERNS.items()
        if any(_match_accepted(name, m.group()) for m in pattern.finditer(text))
    ]
    return (len(matched) > 0), matched
