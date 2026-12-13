"""
dates.py — the single place where dates are parsed.

Every date in the pipeline goes through here and becomes a real
``datetime.date``. Raw strings are never compared, so "February 2026"
can no longer sort after "2026-03-01".
"""
import re
from datetime import date
from typing import Optional, Union

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_RE = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"

# A full date or a month + year. A bare year is never a date: "$2024 a month"
# or "in 2025" says too little to choose the rules that apply.
_PATTERNS = [
    # 2026-02-01, 2026-2-1, 2026/02/01
    (re.compile(r"(?<![\d$])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)"), ("y", "m", "d")),
    # 1 February 2026, 1st Feb 2026
    (re.compile(r"(?<![\d$])(\d{1,2})(?:st|nd|rd|th)?\s+" + _MONTH_RE + r",?\s+(\d{4})(?!\d)"), ("d", "M", "y")),
    # February 1, 2026
    (re.compile(_MONTH_RE + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})(?!\d)"), ("M", "d", "y")),
    # February 2026 (taken as the 1st of the month)
    (re.compile(r"\b" + _MONTH_RE + r",?\s+(\d{4})(?!\d)"), ("M", "y")),
]

DateLike = Union[str, date, None]


def _build(groups, order) -> Optional[date]:
    parts = dict(zip(order, groups))
    try:
        month = MONTHS[parts["M"]] if "M" in parts else int(parts["m"])
        return date(int(parts["y"]), month, int(parts.get("d", 1)))
    except (KeyError, ValueError):
        return None


def _search(text: str, whole: bool) -> Optional[date]:
    text = text.lower().strip()
    for pattern, order in _PATTERNS:
        match = pattern.fullmatch(text) if whole else pattern.search(text)
        if match:
            parsed = _build(match.groups(), order)
            if parsed:
                return parsed
    return None


def parse_user_date(value: str) -> date:
    """
    Parses a date typed by the user (--date flag or the interactive prompt).
    Accepts "2026-02-01", "1 February 2026", "February 1, 2026" and "Feb 2026".
    Raises ValueError when the text is not one of those, so the caller can
    ask again instead of guessing.
    """
    parsed = _search(value, whole=True)
    if parsed is None:
        raise ValueError(
            f"Could not read {value!r} as a date. "
            "Use YYYY-MM-DD, '1 March 2026' or 'March 2026'."
        )
    return parsed


def extract_date_from_query(query: str) -> Optional[date]:
    """Finds a full date or month + year inside a question; None if there is none."""
    return _search(query, whole=False)


def as_date(value: DateLike) -> Optional[date]:
    """Normalises an ISO string, a date, or None to a date (or None)."""
    if value is None or isinstance(value, date):
        return value
    return parse_user_date(value)


def to_iso(value: DateLike) -> Optional[str]:
    d = as_date(value)
    return d.isoformat() if d else None


def format_long(value: DateLike) -> str:
    """2026-03-01 -> '1 March 2026'."""
    d = as_date(value)
    return f"{d.day} {d.strftime('%B')} {d.year}" if d else ""
