"""Formatting, timestamp, and display helpers."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional


_ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})")
_EPOCH_RE = re.compile(r"^\d{10,13}$")


def normalize_timestamp(raw: object) -> Optional[str]:
    """Return an ISO-8601 string or None from a wide variety of input formats."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        try:
            ts = float(raw)
            if ts > 1e10:
                ts /= 1000
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OSError, OverflowError, ValueError):
            return None
    s = str(raw).strip()
    if not s:
        return None
    if _EPOCH_RE.match(s):
        try:
            ts = float(s)
            if len(s) == 13:
                ts /= 1000
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OSError, OverflowError, ValueError):
            return None
    m = _ISO_RE.search(s)
    if m:
        return f"{m.group(1)}T{m.group(2)}Z"
    return None


def format_timestamp(ts: Optional[str], fmt: str = "%Y-%m-%d %H:%M") -> str:
    if not ts:
        return "—"
    m = _ISO_RE.search(ts)
    if m:
        try:
            dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S")
            return dt.strftime(fmt)
        except ValueError:
            pass
    return ts[:16] if len(ts) >= 16 else ts


def format_number(n: int) -> str:
    """Human-readable large numbers: 1_234_567 → '1.2M'."""
    if n < 1_000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1_000:.1f}K"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f}M"
    return f"{n / 1_000_000_000:.1f}B"


def format_tokens(n: int) -> str:
    return format_number(n)


def format_duration(seconds: Optional[int]) -> str:
    """Format seconds into human-readable duration."""
    if seconds is None or seconds < 0:
        return "—"
    if seconds < 60:
        return f"{seconds}s"
    elif seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{m}m {s}s"
    else:
        h, rem = divmod(seconds, 3600)
        m = rem // 60
        return f"{h}h {m}m"


def word_count(text: str) -> int:
    """Count words in text."""
    if not text:
        return 0
    return len(text.split())


def truncate(text: str, max_len: int = 200) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len].rstrip() + "…"


def safe_ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0:
        return default
    return numerator / denominator


def timestamp_to_date(ts: Optional[str]) -> Optional[str]:
    """Extract YYYY-MM-DD from a timestamp string."""
    if not ts:
        return None
    m = re.search(r"\d{4}-\d{2}-\d{2}", ts)
    return m.group(0) if m else None


def timestamp_to_weekday(ts: Optional[str]) -> Optional[str]:
    """Extract weekday name from a timestamp string."""
    if not ts:
        return None
    m = _ISO_RE.search(ts)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1), "%Y-%m-%d")
        return dt.strftime("%A")
    except ValueError:
        return None


def timestamp_to_hour(ts: Optional[str]) -> Optional[int]:
    """Extract hour (0-23) from a timestamp string."""
    if not ts:
        return None
    m = _ISO_RE.search(ts)
    if not m:
        return None
    try:
        return int(m.group(2).split(":")[0])
    except (ValueError, IndexError):
        return None
