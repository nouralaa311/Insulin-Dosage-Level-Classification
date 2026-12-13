"""Small presentation and I/O helpers shared across the UI."""

from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from utils.config import HERO_IMAGE_RENDER, HERO_IMAGE_SOURCE


@lru_cache(maxsize=8)
def file_as_base64(path: str) -> str:
    data = Path(path).read_bytes()
    return base64.b64encode(data).decode("ascii")


def hero_background() -> str:
    """Return a CSS-safe base64 data URI for the existing hero artwork."""
    path = HERO_IMAGE_RENDER if HERO_IMAGE_RENDER.exists() else HERO_IMAGE_SOURCE
    if not path.exists():
        return ""
    mime = "image/webp" if path.suffix.lower() == ".webp" else "image/png"
    return f"data:{mime};base64,{file_as_base64(str(path))}"


def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "–"
    return f"{float(value) * 100:.{digits}f}%"


def metric(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "–"
    return f"{float(value):.{digits}f}"


def compact_int(value: int | float | None) -> str:
    if value is None:
        return "–"
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}k"
    return f"{int(value):,}"


def esc(value: Any) -> str:
    return html.escape(str(value))


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def metric_tone(value: float) -> str:
    if value >= 0.75:
        return "good"
    if value >= 0.45:
        return "warn"
    return "bad"


def join_names(names: Iterable[str], limit: int = 3) -> str:
    names = list(names)
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f" +{len(names) - limit} more"


def risk_tone(probability: float | None) -> str:
    if probability is None:
        return "neutral"
    if probability >= 0.5:
        return "positive"
    if probability >= 0.25:
        return "watch"
    return "negative"


def truncate(text: str, length: int = 120) -> str:
    text = str(text)
    return text if len(text) <= length else text[: length - 1].rstrip() + "…"
