"""Shared UI rates and exact NTSC clocks; project/token times remain milliseconds."""
from __future__ import annotations

from fractions import Fraction
import math

FRAME_RATE_CHOICES = (120, 60, 59.94, 50, 30, 29.97, 25, 24, 23.976)
_NTSC_RATES = {23.976: Fraction(24000, 1001), 29.97: Fraction(30000, 1001), 59.94: Fraction(60000, 1001)}


def normalize_frame_rate(value, default=60):
    try:
        rate = float(Fraction(str(value)))
    except (ValueError, TypeError, ZeroDivisionError):
        return default
    if not math.isfinite(rate) or rate <= 0:
        return default
    for label, exact in _NTSC_RATES.items():
        if abs(rate - label) <= 0.0005 or abs(rate - float(exact)) <= 0.0005:
            return label
    return int(rate) if rate.is_integer() else rate


def format_frame_rate(value) -> str:
    return f"{normalize_frame_rate(value):g}"


def ffmpeg_frame_rate(value) -> str:
    rate = normalize_frame_rate(value)
    exact = _NTSC_RATES.get(rate)
    return str(exact) if exact is not None else format_frame_rate(rate)


def render_frame_rate(value) -> float:
    return float(Fraction(ffmpeg_frame_rate(value)))
