from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol


@dataclass
class AlignedToken:
    token_id: str
    text: str
    ruby: Optional[str]
    lang: str
    start_ms: int
    end_ms: int
    confidence: float
    status: str                     # verified | needs_review | low_confidence
    review_reason: Optional[str] = None
    sub_curves: List[dict] = field(default_factory=list)


@dataclass
class AlignedLine:
    line_id: str
    role: str                       # default | male | female | chorus
    start_ms: int
    end_ms: int
    countdown_dots: bool = True
    translation_text: Optional[str] = None
    tokens: List[AlignedToken] = field(default_factory=list)


@dataclass
class VocalSeparationResult:
    vocal_stem_path: str
    instrumental_stem_path: Optional[str]
    backend_used: str
    sample_rate: int
    duration_ms: int


class IAIEnginePlugin(Protocol):
    """Standard pluggable local AI engine contract."""

    def plugin_info(self) -> dict:
        ...

    def load_model(self, device: str, compute_type: str = "float16") -> None:
        ...
