"""Timestamped evidence and serializable analyst assessments."""
from dataclasses import dataclass, asdict
from typing import Protocol
import math
import re
import pandas as pd


@dataclass(frozen=True)
class Evidence:
    pair: str
    as_of: pd.Timestamp
    source: str
    bars: pd.DataFrame

    def __post_init__(self):
        if not re.fullmatch(r"[A-Z]{6}", self.pair) or self.pair[:3] == self.pair[3:]:
            raise ValueError("Invalid FX pair")
        t = pd.Timestamp(self.as_of)
        idx = self.bars.index
        if pd.isna(t) or t.tzinfo is None or not self.source.strip():
            raise ValueError("Timezone-aware cutoff and source required")
        if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing:
            raise ValueError("Ordered unique timezone-aware availability times required")
        if (idx > t).any():
            raise ValueError("Future evidence")
        object.__setattr__(self, "as_of", t)
        object.__setattr__(self, "bars", self.bars.copy(deep=True))


@dataclass(frozen=True)
class Assessment:
    analyst: str
    pair: str
    as_of: str
    source: str
    status: str
    direction: str
    features: dict
    summary: str
    evidence_end: str | None = None

    def __post_init__(self):
        if self.status not in ("ok", "abstain") or self.direction not in ("bullish","bearish","neutral"):
            raise ValueError("Invalid assessment")
        if self.status == "abstain" and self.direction != "neutral":
            raise ValueError("Abstention cannot express direction")
        if any(not math.isfinite(v) for v in self.features.values()):
            raise ValueError("Nonfinite feature")

    def to_dict(self):
        return asdict(self)


class Analyst(Protocol):
    def assess(self, evidence: Evidence) -> Assessment: ...
