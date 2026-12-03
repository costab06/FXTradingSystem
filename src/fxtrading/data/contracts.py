"""Deterministic provider interfaces; orchestration belongs to OAF."""
from dataclasses import dataclass
from datetime import date
import hashlib
import json
from typing import Protocol, Iterable
import pandas as pd


@dataclass(frozen=True)
class HistoricalRequest:
    provider: str
    dataset: str
    symbols: tuple[str, ...]
    start: str
    end: str
    parameters: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if not self.provider or not self.dataset or not self.symbols:
            raise ValueError("Missing provider, dataset or symbols")
        if any(not s for s in self.symbols):
            raise ValueError("Empty symbol")
        if not date.fromisoformat(self.start) <= date.fromisoformat(self.end) < date.today():
            raise ValueError("Invalid historical interval")
        if len(dict(self.parameters)) != len(self.parameters):
            raise ValueError("Duplicate parameter")
        object.__setattr__(self, "symbols", tuple(sorted(set(self.symbols))))
        object.__setattr__(self, "parameters", tuple(sorted(self.parameters)))

    @property
    def key(self):
        # Preserve the existing options batch identity.
        fields = [list(self.symbols), self.start, self.end]
        if (self.provider, self.dataset, self.parameters) != ("alpaca", "option_bulk_1Day", ()):
            fields = [self.provider, self.dataset, *fields, self.parameters]
        return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class HistoricalResult:
    request: HistoricalRequest
    frame: pd.DataFrame
    metadata: dict


class HistoricalAdapter(Protocol):
    def plan(self, store, **parameters) -> Iterable[HistoricalRequest]: ...
    def retrieve(self, request: HistoricalRequest) -> HistoricalResult: ...
    def validate(self, result: HistoricalResult) -> dict: ...
