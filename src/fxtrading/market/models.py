"""Data models for the FX market data aggregator and smart order router."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

UTC = timezone.utc


class FeedStatus(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"


@dataclass
class Quote:
    """A two-sided price from a single liquidity provider."""

    provider: str
    pair: str                    # normalised "EURUSD" (no underscore)
    bid: float
    ask: float
    bid_size: float = 1_000_000.0    # notional in base currency
    ask_size: float = 1_000_000.0
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def spread_pips(self) -> float:
        divisor = 0.01 if self.pair.endswith("JPY") else 0.0001
        return round((self.ask - self.bid) / divisor, 1)

    def age_seconds(self) -> float:
        return (datetime.now(UTC) - self.timestamp).total_seconds()


@dataclass
class AggregatedQuote:
    """Best bid and ask assembled across all connected providers."""

    pair: str
    best_bid: float
    best_bid_provider: str
    best_ask: float
    best_ask_provider: str
    best_bid_size: float
    best_ask_size: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    contributing_providers: list[str] = field(default_factory=list)

    @property
    def mid(self) -> float:
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread_pips(self) -> float:
        divisor = 0.01 if self.pair.endswith("JPY") else 0.0001
        return round((self.best_ask - self.best_bid) / divisor, 1)

