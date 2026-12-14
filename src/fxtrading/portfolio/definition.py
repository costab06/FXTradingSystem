"""Portfolio specification: symbols, weights, and construction helpers."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PortfolioSpec:
    """Immutable portfolio definition: a named set of symbols with weights.

    Weights must be non-negative and sum to 1.  Cash is represented as an
    explicit entry (e.g. symbol="CASH" or "$CASH").
    """

    name: str
    symbols: tuple[str, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.symbols) != len(self.weights):
            raise ValueError("symbols and weights must have equal length")
        if not self.symbols:
            raise ValueError("portfolio must contain at least one symbol")
        total = sum(self.weights)
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"weights must sum to 1.0, got {total:.12f}")
        if any(w < 0 for w in self.weights):
            raise ValueError("all weights must be non-negative")

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, name: str, holdings: dict[str, float]) -> "PortfolioSpec":
        """Create from a {symbol: weight} dict.

        Weights are auto-normalised so they need not sum to 1.
        """
        if not holdings:
            raise ValueError("holdings must not be empty")
        total = sum(holdings.values())
        if total <= 0:
            raise ValueError("sum of holdings weights must be positive")
        symbols = tuple(holdings.keys())
        weights = tuple(w / total for w in holdings.values())
        return cls(name=name, symbols=symbols, weights=weights)

    @classmethod
    def equal_weight(cls, name: str, symbols: list[str]) -> "PortfolioSpec":
        """Equal-weight allocation across all symbols."""
        n = len(symbols)
        if n == 0:
            raise ValueError("symbols must not be empty")
        w = 1.0 / n
        return cls(name=name, symbols=tuple(symbols), weights=tuple(w for _ in symbols))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def weight_dict(self) -> dict[str, float]:
        return dict(zip(self.symbols, self.weights))

    def with_weights(self, weights: tuple[float, ...]) -> "PortfolioSpec":
        """Return a copy with new weights (must still sum to 1)."""
        return PortfolioSpec(name=self.name, symbols=self.symbols, weights=weights)

    def __repr__(self) -> str:
        pairs = "  ".join(
            f"{s}={w*100:.1f}%" for s, w in zip(self.symbols, self.weights)
        )
        return f"PortfolioSpec({self.name!r}  {pairs})"
