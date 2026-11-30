"""Deterministic migration of FXAgents daily technical indicators."""
import numpy as np
import pandas as pd
from .base import Evidence, Assessment


class TechnicalAnalyst:
    def __init__(self, max_age_days=4):
        if not np.isfinite(max_age_days) or max_age_days <= 0:
            raise ValueError("Positive maximum evidence age required")
        self.max_age = pd.Timedelta(days=max_age_days)

    def assess(self, evidence: Evidence) -> Assessment:
        h = evidence.bars
        end = h.index[-1].isoformat() if len(h) else None
        def result(status, direction, features, summary):
            return Assessment("technical", evidence.pair, evidence.as_of.isoformat(),
                              evidence.source, status, direction, features, summary, end)
        if len(h) < 50:
            return result("abstain","neutral",{},"Insufficient completed bars (50 required)")
        if evidence.as_of-h.index[-1] > self.max_age:
            return result("abstain","neutral",{},"Stale market evidence")
        cols = ["high","low","close"]
        if not set(cols) <= set(h.columns) or not h.columns.is_unique:
            return result("abstain","neutral",{},"Missing or ambiguous price columns")
        try:
            high, low, close = h[cols].to_numpy(dtype=float).T
        except (TypeError, ValueError):
            return result("abstain","neutral",{},"Invalid numeric evidence")
        if not np.isfinite([high,low,close]).all() or min(high.min(),low.min(),close.min()) <= 0 or np.any(high<close) or np.any(low>close):
            return result("abstain","neutral",{},"Invalid OHLC evidence")
        sma20, sma50 = close[-20:].mean(), close[-50:].mean()
        delta = np.diff(close)[-14:]
        gain, loss = np.maximum(delta,0).mean(), np.maximum(-delta,0).mean()
        rsi = 50. if gain+loss == 0 else 100*gain/(gain+loss)
        tr = np.maximum.reduce([high[1:]-low[1:],abs(high[1:]-close[:-1]),abs(low[1:]-close[:-1])])
        atr = tr[-14:].mean()
        features = dict(close=float(close[-1]),sma20=float(sma20),sma50=float(sma50),
                        rsi14=float(rsi),atr14=float(atr),
                        atr_pips=float(atr/(.01 if evidence.pair.endswith("JPY") else .0001)),
                        high20=float(high[-20:].max()),low20=float(low[-20:].min()))
        direction = "bullish" if close[-1]>sma20>sma50 else "bearish" if close[-1]<sma20<sma50 else "neutral"
        return result("ok",direction,features,"Price and moving-average alignment; simple-window RSI and ATR")
