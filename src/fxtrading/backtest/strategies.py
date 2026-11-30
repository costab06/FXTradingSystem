"""Causal daily strategies; targets expressed in base units."""
import numpy as np
import pandas as pd
from ..strategies.stat_arb.statistics import fit_hedge, rolling_z


class Momentum:
    def __init__(self, pairs, lookback=60, gross=.5, start=None):
        if lookback < 2 or not 0 < gross < 1 or not pairs or len(set(pairs)) != len(pairs):
            raise ValueError("Invalid momentum configuration")
        self.pairs, self.lookback, self.gross = pairs, lookback, gross
        self.start = pd.Timestamp(start) if start else None

    def __call__(self, ctx):
        h = ctx.history
        if len(h) <= self.lookback or (self.start is not None and h.index[-1] < self.start):
            return {}
        direction = np.sign(h[self.pairs].iloc[-1]/h[self.pairs].iloc[-1-self.lookback]-1)
        return {p: float(direction[p])*self.gross*ctx.equity/len(self.pairs)/ctx.rates[p[:3]]
                for p in self.pairs}


class ClassicalSpread:
    """Fixed training-only hedge; enter at extremes, exit at convergence."""
    def __init__(self, pairs, train_end, entry=2., exit=.5, window=20, gross=.5):
        if len(pairs)!=2 or len(set(pairs))!=2 or not 0 <= exit < entry or window<2 or not 0<gross<1:
            raise ValueError("Invalid spread configuration")
        self.pairs, self.train_end = list(pairs), pd.Timestamp(train_end)
        self.entry, self.exit, self.window, self.gross = entry, exit, window, gross
        self.hedge = None

    def __call__(self, ctx):
        h = ctx.history[self.pairs]
        if h.index[-1] < self.train_end:
            return {}
        if self.hedge is None:
            self.hedge = fit_hedge(h.loc[:self.train_end])
            if self.hedge.beta <= 0:
                raise ValueError("Positive hedge beta required")
        z = rolling_z(self.hedge.spread(h), self.window).iloc[-1]
        a,b = self.pairs
        pos = ctx.positions[a]
        if not np.isfinite(z):
            return {}
        if pos > 0:
            return {} if z >= -self.exit else {p:ctx.positions[p] for p in self.pairs}
        if pos < 0:
            return {} if z <= self.exit else {p:ctx.positions[p] for p in self.pairs}
        direction = 1 if z < -self.entry else -1 if z > self.entry else 0
        budget = self.gross*ctx.equity/(1+self.hedge.beta)
        return {a:direction*budget/ctx.rates[a[:3]],
                b:-direction*budget*self.hedge.beta/ctx.rates[b[:3]]}
