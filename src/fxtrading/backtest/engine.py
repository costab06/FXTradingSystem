"""Daily bar replay: close decisions, next open fills, currency cash ledger."""
from dataclasses import dataclass
from collections import deque
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Context:
    history: pd.DataFrame
    positions: dict
    equity: float
    rates: dict


def conversion(prices, account):
    graph = {}
    for pair, price in sorted(prices.items()):
        a, b = pair[:3], pair[3:]
        graph.setdefault(a, {})[b] = price
        graph.setdefault(b, {})[a] = 1 / price
    rates = {account: 1.}
    queue = deque([account])
    while queue:
        b = queue.popleft()
        for a, inverse in sorted(graph.get(b, {}).items()):
            if a not in rates:
                rates[a] = rates[b] / inverse
                queue.append(a)
    return rates


def run_backtest(opens, closes, strategy, capital=100000., account="USD",
                 spread_bps=2., commission_bps=0., max_gross=1.,
                 annual_borrow_rate=0., liquidate=True, trading_start=None,
                 rebalance_every=1, min_trade=0., cash_rate=0.):
    """Targets are signed base units; omitted instruments target zero.

    Negative currency balances represent borrowing. Costs are assumptions,
    not broker quotes. Strategy receives only completed closes.
    """
    if not all(math.isfinite(v) for v in (capital, spread_bps, commission_bps,
                                         max_gross, annual_borrow_rate, min_trade, cash_rate)):
        raise ValueError("Nonfinite configuration")
    if capital <= 0 or max_gross <= 0 or not 0 <= spread_bps < 20000 or min(commission_bps, annual_borrow_rate) < 0:
        raise ValueError("Invalid configuration")
    if not isinstance(opens.index, pd.DatetimeIndex) or not opens.index.is_unique or not opens.index.is_monotonic_increasing:
        raise ValueError("Ordered unique dates required")
    if not opens.index.equals(closes.index) or not opens.columns.equals(closes.columns) or not opens.columns.is_unique or len(opens) < 2:
        raise ValueError("Aligned open and close matrices required")
    if any(len(p)!=6 or not p.isascii() or not p.isalpha() or p!=p.upper() or p[:3]==p[3:] for p in opens.columns):
        raise ValueError("Invalid instrument")
    for frame in (opens, closes):
        if not np.isfinite(frame.to_numpy()).all() or (frame <= 0).any().any():
            raise ValueError("Missing or invalid prices")
    if rebalance_every < 1 or min_trade < 0 or cash_rate < 0:
        raise ValueError("Invalid execution controls")
    cutoff = pd.Timestamp(trading_start) if trading_start is not None else opens.index[0]
    active = opens.index >= cutoff
    if active.sum() < 2:
        raise ValueError("Trading period requires two observations")
    first = int(np.flatnonzero(active)[0])
    max_conversion_error = 0.
    cash_benchmark = capital
    positions = dict.fromkeys(opens.columns, 0.)
    cash = {account: capital}
    trades, curve = [], []
    pending = None
    financing = 0.
    rejected = 0

    def equity(rates):
        return sum(q*rates[c] for c,q in cash.items())

    def execute(target, prices, rates, timestamp, forced=False):
        nonlocal rejected
        if set(target)-set(positions) or any(not math.isfinite(q) for q in target.values()):
            raise ValueError("Invalid target")
        target = {p: float(target.get(p, 0.)) for p in positions}
        # Suppress small resizing only; never suppress entry, exit or reversal.
        if not forced:
            for p,q in target.items():
                old = positions[p]
                if old*q > 0 and abs(q-old)*prices[p]*rates[p[3:]] < min_trade:
                    target[p] = old
        gross = sum(abs(q)*rates[p[:3]] for p,q in target.items())
        costs = sum(abs(target[p]-positions[p])*prices[p]*rates[p[3:]]*
                    (spread_bps/20000+commission_bps/10000) for p in positions)
        nav = equity(rates)
        if not forced and (nav-costs <= 0 or gross > max_gross*(nav-costs)):
            rejected += 1
            return
        for p,q in target.items():
            delta = q-positions[p]
            if not delta:
                continue
            a,b = p[:3],p[3:]
            fill = prices[p]*(1+math.copysign(spread_bps/20000,delta))
            fee = abs(delta)*prices[p]*rates[b]*commission_bps/10000
            cash[a] = cash.get(a,0.)+delta
            cash[b] = cash.get(b,0.)-delta*fill
            cash[account] -= fee
            positions[p] = q
            trades.append(dict(timestamp=timestamp, pair=p, units=delta, price=fill,
                               notional=abs(delta)*prices[p]*rates[b],
                               cost=abs(delta)*abs(fill-prices[p])*rates[b]+fee))

    for i,t in enumerate(opens.index):
        op, cl = opens.iloc[i].to_dict(), closes.iloc[i].to_dict()
        ro, rc = conversion(op,account), conversion(cl,account)
        currencies = {account} | {p[j:j+3] for p in positions for j in (0,3)}
        if not currencies <= ro.keys() or not currencies <= rc.keys():
            raise ValueError("Missing account currency conversion")
        max_conversion_error = max(max_conversion_error, *(
            abs(prices[p]*rates[p[3:]]/rates[p[:3]]-1)
            for prices,rates in ((op,ro),(cl,rc)) for p in prices))
        if i > first:
            days = (t-opens.index[i-1]).total_seconds()/86400
            charge = sum(-q*ro[c] for c,q in cash.items() if q<0)*annual_borrow_rate*days/365
            cash[account] -= charge
            financing += charge
            cash_benchmark *= (1+cash_rate)**(days/365)
        if pending is not None:
            execute(pending,op,ro,t)
        if i == len(opens)-1 and liquidate:
            execute({},cl,rc,t,forced=True)
            # Convert residual foreign cash at a synthetic conversion spread.
            for c,q in list(cash.items()):
                if c != account:
                    value = q*rc[c]
                    cost = abs(value)*(spread_bps/20000+commission_bps/10000)
                    cash[account] += value-cost
                    cash[c] = 0.
                    if q:
                        trades.append(dict(timestamp=t,pair=c+account,units=-q,
                            price=rc[c],notional=abs(value),cost=cost))
        nav = equity(rc)
        curve.append(dict(timestamp=t,equity=nav,
                          gross=sum(abs(q)*rc[p[:3]] for p,q in positions.items()),
                          balances=dict(cash), exposure={c:q*rc[c] for c,q in cash.items()},
                          cash_benchmark=cash_benchmark))
        if nav <= 0:
            raise RuntimeError("Portfolio insolvent")
        pending = None
        if first <= i < len(opens)-1 and (i-first)%rebalance_every == 0:
            pending = dict(strategy(Context(closes.iloc[:i+1].copy(),dict(positions),nav,dict(rc))))
    frame = pd.DataFrame(curve).set_index("timestamp")
    values = np.r_[capital,frame.equity.iloc[first:].to_numpy()]
    returns = values[1:]/values[:-1]-1
    sd = returns.std(ddof=1)
    active_frame = frame.iloc[first:]
    annual = {}
    prior = capital
    for year, group in active_frame.groupby(active_frame.index.year):
        final = float(group.equity.iloc[-1])
        annual[str(year)] = final/prior-1
        prior = final
    years = (active_frame.index[-1]-active_frame.index[0]).total_seconds()/86400/365.25
    return {"equity":frame,"trades":pd.DataFrame(trades),"balances":dict(cash),
            "positions":dict(positions),"metrics":{
                "initial_capital":capital,"trading_start":str(active_frame.index[0]),
                "trading_observations":len(active_frame), "annual_returns":annual,
                "annualized_return":float((values[-1]/capital)**(1/years)-1) if years>0 else None,
                "cash_benchmark_return":cash_benchmark/capital-1,
                "max_conversion_discrepancy_bps":max_conversion_error*10000,"final_equity":float(values[-1]),
                "return":float(values[-1]/capital-1),
                "max_drawdown":float((1-values/np.maximum.accumulate(values)).max()),
                "sharpe":float(returns.mean()/sd*np.sqrt(252)) if sd>0 else None,
                "turnover":sum(t["notional"] for t in trades)/capital,
                "transaction_cost":sum(t["cost"] for t in trades),
                "financing_cost":financing,"rejected_targets":rejected}}
