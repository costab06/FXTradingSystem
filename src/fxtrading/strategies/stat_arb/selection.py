"""Training-only candidate ranking, adapted from EvaluateCurrencies.R."""
from dataclasses import asdict
from itertools import combinations
import math
import pandas as pd
from .statistics import Metrics, evaluate

UNIVERSE = tuple("""EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD
EURGBP EURJPY EURCHF EURCAD EURAUD EURNZD GBPJPY GBPCHF GBPCAD GBPAUD GBPNZD
CHFJPY CADJPY AUDJPY NZDJPY AUDCHF AUDCAD AUDNZD NZDCAD NZDCHF CADCHF""".split())


def score(m: Metrics) -> float:
    a = max(0., min(1., 1 - m.coint_pvalue / .05))
    h = math.exp(-(math.log(m.half_life / 10)**2) / (2 * math.log(3)**2)) if 3 <= m.half_life <= 60 else 0.
    u = max(0., min(1., (0.5 - m.hurst) / .5)) if math.isfinite(m.hurst) else 0.
    c = abs(m.raw_cor) if math.isfinite(m.raw_cor) else 0.
    r = math.exp(-((m.pred_r2 - .35)**2) / (2 * .20**2)) if math.isfinite(m.pred_r2) else 0.
    return .35*a + .20*h + .15*u + .05*c + .25*r


def rank_pairs(prices: pd.DataFrame, train_end) -> pd.DataFrame:
    """Rank using only rows at or before train_end; report invalid candidates."""
    train = prices.sort_index().loc[:train_end]
    rows = []
    for a, b in combinations(train.columns, 2):
        row = {"pair1": a, "pair2": b}
        try:
            m = evaluate(train[[a, b]])
            row.update(asdict(m), score=score(m), eligible=m.beta > 0 and m.coint_pvalue < .05, error=None)
        except (ValueError, ArithmeticError, __import__("numpy").linalg.LinAlgError) as exc:
            row.update(score=0., eligible=False, error=str(exc))
        rows.append(row)
    return pd.DataFrame(rows, columns=["pair1","pair2","score","eligible","error"] + list(Metrics.__dataclass_fields__)).sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
