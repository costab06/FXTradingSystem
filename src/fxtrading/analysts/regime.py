"""Daily close regime features; descriptive, not calibrated trading signals."""
import numpy as np
import pandas as pd
from .base import Assessment, Evidence
from ..hff.ewma import ewma
from ..hff.dc import dc_events
from ..afml.entropy import shannon_entropy, plug_in_entropy


class RegimeAnalyst:
    def __init__(self, max_age_days=4, dc_threshold=.01):
        if not np.isfinite(max_age_days) or max_age_days <= 0 or not 0 < dc_threshold < 1:
            raise ValueError("Invalid regime configuration")
        self.max_age = pd.Timedelta(days=max_age_days)
        self.dc_threshold = dc_threshold

    def assess(self, evidence: Evidence) -> Assessment:
        h = evidence.bars
        end = h.index[-1].isoformat() if len(h) else None

        def result(status, features, summary):
            return Assessment("regime", evidence.pair, evidence.as_of.isoformat(),
                              evidence.source, status, "neutral", features, summary, end)

        if len(h) < 121:
            return result("abstain", {}, "At least 121 completed daily closes required")
        if evidence.as_of-h.index[-1] > self.max_age:
            return result("abstain", {}, "Stale market evidence")
        if "close" not in h or not h.columns.is_unique:
            return result("abstain", {}, "Missing or ambiguous close column")
        try:
            p = h.close.iloc[-121:].to_numpy(dtype=float)
        except (ValueError, TypeError):
            return result("abstain", {}, "Invalid numeric evidence")
        if not np.isfinite(p).all() or (p <= 0).any():
            return result("abstain", {}, "Invalid close prices")
        r = np.diff(np.log(p))
        recent, reference = r[-20:], r[:-20]
        sigma = reference.std(ddof=1)
        rms = np.sqrt(np.mean(reference**2))
        if rms < 1e-12 or sigma < 1e-12:
            return result("abstain", {}, "Degenerate reference return distribution")
        vol = np.sqrt(np.mean(recent**2)*252)
        baseline_vol = rms*np.sqrt(252)
        ratio = vol/baseline_vol
        # Reference-normalized cumulative mean shift, not a formal break test.
        shift = np.cumsum(recent-reference.mean())/sigma/np.sqrt(len(recent))
        x,y = r[-60:-1],r[-59:]
        path = np.abs(r[-60:]).sum()
        symbols = "".join("u" if v>1e-12 else "d" if v< -1e-12 else "z" for v in r[-60:])
        features = {
            "realized_vol20":vol, "reference_vol100":baseline_vol,
            "ewma_vol":np.sqrt(252*ewma(r**2,.06)[-1]),
            "vol_ratio":ratio,
            "mean_shift_cusum":shift[-1],
            "mean_shift_cusum_max_abs":np.max(np.abs(shift)),
            "trend_efficiency60":abs(r[-60:].sum())/path if path else 0.,
            "dc_count60":len(dc_events(p[-61:],self.dc_threshold)),
            "dc_threshold":self.dc_threshold,
            "sign_entropy60":shannon_entropy(symbols),
            "sign_bigram_entropy60":plug_in_entropy(symbols,word_length=2),
        }
        if min(x.std(),y.std()) > 1e-12:
            features["return_autocorrelation60"] = np.corrcoef(x,y)[0,1]
        features = {k:float(v) for k,v in features.items()}
        if not all(np.isfinite(v) for v in features.values()):
            return result("abstain", {}, "Nonfinite regime features")
        label = "high" if ratio>1.5 else "low" if ratio<.67 else "normal"
        return result("ok", features, f"{label} relative volatility (heuristic); descriptive regime features, no directional forecast")
