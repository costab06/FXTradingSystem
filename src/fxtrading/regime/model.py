"""Fixed-parameter financial HMM lifecycle with explicit training cutoff."""
from dataclasses import dataclass
import json
import numpy as np
import pandas as pd
from . import HMMParams, train, filter_states, forecast_states
from .features import validate_frame


def timestamp(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("Timezone-aware timestamp required")
    return t


@dataclass(frozen=True)
class FinancialRegimeModel:
    params: HMMParams
    columns: tuple
    center: tuple
    scale: tuple
    training_start: str
    training_end: str
    training_posterior: tuple

    def __post_init__(self):
        d = self.params.n_features
        if (len(self.columns) != d or len(set(self.columns)) != d
                or any(not isinstance(c, str) or not c for c in self.columns)
                or len(self.center) != d or len(self.scale) != d
                or not np.isfinite(self.center).all()
                or not np.isfinite(self.scale).all() or min(self.scale) <= 0
                or timestamp(self.training_start) > timestamp(self.training_end)):
            raise ValueError("Invalid model metadata")
        forecast_states(self.params, np.asarray(self.training_posterior, dtype=float), 0)

    @classmethod
    def fit(cls, features, cutoff, n_states=3, **controls):
        cutoff = timestamp(cutoff)
        validate_frame(features)
        sample = features.loc[features.index <= cutoff]
        x = validate_frame(sample)
        if len(x) < max(30, n_states * 10):
            raise ValueError("Insufficient training observations")
        center, scale = x.mean(axis=0), x.std(axis=0)
        if (scale <= 1e-12).any():
            raise ValueError("Constant training feature")
        z = (x-center)/scale
        result = train(z, n_states, **controls)
        p = result.params
        posterior = filter_states(p, z)[-1]
        return cls(p, tuple(sample.columns), tuple(center), tuple(scale),
                   sample.index[0].isoformat(), sample.index[-1].isoformat(),
                   tuple(posterior))

    def infer(self, features, as_of):
        """Filter a complete contiguous post-training sequence through as_of.

        Always starts from the saved training posterior. Supply all subsequent
        observation steps, not just the latest row. No calendar is inferred.
        """
        as_of = timestamp(as_of)
        x = validate_frame(features)
        if tuple(features.columns) != self.columns:
            raise ValueError("Feature schema mismatch")
        if features.index[0] <= timestamp(self.training_end) or features.index[-1] > as_of:
            raise ValueError("Inference must be strictly post-training and available")
        prior = forecast_states(self.params, np.asarray(self.training_posterior), 1)
        p = HMMParams(prior, self.params.transition, self.params.means, self.params.variances)
        probabilities = filter_states(p, (x-self.center)/self.scale)
        return pd.DataFrame(probabilities, index=features.index,
                            columns=[f"state_{i}" for i in range(p.n_states)])

    def characterize(self):
        """Emission means in original feature units; no imposed state labels."""
        return pd.DataFrame(self.params.means*np.asarray(self.scale)+self.center,
                            columns=self.columns)

    def forecast(self, posterior, horizon):
        return forecast_states(self.params, np.asarray(posterior, dtype=float), horizon)

    def dumps(self):
        return json.dumps(dict(version=1, native=self.params.dumps(), columns=self.columns,
                               center=self.center, scale=self.scale,
                               training_start=self.training_start, training_end=self.training_end,
                               training_posterior=self.training_posterior), allow_nan=False)

    @classmethod
    def loads(cls, payload):
        d = json.loads(payload)
        if d.pop("version") != 1:
            raise ValueError("Unsupported model version")
        d["params"] = HMMParams.loads(d.pop("native"))
        for key in ("columns", "center", "scale", "training_posterior"):
            d[key] = tuple(d[key])
        return cls(**d)
