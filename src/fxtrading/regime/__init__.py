"""Asset-independent native HMM interface (optional compiled extension)."""
from ._hmm import (
    HMMParams, TrainingResult, train, filter_states, forecast_states,
    smooth_states, log_likelihood, decode,
)

__all__ = ["HMMParams", "TrainingResult", "train", "filter_states",
           "forecast_states", "smooth_states", "log_likelihood", "decode"]
