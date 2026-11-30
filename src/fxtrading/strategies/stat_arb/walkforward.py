"""Rolling research; each fold selects and fits using past data only."""
import json
from pathlib import Path
import pandas as pd
from .research import research


def walkforward(prices, first_train_end, output, train_months=24, step_months=3,
                target="change", correction="fdr_bh", model_factory=None):
    if train_months < 3 or step_months < 1:
        raise ValueError("Invalid window lengths")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cutoff = pd.Timestamp(first_train_end)
    last = prices.index.max()
    folds = []
    # Each fold has a one-step validation interval followed by a one-step test.
    # Advance by two steps so test and validation intervals never overlap.
    while cutoff + pd.DateOffset(months=step_months) < last:
        validation_end = cutoff + pd.DateOffset(months=step_months)
        end = min(validation_end + pd.DateOffset(months=step_months), last)
        start = cutoff - pd.DateOffset(months=train_months)
        subset = prices.sort_index().loc[start:end]
        if start < prices.index.min():
            raise ValueError("Insufficient initial training history")
        folder = output / f"fold_{len(folds):03d}"
        row = {"train_start": str(start.date()), "train_end": str(cutoff.date()),
               "validation_end": str(validation_end.date()), "test_end": str(end.date())}
        try:
            report = research(subset, cutoff, validation_end, folder,
                              model=None if model_factory is None else model_factory(),
                              target=target, correction=correction, benchmarks=True)
            row.update(status="completed", report=report)
        except ValueError as exc:
            if not str(exc).startswith("No eligible cointegrated candidates"):
                raise
            row.update(status="abstained", reason=str(exc))
        folds.append(row)
        cutoff = end
    if not folds:
        raise ValueError("No walk-forward folds")
    result = {"folds": folds, "completed": sum(f["status"] == "completed" for f in folds),
              "abstained": sum(f["status"] == "abstained" for f in folds),
              "target": target, "correction": correction}
    (output / "walkforward.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
