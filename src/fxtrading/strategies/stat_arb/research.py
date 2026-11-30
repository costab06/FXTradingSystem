"""Offline research pipeline. Prediction metrics are not trading returns."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .selection import rank_pairs
from .ml import datasets, tree_model, xy


def metrics(actual, predicted, current):
    actual, predicted, current = map(lambda v: np.asarray(v, dtype=float),
                                     (actual, predicted, current))
    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid predictions")
    return {"n": len(actual), "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
            "direction_accuracy": float(np.mean(np.sign(actual-current) ==
                                                 np.sign(predicted-current)))}


def research(prices, train_end, validation_end, output, model=None):
    if not isinstance(prices.index, pd.DatetimeIndex) or not prices.index.is_unique:
        raise ValueError("Unique datetime index required")
    if not prices.columns.is_unique or len(prices.columns) < 2:
        raise ValueError("At least two distinct instruments required")
    prices = prices.sort_index()
    train_end, validation_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    if not prices.index.min() < train_end < validation_end < prices.index.max():
        raise ValueError("Invalid chronological boundaries")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ranking = rank_pairs(prices, train_end)
    ranking.to_csv(output / "ranking.csv", index=False)
    eligible = ranking[ranking.eligible]
    if eligible.empty:
        raise ValueError("No eligible cointegrated candidates; see ranking.csv")
    selected = eligible.iloc[0]
    pairs = [selected.pair1, selected.pair2]
    hedge, train, val, test = datasets(prices[pairs], train_end, validation_end)
    model = tree_model() if model is None else model
    model.fit(*xy(train))
    report = {"pairs": pairs, "alpha": hedge.alpha, "beta": hedge.beta,
              "model": type(model).__name__, "train_end": str(train_end.date()),
              "validation_end": str(validation_end.date()), "training_rows": len(train),
              "price_start": str(prices.index.min().date()),
              "price_end": str(prices.index.max().date()),
              "universe": list(prices.columns), "candidate_count": len(ranking),
              "eligible_count": len(eligible)}
    for name, frame in (("validation", val), ("test", test)):
        x, y = xy(frame)
        pred = np.asarray(model.predict(x), dtype=float)
        current = x["lag_0"]
        report[name] = {"model": metrics(y, pred, current),
                        "persistence": metrics(y, current, current)}
        pd.DataFrame({"target_time": frame.target_time, "current_z": current,
                      "actual_z": y, "predicted_z": pred,
                      "persistence_z": current}, index=frame.index).to_csv(
                          output / f"{name}_predictions.csv", index_label="observation_time")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
