"""Offline research pipeline. Prediction metrics are not trading returns."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .selection import rank_pairs
from sklearn.linear_model import LinearRegression
from statsmodels.stats.multitest import multipletests
from .ml import datasets, tree_model, xy


def metrics(actual, predicted, current):
    actual, predicted, current = map(lambda v: np.asarray(v, dtype=float),
                                     (actual, predicted, current))
    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid predictions")
    active = predicted != current
    return {"n": len(actual), "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
            "direction_accuracy": float(np.mean(np.sign(actual-current)[active] ==
                                                 np.sign(predicted-current)[active])) if active.any() else None,
            "direction_coverage": float(active.mean())}


def research(prices, train_end, validation_end, output, model=None, target="level", correction="none", benchmarks=False, allow_no_validation=False):
    if not isinstance(prices.index, pd.DatetimeIndex) or not prices.index.is_unique:
        raise ValueError("Unique datetime index required")
    if not prices.columns.is_unique or len(prices.columns) < 2:
        raise ValueError("At least two distinct instruments required")
    prices = prices.sort_index()
    train_end, validation_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    if not prices.index.min() < train_end <= validation_end < prices.index.max() or (train_end == validation_end and not allow_no_validation):
        raise ValueError("Invalid chronological boundaries")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ranking = rank_pairs(prices, train_end)
    if target not in ("level", "change", "spread") or correction not in ("none", "fdr_bh", "fdr_by", "holm"):
        raise ValueError("Invalid research options")
    if correction != "none":
        p = ranking.coint_pvalue.fillna(1).clip(0, 1)
        ranking["adjusted_pvalue"] = multipletests(p, method=correction)[1]
        ranking["eligible"] = ranking.eligible & (ranking.adjusted_pvalue < .05)
    ranking.to_csv(output / "ranking.csv", index=False)
    eligible = ranking[ranking.eligible]
    if eligible.empty:
        raise ValueError("No eligible cointegrated candidates; see ranking.csv")
    selected = eligible.iloc[0]
    pairs = [selected.pair1, selected.pair2]
    hedge, train, val, test = datasets(prices[pairs], train_end, validation_end, target=target, allow_no_validation=allow_no_validation)
    if model is None:
        model = tree_model()
        if target == "spread":
            # Pruning must scale with the variance of the return target.
            model.set_params(ccp_alpha=0., min_samples_leaf=10)
    xtrain, ytrain = xy(train)
    model.fit(xtrain, ytrain - xtrain.lag_0 if target == "change" else ytrain)
    if benchmarks:
        ar = LinearRegression().fit(xtrain, ytrain)
        # Fit a zero-centered contraction to the training z-score.
        z = (xtrain.spread_deviation if target == "spread" else xtrain.lag_0).to_numpy()
        rho = float(np.clip(z @ ytrain.to_numpy() / (z @ z), -1, 0) if target == "spread" else np.clip(z @ ytrain.to_numpy() / (z @ z), 0, 1)) if z @ z else 0.

    report = {"pairs": pairs, "alpha": hedge.alpha, "beta": hedge.beta,
              "model": type(model).__name__, "target": target, "correction": correction, "train_end": str(train_end.date()),
              "validation_end": str(validation_end.date()), "training_rows": len(train),
              "price_start": str(prices.index.min().date()),
              "price_end": str(prices.index.max().date()),
              "universe": list(prices.columns), "candidate_count": len(ranking),
              "eligible_count": len(eligible)}
    for name, frame in (("validation", val), ("test", test)):
        if frame.empty:
            continue
        x, y = xy(frame)
        pred = np.asarray(model.predict(x), dtype=float)
        current = pd.Series(0., index=x.index) if target == "spread" else x["lag_0"]
        if target == "change":
            pred = pred + current.to_numpy()
        report[name] = {"model": metrics(y, pred, current),
                        "persistence": metrics(y, current, current)}
        predictions = {"target_time": frame.target_time, "current_z": current,
                      "actual_z": y, "predicted_z": pred,
                      "persistence_z": current}
        if target == "spread":
            predictions = {"target_time": frame.target_time, "current_delta": current,
                           "actual_delta": y, "predicted_delta": pred, "persistence_delta": current}
        if benchmarks:
            reversion = rho*x.spread_deviation if target == "spread" else rho*current
            for label, forecast in (("linear_ar", ar.predict(x)), ("mean_reversion", reversion)):
                report[name][label] = metrics(y, forecast, current)
                predictions[label+("_delta" if target == "spread" else "_z")] = forecast
        pd.DataFrame(predictions, index=frame.index).to_csv(
                          output / f"{name}_predictions.csv", index_label="observation_time")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
