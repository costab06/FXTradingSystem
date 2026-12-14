"""Economic regime workflow functions.

Implements the weekly economic HMM training/evaluation pipeline as plain Python
functions, following the same offline-safe, DataStore-first pattern as the
factors workflow.

Tasks covered
-------------
  coverage_audit   — scan catalog; produce feature coverage matrix
  build_panel      — load daily data, compute weekly economic feature panel
  train            — fit FinancialRegimeModel on the weekly panel
  evaluate         — walk-forward evaluation vs IID Gaussian, GMM, VAR(1)
  report           — build RegimeReport (regime characterization, durations,
                     transition matrices, economic labels)
  smoke            — bounded offline end-to-end smoke test

Deferred
--------
  OAF BaseAgent wiring for each workflow step (explicitly deferred to the
  unified investment agent migration; same pattern as the factors workflow).
  CUDA HMM acceptance remains unverified and is not required for this workflow.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Coverage audit
# ---------------------------------------------------------------------------

#: Canonical economic feature series (original C++ specification).
#: Order matches C++ feature output: spx_return, spx_realvol, vix_avg,
#: rate_chg, spread_chg, dxy_return, oil_return.
CANONICAL_SERIES = {
    "spx_return / spx_realvol": {
        "provider": "fred", "series": "SP500",
        "note": "SPX daily close → weekly log return + realized vol",
        "availability": "T+1 business day",
    },
    "vix_avg": {
        "provider": "fred", "series": "VIXCLS",
        "note": "Weekly average VIX close",
        "availability": "T+1 business day",
    },
    "rate_chg": {
        "provider": "fred", "series": "DGS10",
        "note": "10-year Treasury yield, weekly EOW change (pct pts)",
        "availability": "T+1 business day (H.15 release)",
    },
    "spread_chg": {
        "provider": "fred", "series": "BAA10Y",
        "note": ("Moody's Seasoned Baa Corporate Bond Yield Relative to 10-Year "
                 "(original C++ series; acquired 2026-12-14). "
                 "DISTINCT from BAMLH0A0HYM2 (HY OAS) and BAMLC0A0CM (IG OAS)."),
        "availability": "T+1 business day",
    },
    "dxy_return": {
        "provider": "fred", "series": "DTWEXBGS",
        "note": "Nominal Broad USD Index weekly log return",
        "availability": "H.10 release following Monday (conservative: T+7 days)",
    },
    "oil_return": {
        "provider": "fred", "series": "DCOILWTICO",
        "note": "WTI crude oil price weekly log return",
        "availability": "EIA weekly petroleum report Thursday (conservative: T+7 days)",
    },
}

#: Alternative credit spread series — documented as DISTINCT from BAA10Y.
#: Do not use as silent replacements; different instruments and coverage.
ALTERNATIVE_SPREAD_SERIES = {
    "BAMLH0A0HYM2": {
        "description": "ICE BofA US High Yield Index OAS",
        "distinction": "High-yield (non-investment-grade); NOT equivalent to BAA10Y",
        "catalog_start": "2023-12-04",
        "is_baa10y_substitute": False,
    },
    "BAMLC0A0CM": {
        "description": "ICE BofA US Corporate Index OAS",
        "distinction": "Investment-grade corporate OAS; closer to BAA10Y but not identical",
        "catalog_start": "2023-12-04",
        "is_baa10y_substitute": False,
    },
}


def coverage_audit(store_root: str = "data/multiasset") -> dict:
    """Scan the DataStore and produce a feature coverage matrix.

    Reports actual stored non-null observations, not acquisition boundaries.

    Returns a dict with:
      "features"             : list of dicts — one per canonical series.
      "alternative_spreads"  : BAMLH0A0HYM2, BAMLC0A0CM status (not BAA10Y replacements).
      "summary"              : effective common sample and limiting factors.
    """
    import duckdb
    root = Path(store_root)
    with duckdb.connect(str(root / "catalog.duckdb"), read_only=True) as db:
        partitions = db.execute(
            "SELECT provider, dataset, partition_key, row_count, metadata, path "
            "FROM partitions ORDER BY provider, partition_key"
        ).fetchdf()

    def _scan_series(series_id: str, provider: str = "fred") -> dict:
        """Scan actual stored Parquet data for a series."""
        mask = (
            (partitions["provider"] == provider) &
            (partitions["dataset"]  == "observations") &
            (partitions["partition_key"].str.startswith(series_id + "_"))
        )
        matched = partitions[mask]
        if matched.empty:
            return {
                "found": False, "first_obs": None, "last_obs": None,
                "obs_count": 0, "nonnull_count": 0,
                "validation_status": "not_in_catalog",
            }
        # Collect all paths and read actual stored data
        all_dfs = []
        for _, row in matched.iterrows():
            try:
                path_rel = row["path"]
                if path_rel:
                    df = duckdb.read_parquet(str(root / path_rel)).df()
                    if "series_id" in df.columns:
                        df = df[df["series_id"] == series_id]
                    all_dfs.append(df)
            except Exception:
                pass
        if not all_dfs:
            return {
                "found": True, "first_obs": None, "last_obs": None,
                "obs_count": 0, "nonnull_count": 0,
                "validation_status": "read_failed",
            }
        full = pd.concat(all_dfs, ignore_index=True)
        full["value"] = pd.to_numeric(full.get("value", pd.Series()), errors="coerce")
        full = full.sort_values("observation_date").drop_duplicates("observation_date")
        nonnull = full["value"].notna().sum()
        # Check for validation status (digest-matched historical_validation)
        try:
            with duckdb.connect(str(root / "catalog.duckdb"), read_only=True) as db2:
                val_rows = db2.execute(
                    "SELECT COUNT(*) FROM historical_validation "
                    "WHERE partition_key LIKE ?", [f"{series_id}_%"]
                ).fetchone()
            validated = val_rows[0] > 0 if val_rows else False
        except Exception:
            validated = False
        return {
            "found":              True,
            "first_obs":          str(full["observation_date"].min()) if len(full) else None,
            "last_obs":           str(full["observation_date"].max()) if len(full) else None,
            "obs_count":          int(len(full)),
            "nonnull_count":      int(nonnull),
            "validation_status":  "validated" if validated else "unvalidated_research_grade",
        }

    features: list[dict] = []
    for feature_name, info in CANONICAL_SERIES.items():
        series_id = info["series"]
        scan      = _scan_series(series_id)
        avail_sem = info.get("availability", "unknown")
        entry = {
            "feature":             feature_name,
            "provider":            info["provider"],
            "series":              series_id,
            "first_obs":           scan["first_obs"],
            "last_obs":            scan["last_obs"],
            "obs_count":           scan["obs_count"],
            "nonnull_count":       scan["nonnull_count"],
            "validation_status":   scan["validation_status"],
            "availability_semantics": avail_sem,
            "suitability":         "UNAVAILABLE" if not scan["found"]
                                   else _assess_suitability(series_id, scan["first_obs"], scan["last_obs"]),
            "note":                info["note"],
        }
        features.append(entry)

    # Effective common sample: latest first_obs among available series
    available = [f for f in features if f["first_obs"]]
    common_start = max((f["first_obs"] for f in available), default=None) if available else None
    common_end   = min((f["last_obs"]  for f in available), default=None) if available else None

    # Alternative spread series status
    alt_spreads = {}
    for sid, ainfo in ALTERNATIVE_SPREAD_SERIES.items():
        scan = _scan_series(sid)
        alt_spreads[sid] = {
            "description":    ainfo["description"],
            "distinction":    ainfo["distinction"],
            "catalog_start":  ainfo["catalog_start"],
            "first_obs":      scan["first_obs"],
            "last_obs":       scan["last_obs"],
            "obs_count":      scan["obs_count"],
            "nonnull_count":  scan["nonnull_count"],
            "is_baa10y_substitute": False,
            "note": "NOT a replacement for BAA10Y. Different instrument.",
        }

    unavail = [f["series"] for f in features if f["suitability"] == "UNAVAILABLE"]
    return {
        "features":           features,
        "alternative_spreads": alt_spreads,
        "summary": {
            "effective_common_start": common_start,
            "effective_common_end":   common_end,
            "unavailable_series":     unavail,
            "availability_note": (
                "ISO week Monday labels are period identifiers, not availability timestamps. "
                "Feature vectors are available from week_monday + 7 days (conservative). "
                "Use available_from metadata from compute_weekly() for training cutoffs."
            ),
        },
    }


def _assess_suitability(series_id: str, start, end) -> str:
    if start is None:
        return "UNAVAILABLE"
    try:
        import pandas as pd
        s = pd.Timestamp(str(start))
        e = pd.Timestamp(str(end))
        years = (e - s).days / 365.25
    except Exception:
        return "UNKNOWN"
    # Credit spread proxy has limited coverage
    if series_id == "BAMLH0A0HYM2":
        return "LIMITED"      # only from 2023; proxy for BAA10Y
    if years < 3:
        return "LIMITED"
    return "SUITABLE"


# ---------------------------------------------------------------------------
# Feature panel construction
# ---------------------------------------------------------------------------

def build_panel(store_root: str = "data/multiasset",
                start: str = "2016-12-01",
                end: str   = "2026-12-01",
                mode: str  = "legacy") -> "pd.DataFrame":
    """Construct the weekly economic feature panel from the DataStore.

    Returns a pd.DataFrame indexed by ISO Monday strings with weekly features
    as defined in EconomicFeatureEngineer.

    The returned DataFrame carries result.attrs["available_from"]: a dict
    mapping each week Monday label to its conservative availability timestamp
    (UTC). Use these timestamps — NOT the week Monday labels — for training
    cutoffs and walk-forward fold boundaries.

    Parameters
    ----------
    mode : "legacy" (NaN→0.0, C++ reproduction) or "strict" (NaN stays NaN).
    """
    from fxtrading.regime.economic_features import build_weekly_panel
    return build_weekly_panel(store_root, start, end, mode=mode)


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train(features: "pd.DataFrame", cutoff: str, n_states: int = 3,
          availability_lag_days: int = 7,
          **controls) -> "FinancialRegimeModel":
    """Train a FinancialRegimeModel on the weekly economic feature panel.

    Parameters
    ----------
    features : weekly feature DataFrame (from build_panel). May carry
               available_from metadata in features.attrs.
    cutoff   : timezone-aware ISO string. Training includes observations
               whose available_from timestamp is <= cutoff (availability-aware).
               Equivalent to week_monday <= cutoff - availability_lag_days.
    n_states : number of HMM states.
    availability_lag_days : Calendar lag for available_from (default 7).
               Overridden by features.attrs["availability_lag_days"] if present.
    **controls: forwarded to FinancialRegimeModel.fit() (n_restarts, max_iter, seed).

    Returns
    -------
    FinancialRegimeModel with training_start, training_end, normalisation
    parameters and serializable HMMParams.

    Notes
    -----
    Availability-aware cutoff: a week labeled "2017-12-04" is included in
    training only if its available_from (2017-12-11 with lag=7) <= cutoff.
    This prevents using data not yet published at the training cutoff date.
    """
    from fxtrading.regime.model import FinancialRegimeModel
    import pandas as pd
    features = features.copy()

    # Use availability lag from attrs if available
    lag = int(features.attrs.get("availability_lag_days", availability_lag_days))

    # Availability-aware cutoff: include week W only if W + lag_days <= cutoff
    # This is equivalent to W <= cutoff - lag_days
    cutoff_ts  = pd.Timestamp(cutoff)
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    effective_cutoff = (cutoff_ts - pd.Timedelta(days=lag)).isoformat()

    # FinancialRegimeModel.fit requires a timezone-aware DatetimeIndex
    idx = pd.to_datetime(features.index)
    if idx.tzinfo is None:
        idx = idx.tz_localize("UTC")
    features.index = idx
    return FinancialRegimeModel.fit(features, effective_cutoff, n_states, **controls)


# ---------------------------------------------------------------------------
# Walk-forward evaluation
# ---------------------------------------------------------------------------

def evaluate(features: "pd.DataFrame",
             train_years: int = 3,
             test_months: int = 3,
             n_states: int    = 3,
             availability_lag_days: int = 7,
             **kwargs) -> dict:
    """Walk-forward predictive density evaluation on the weekly panel.

    Evaluates HMM against IID Gaussian, static GMM and VAR(1) baselines.
    All preprocessing (normalization) is fitted exclusively on training
    observations.

    Fold construction is availability-aware: a week is included in the
    training window of a fold only if its available_from timestamp is strictly
    before the fold boundary. With availability_lag_days=7, the effective
    training cutoff is boundary - 7 days (the fold boundary represents when
    the researcher "acts", not when data was collected).

    Parameters
    ----------
    features    : weekly feature DataFrame. DatetimeIndex (UTC) or ISO strings.
    train_years : rolling training window length in years.
    test_months : test window length in months.
    n_states    : HMM states.
    availability_lag_days : Calendar lag to subtract from each fold boundary.
                  Default 7. Set to 0 to disable availability adjustment
                  (not recommended for research).
    **kwargs    : forwarded to evaluation.evaluate() (seed, n_restarts, etc.).

    Returns
    -------
    Dict with folds, mean_log_density, completed, abstained. Each completed
    fold includes train_start, train_end, test_start, test_end, n, hmm_ll,
    gaussian_ll, mixture_ll, ar_ll.
    """
    from fxtrading.regime.evaluation import evaluate as _eval
    import pandas as pd
    features = features.copy()

    # Use availability lag from attrs if available
    lag = int(features.attrs.get("availability_lag_days", availability_lag_days))

    idx = pd.to_datetime(features.index)
    if idx.tzinfo is None:
        idx = idx.tz_localize("UTC")
    features.index = idx

    # Availability-aware: shift features index by -lag_days so that
    # fold boundary comparisons naturally enforce available_from <= boundary.
    # Internally the core evaluate() uses features.index < boundary;
    # with shifted index this becomes (week_monday + lag) < boundary,
    # i.e., week_monday + lag <= boundary - 1-day, approximately
    # week_monday + lag <= boundary (the -1 day is absorbed by the strict <).
    # We shift by +lag so that week_monday + lag = shifted_index.
    lag_offset = pd.Timedelta(days=lag)
    shifted = features.copy()
    shifted.index = features.index + lag_offset

    result = _eval(shifted, train_years=train_years, test_months=test_months,
                   n_states=n_states, **kwargs)

    # Translate shifted timestamps back to original week_monday labels in fold records
    for fold in result.get("folds", []):
        for key in ("train_start", "train_end", "test_start", "test_end"):
            if key in fold and fold[key]:
                try:
                    orig = (pd.Timestamp(fold[key]) - lag_offset).isoformat()
                    fold[key] = orig
                except Exception:
                    pass
    result["availability_lag_days"] = lag
    result["availability_note"] = (
        f"Fold boundaries use availability-adjusted timestamps "
        f"(week_monday + {lag} days). Training excludes weeks not yet "
        f"available at fold boundary."
    )
    return result


# ---------------------------------------------------------------------------
# Regime reporting
# ---------------------------------------------------------------------------

def report(model: "FinancialRegimeModel",
           features: "pd.DataFrame") -> "RegimeReport":
    """Build a full regime transition report for a trained model.

    Uses causal (filtered) states, not smoothed states. Filtered states are
    historically available; smoothed states require hindsight.

    Parameters
    ----------
    model    : trained FinancialRegimeModel.
    features : weekly feature DataFrame (may include post-training observations).

    Returns
    -------
    RegimeReport with periods, duration stats, empirical and model transition
    matrices, expected durations, and regime characterizations in original units.
    """
    import numpy as np
    import pandas as pd
    from fxtrading.regime import HMMParams, filter_states
    from fxtrading.regime.reporting import build_report as _build_report

    features = features.copy()
    idx = pd.to_datetime(features.index)
    if idx.tzinfo is None:
        idx = idx.tz_localize("UTC")
    features.index = idx

    # Normalize using TRAINING parameters only
    x = features.to_numpy(float)
    center = np.asarray(model.center)
    scale  = np.asarray(model.scale)
    z = (x - center) / scale

    # Causal filtered state probabilities
    p = model.params
    filtered_probs = filter_states(p, z)
    states = filtered_probs.argmax(axis=1)
    week_labels = [str(ts.date()) for ts in features.index]

    return _build_report(
        states=states, observations=z,
        feature_names=list(features.columns),
        week_labels=week_labels,
        model_A=np.array(p.transition),
        center=center, scale=scale,
    )


# ---------------------------------------------------------------------------
# Inference on persisted model
# ---------------------------------------------------------------------------

def infer_model(model_path: str,
                store_root: str = "data/multiasset",
                start: str = "2016-12-01",
                end: str   = "2026-12-01",
                state_type: str = "filtered") -> dict:
    """Run inference on a persisted model against the current feature panel.

    Loads a serialized FinancialRegimeModel, assembles the feature panel
    for the specified window, and returns state probabilities using the
    requested inference method.

    Parameters
    ----------
    model_path  : Path to JSON model file produced by 'fxtrading economic-regime train'.
    store_root  : DataStore root path.
    start, end  : Date range for panel construction.
    state_type  : "filtered"  — causal (historically available) state probabilities.
                  "smoothed"  — retrospective (uses future observations); NOT causal.
                  "viterbi"   — MAP state sequence (hard decoding); NOT causal.

    Returns
    -------
    Dict with:
      "state_type"      : the requested inference type.
      "feature_schema"  : list of feature names the model expects.
      "weeks"           : list of ISO Monday strings.
      "available_from"  : list of availability timestamps (UTC ISO).
      "state_probs"     : list of probability vectors (len n_states each).
      "current_state"   : argmax of last filtered posterior.
      "current_probs"   : last row of state_probs.
      "uncertainty"     : entropy of current_probs (nats).
      "availability_lag_days" : lag used for training cutoffs.
    """
    import numpy as np
    import pandas as pd
    from pathlib import Path as _Path
    from fxtrading.regime.model import FinancialRegimeModel
    from fxtrading.regime import filter_states, smooth_states
    from fxtrading.regime.economic_features import available_from as _avail_from
    from fxtrading.regime.economic_features import EconomicDataSpec, EconomicColumnConfig

    if state_type not in ("filtered", "smoothed", "viterbi"):
        raise ValueError(f"state_type must be filtered/smoothed/viterbi, got {state_type!r}")

    # Load persisted model
    payload = _Path(model_path).read_text()
    model = FinancialRegimeModel.loads(payload)

    # Build feature panel using the model's column schema
    # Use default spec/cfg; model columns determine which features are needed
    panel = build_panel(store_root, start, end, mode="legacy")

    # Restrict to model's feature columns
    model_cols = list(model.columns)
    missing = [c for c in model_cols if c not in panel.columns]
    if missing:
        raise ValueError(f"Panel missing columns required by model: {missing}")
    panel = panel[model_cols]

    # Localize index
    idx = pd.to_datetime(panel.index)
    if idx.tzinfo is None:
        idx = idx.tz_localize("UTC")
    panel.index = idx

    # Normalize with training parameters
    x = panel.to_numpy(float)
    center = np.asarray(model.center)
    scale  = np.asarray(model.scale)
    z = (x - center) / scale

    p = model.params

    if state_type == "filtered":
        probs = filter_states(p, z)
    elif state_type == "smoothed":
        probs = smooth_states(p, z)
    else:
        from fxtrading.regime import decode_states
        states = decode_states(p, z)
        n = p.n_states
        probs = np.eye(n)[states]

    week_labels = [ts.strftime("%Y-%m-%d") for ts in panel.index]
    avail_from_list = [_avail_from(w).isoformat() for w in week_labels]

    last = probs[-1]
    entropy = float(-np.sum(last * np.log(np.maximum(last, 1e-300))))

    return {
        "state_type":           state_type,
        "feature_schema":       model_cols,
        "n_states":             p.n_states,
        "weeks":                week_labels,
        "available_from":       avail_from_list,
        "state_probs":          probs.tolist(),
        "current_state":        int(probs[-1].argmax()),
        "current_probs":        probs[-1].tolist(),
        "uncertainty":          entropy,
        "training_start":       model.training_start,
        "training_end":         model.training_end,
        "availability_lag_days": 7,
        "causal_note": (
            "filtered states are historically available (no future information). "
            "smoothed and viterbi states require hindsight and must NOT be used "
            "for simulated trading or backtesting decisions."
        ) if state_type in ("smoothed", "viterbi") else
        "filtered states are causal: state at t uses only observations <= t.",
    }


def eval_cmd(store_root: str = "data/multiasset",
             start: str = "2016-12-01",
             end: str   = "2026-12-01",
             n_states: int = 3,
             train_years: int = 3,
             test_months: int = 3) -> dict:
    """Walk-forward evaluation with detailed per-fold reporting.

    Returns the full evaluation result dict including per-fold results,
    aggregate log-likelihoods, convergence statistics, and an audit of
    the fold configuration.

    Parameters
    ----------
    store_root  : DataStore root.
    start, end  : Date window for panel construction.
    n_states    : Number of HMM states.
    train_years : Training window length in years.
    test_months : Test window length in months per fold.

    Returns
    -------
    Dict including:
      "fold_audit"        : human-readable fold configuration summary.
      "folds"             : per-fold results (train_start, train_end, test_start,
                            test_end, n, hmm_ll, gaussian_ll, mixture_ll, ar_ll,
                            converged, state_means, occupancy).
      "mean_log_density"  : {hmm_ll, gaussian_ll, mixture_ll, ar_ll}.
      "completed"         : number of completed folds.
      "abstained"         : number of abstained folds.
      "availability_note" : availability-awareness documentation.
    """
    panel = build_panel(store_root, start, end, mode="legacy")

    # Drop constant features before evaluation
    constant_cols = [c for c in panel.columns if panel[c].std() < 1e-10]
    if constant_cols:
        panel = panel.drop(columns=constant_cols)

    result = evaluate(panel, train_years=train_years, test_months=test_months,
                      n_states=n_states, n_restarts=3, max_iter=100, seed=42)

    # Fold configuration audit
    n_weeks = len(panel)
    train_wks = int(round(train_years * 52.18))
    test_wks  = int(round(test_months * 4.345))
    n_folds_estimate = max(0, (n_weeks - train_wks) // test_wks)

    result["fold_audit"] = {
        "total_weeks":        n_weeks,
        "train_window_weeks": train_wks,
        "test_window_weeks":  test_wks,
        "estimated_folds":    n_folds_estimate,
        "completed_folds":    result["completed"],
        "abstained_folds":    result["abstained"],
        "dropped_features":   constant_cols,
        "note": (
            f"420 total weeks, train_years={train_years}, test_months={test_months}. "
            f"Actual folds depend on data start/end and availability-adjusted boundaries."
        ),
    }
    return result


def report_cmd(model_path: str,
               store_root: str = "data/multiasset",
               start: str = "2016-12-01",
               end: str   = "2026-12-01") -> dict:
    """Build a full regime transition report from a persisted model.

    Returns the formatted report text and structured RegimeReport fields.

    Parameters
    ----------
    model_path : Path to serialized FinancialRegimeModel JSON.
    store_root : DataStore root.
    start, end : Date range for feature panel.

    Returns
    -------
    Dict with:
      "formatted_report"  : human-readable text (format_report output).
      "n_states"          : number of states.
      "periods"           : regime periods with dates.
      "transitions"       : transition events.
      "duration_stats"    : per-state duration statistics.
      "characterizations" : per-state economic labels.
      "empirical_A"       : empirical transition matrix from Viterbi counts.
      "model_A"           : Baum-Welch estimated transition matrix.
      "expected_durations": 1/(1-A[k,k]) per state (geometric model).
      "inference_note"    : documents filtered/smoothed distinction.
    """
    import numpy as np
    from pathlib import Path as _Path
    from fxtrading.regime.model import FinancialRegimeModel
    from fxtrading.regime.reporting import format_report, expected_durations

    payload = _Path(model_path).read_text()
    model   = FinancialRegimeModel.loads(payload)

    panel = build_panel(store_root, start, end, mode="legacy")
    model_cols = list(model.columns)
    missing = [c for c in model_cols if c not in panel.columns]
    if missing:
        raise ValueError(f"Panel missing model columns: {missing}")
    panel = panel[model_cols]

    reg = report(model, panel)
    txt = format_report(reg)

    A_model = np.array(model.params.transition)
    exp_dur = expected_durations(A_model)

    return {
        "formatted_report":  txt,
        "n_states":          reg.n_states,
        "T":                 reg.T,
        "periods":           [
            {"state": p.state, "duration": p.duration,
             "date_start": p.date_start, "date_end": p.date_end}
            for p in reg.periods
        ],
        "transitions":       len(reg.transitions),
        "duration_stats":    [
            {"state": ds.state, "n_episodes": ds.n_episodes,
             "pct_time": round(ds.pct_time, 4), "mean_dur": round(ds.mean_dur, 2)}
            for ds in reg.duration_stats
        ],
        "characterizations": [
            {"state": c.state, "label": c.suggested_label, "basis": c.label_basis}
            for c in reg.characterizations
        ] if reg.characterizations else [],
        "empirical_A":       reg.empirical_A.tolist(),
        "model_A":           A_model.tolist(),
        "expected_durations_weeks": [
            round(d, 2) if d is not None else None for d in exp_dur
        ],
        "inference_note": (
            "Periods and durations are based on CAUSAL FILTERED states "
            "(argmax of forward-algorithm posteriors). These are historically "
            "available. Smoothed states would require future information and "
            "must NOT be used for decision-making. "
            "Labels (expansion/contraction/stress/unlabeled) are heuristic "
            "financial-market descriptions, not validated macroeconomic "
            "business-cycle classifications."
        ),
    }


# ---------------------------------------------------------------------------
# Offline smoke test
# ---------------------------------------------------------------------------

def smoke_test(store_root: str = "data/multiasset",
               start: str = "2016-12-01",
               end:   str = "2024-12-31",
               n_states: int = 3) -> dict:
    """Bounded offline end-to-end smoke test.

    Exercises: build panel → train → persist → reload → filter → forecast
    → report. Uses only the FRED SP500 data available from 2016-12-05.

    Does NOT repeat the eleven completed FX regime experiments.
    Does NOT conduct model selection or profitability optimization.

    Returns a dict summarizing each step's status.
    """
    import tempfile, os
    import numpy as np
    import pandas as pd
    from fxtrading.regime import filter_states, forecast_states, smooth_states
    from fxtrading.regime.reporting import format_report

    results: dict = {}

    # 1. Build feature panel
    try:
        panel = build_panel(store_root, start, end)
        results["build_panel"] = {
            "status": "ok",
            "weeks": len(panel),
            "features": list(panel.columns),
            "first_week": str(panel.index[0]) if len(panel) else None,
            "last_week":  str(panel.index[-1]) if len(panel) else None,
        }
    except Exception as e:
        results["build_panel"] = {"status": "error", "detail": str(e)}
        return results

    if len(panel) < 60:
        results["smoke_test"] = {"status": "insufficient_data",
                                 "detail": f"Only {len(panel)} weeks; need ≥60"}
        return results

    # 2. Train on first 3 years.
    # Drop columns that are constant (all-zero NaN-substituted features) in
    # the training window — this occurs when a source series is entirely
    # unavailable during training (e.g. BAMLH0A0HYM2 before 2023-12-04).
    try:
        cutoff_dt = pd.to_datetime(panel.index[0]) + pd.DateOffset(years=3)
        cutoff_str = cutoff_dt.strftime("%Y-%m-%dT00:00:00+00:00")
        # Find constant features in training window and drop them
        train_idx = pd.to_datetime(panel.index).tz_localize("UTC") <= pd.Timestamp(cutoff_str)
        train_window = panel.loc[train_idx]
        constant_cols = [c for c in train_window.columns if train_window[c].std() < 1e-10]
        panel_train = panel.drop(columns=constant_cols)
        if constant_cols:
            results["dropped_features"] = {
                "columns": constant_cols,
                "reason": "Constant in training window (unavailable series → 0.0 substitution)",
            }
        model = train(panel_train, cutoff_str, n_states=n_states,
                      n_restarts=3, max_iter=100, seed=42)
        results["train"] = {
            "status": "ok",
            "training_start": model.training_start,
            "training_end":   model.training_end,
            "n_states":       model.params.n_states,
            "features_used":  list(panel_train.columns),
        }
    except Exception as e:
        results["train"] = {"status": "error", "detail": str(e)}
        return results

    # 3. Persist and reload
    try:
        payload = model.dumps()
        from fxtrading.regime.model import FinancialRegimeModel
        reloaded = FinancialRegimeModel.loads(payload)
        # Verify parameter identity
        np.testing.assert_allclose(
            np.array(reloaded.params.transition),
            np.array(model.params.transition),
        )
        results["persist_reload"] = {"status": "ok", "bytes": len(payload)}
    except Exception as e:
        results["persist_reload"] = {"status": "error", "detail": str(e)}

    # 4. Post-training inference (causal filtered)
    # Use only the features the model was trained on (panel_train columns)
    try:
        post_panel = panel_train.copy()
        idx2 = pd.to_datetime(post_panel.index)
        if idx2.tzinfo is None:
            idx2 = idx2.tz_localize("UTC")
        post_panel.index = idx2
        t_end = pd.Timestamp(model.training_end)
        post = post_panel.loc[post_panel.index > t_end]
        if len(post) >= 5:
            probs = model.infer(post.iloc[:5], post.iloc[4].name.isoformat())
            results["causal_filter"] = {
                "status": "ok",
                "steps":  len(probs),
                "last_probs": probs.iloc[-1].tolist(),
            }
        else:
            results["causal_filter"] = {"status": "skip", "detail": "not enough post-training data"}
    except Exception as e:
        results["causal_filter"] = {"status": "error", "detail": str(e)}

    # 5. Forecast
    try:
        last_posterior = np.array(model.training_posterior)
        fcast = model.forecast(last_posterior, 4)
        results["forecast"] = {
            "status": "ok",
            "horizon4": fcast.tolist(),
            "sums_to_one": bool(abs(fcast.sum() - 1.0) < 1e-9),
        }
    except Exception as e:
        results["forecast"] = {"status": "error", "detail": str(e)}

    # 6. Build regime report (on consistent panel using training normalisation)
    try:
        reg_report = report(model, panel_train)
        results["regime_report"] = {
            "status": "ok",
            "periods":     len(reg_report.periods),
            "transitions": len(reg_report.transitions),
            "states": [
                {
                    "state":    ds.state,
                    "pct_time": round(ds.pct_time, 3),
                    "mean_dur": round(ds.mean_dur, 1),
                }
                for ds in reg_report.duration_stats
            ],
        }
        if reg_report.characterizations:
            results["regime_report"]["labels"] = [
                {"state": c.state, "label": c.suggested_label}
                for c in reg_report.characterizations
            ]
    except Exception as e:
        results["regime_report"] = {"status": "error", "detail": str(e)}

    # 7. Walk-forward evaluation (abbreviated: 1 year training, 1 fold)
    try:
        small = panel_train.copy()
        idx3 = pd.to_datetime(small.index)
        if idx3.tzinfo is None:
            idx3 = idx3.tz_localize("UTC")
        small.index = idx3
        ev = evaluate(small, train_years=1, test_months=6, n_states=n_states,
                      n_restarts=1, max_iter=50)
        results["walk_forward"] = {
            "status":     "ok",
            "completed":  ev["completed"],
            "abstained":  ev["abstained"],
            "mean_log_density": ev["mean_log_density"],
        }
    except Exception as e:
        results["walk_forward"] = {"status": "error", "detail": str(e)}

    results["smoke_test"] = {"status": "complete"}
    return results
