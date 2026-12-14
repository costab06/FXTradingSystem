"""Economic regime transition report.

Python translation of C++ TransitionReport (src/output/TransitionReport.cpp)
with extensions for the Python HMM interface.

Key distinctions preserved from the original:
  - Estimated model transition matrix A (from Baum-Welch) is kept separate
    from the empirical transition matrix computed from Viterbi state counts.
  - Expected regime duration E[D_k] = 1 / (1 - A[k,k]) (geometric model) is
    distinguished from observed mean duration of historical episodes.
  - Retrospective (smoothed) state assignments are distinct from causal
    (filtered) state probabilities. This module operates on explicit state
    sequence inputs; callers must supply the appropriate sequence.
  - Economic state labels are derived from documented feature characteristics,
    not from arbitrary state numbering. Ambiguous regimes are marked UNLABELED.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RegimePeriod:
    """A contiguous run of the same regime state."""
    state:      int
    start_idx:  int
    end_idx:    int
    duration:   int           # number of weekly observations
    date_start: Optional[str] = None
    date_end:   Optional[str] = None


@dataclass
class TransitionEvent:
    """A single regime transition."""
    time_idx:   int
    from_state: int
    to_state:   int
    date:       Optional[str] = None


@dataclass
class DurationStats:
    """Observed duration statistics for one regime state."""
    state:        int
    n_episodes:   int
    pct_time:     float          # fraction of total observations
    mean_dur:     float          # observed mean duration (weeks)
    std_dur:      float
    min_dur:      int
    max_dur:      int


@dataclass
class RegimeCharacterization:
    """Feature means/stds in original (un-normalized) units for one state."""
    state:         int
    feature_means: pd.Series   # indexed by feature name
    feature_stds:  pd.Series
    suggested_label: str       # 'expansion', 'contraction', 'stress', or 'unlabeled'
    label_basis:     str       # narrative explaining the label assignment


@dataclass
class RegimeReport:
    """Complete regime transition report.

    Mirrors C++ TransitionReport plus the Python HMM parameters.
    """
    n_states:        int
    T:               int           # total number of weekly observations
    feature_names:   list[str]
    week_labels:     list[str]

    periods:         list[RegimePeriod]
    transitions:     list[TransitionEvent]
    duration_stats:  list[DurationStats]

    # Empirical: computed from Viterbi state-sequence counts
    empirical_A:     np.ndarray    # shape (n_states, n_states)
    # Estimated: Baum-Welch model A matrix
    model_A:         Optional[np.ndarray] = None   # shape (n_states, n_states)

    # Feature statistics in normalized observation space (matches C++)
    feature_mean_normed: list[np.ndarray] = field(default_factory=list)
    feature_std_normed:  list[np.ndarray] = field(default_factory=list)

    # Characterization in original units (populated by build_report when
    # normalization center/scale are provided)
    characterizations: list[RegimeCharacterization] = field(default_factory=list)

    # Convergence info
    converged:    Optional[bool]  = None
    n_iterations: Optional[int]   = None


# ---------------------------------------------------------------------------
# Report construction
# ---------------------------------------------------------------------------

def build_report(
    states:        Sequence[int],
    observations:  np.ndarray,
    feature_names: Sequence[str],
    week_labels:   Sequence[str] = (),
    model_A:       Optional[np.ndarray] = None,
    center:        Optional[np.ndarray] = None,
    scale:         Optional[np.ndarray] = None,
    converged:     Optional[bool]       = None,
    n_iterations:  Optional[int]        = None,
) -> RegimeReport:
    """Build a regime transition report from decoded state assignments.

    Parameters
    ----------
    states :       Integer state sequence (length T); Viterbi-decoded or
                   argmax-filtered. Must NOT be smoothed states if the report
                   is intended to represent historically available information.
    observations : (T, D) array of weekly feature observations. If normalized,
                   set center and scale to recover original units.
    feature_names: D-length sequence of feature names.
    week_labels  : Optional T-length sequence of ISO Monday date strings.
    model_A      : (N, N) estimated Baum-Welch transition matrix (optional).
    center, scale: Normalization parameters; if provided, characterizations are
                   computed in original feature units.
    converged, n_iterations: Training convergence metadata.

    Returns
    -------
    RegimeReport
    """
    states_arr = np.asarray(states, dtype=int)
    T = len(states_arr)
    D = observations.shape[1]
    n_states = int(states_arr.max()) + 1 if T > 0 else 0
    if model_A is not None:
        n_states = max(n_states, model_A.shape[0])
    feat_names = list(feature_names)
    wk_labels  = list(week_labels)

    # ---- 1. Regime periods and transitions --------------------------------
    periods: list[RegimePeriod] = []
    transitions: list[TransitionEvent] = []

    if T > 0:
        cur_start = 0
        cur_state = int(states_arr[0])
        for t in range(1, T):
            if states_arr[t] != cur_state:
                periods.append(RegimePeriod(
                    state=cur_state, start_idx=cur_start, end_idx=t - 1,
                    duration=t - cur_start,
                    date_start=wk_labels[cur_start] if wk_labels else None,
                    date_end=wk_labels[t - 1]        if wk_labels else None,
                ))
                transitions.append(TransitionEvent(
                    time_idx=t, from_state=cur_state, to_state=int(states_arr[t]),
                    date=wk_labels[t] if wk_labels else None,
                ))
                cur_start = t
                cur_state = int(states_arr[t])
        periods.append(RegimePeriod(
            state=cur_state, start_idx=cur_start, end_idx=T - 1,
            duration=T - cur_start,
            date_start=wk_labels[cur_start] if wk_labels else None,
            date_end=wk_labels[T - 1]        if wk_labels else None,
        ))

    # ---- 2. Duration statistics -------------------------------------------
    duration_stats: list[DurationStats] = []
    for k in range(n_states):
        durs = [p.duration for p in periods if p.state == k]
        n_ep = len(durs)
        if n_ep == 0:
            duration_stats.append(DurationStats(k, 0, 0.0, 0.0, 0.0, 0, 0))
            continue
        total  = sum(durs)
        pct    = total / T if T else 0.0
        m      = total / n_ep
        s      = float(np.std(durs, ddof=1)) if n_ep > 1 else 0.0
        duration_stats.append(DurationStats(
            state=k, n_episodes=n_ep, pct_time=pct,
            mean_dur=m, std_dur=s, min_dur=min(durs), max_dur=max(durs),
        ))

    # ---- 3. Empirical transition matrix (from Viterbi count transitions) ----
    counts = np.zeros((n_states, n_states))
    for ev in transitions:
        counts[ev.from_state, ev.to_state] += 1.0
    empirical_A = np.zeros((n_states, n_states))
    for i in range(n_states):
        row_sum = counts[i].sum()
        if row_sum > 0:
            empirical_A[i] = counts[i] / row_sum
        else:
            empirical_A[i] = 1.0 / n_states

    # ---- 4. Feature statistics per state (normalized space) ----------------
    obs = np.asarray(observations, dtype=float)
    feature_mean_normed = [np.zeros(D) for _ in range(n_states)]
    feature_std_normed  = [np.zeros(D) for _ in range(n_states)]
    state_count = np.bincount(states_arr, minlength=n_states)
    for k in range(n_states):
        mask = states_arr == k
        if mask.sum() > 0:
            feature_mean_normed[k] = obs[mask].mean(axis=0)
        if mask.sum() > 1:
            feature_std_normed[k] = obs[mask].std(axis=0, ddof=1)

    # ---- 5. Characterization in original units (if normalization given) ----
    characterizations: list[RegimeCharacterization] = []
    if center is not None and scale is not None:
        c = np.asarray(center, dtype=float)
        s = np.asarray(scale,  dtype=float)
        for k in range(n_states):
            orig_means = feature_mean_normed[k] * s + c
            orig_stds  = feature_std_normed[k]  * s
            means_s = pd.Series(orig_means, index=feat_names)
            stds_s  = pd.Series(orig_stds,  index=feat_names)
            lbl, basis = _suggest_label(means_s)
            characterizations.append(RegimeCharacterization(
                state=k, feature_means=means_s, feature_stds=stds_s,
                suggested_label=lbl, label_basis=basis,
            ))

    return RegimeReport(
        n_states=n_states, T=T, feature_names=feat_names,
        week_labels=wk_labels, periods=periods, transitions=transitions,
        duration_stats=duration_stats, empirical_A=empirical_A,
        model_A=model_A,
        feature_mean_normed=feature_mean_normed,
        feature_std_normed=feature_std_normed,
        characterizations=characterizations,
        converged=converged, n_iterations=n_iterations,
    )


# ---------------------------------------------------------------------------
# Expected duration from model parameters
# ---------------------------------------------------------------------------

def expected_durations(model_A: np.ndarray) -> list[Optional[float]]:
    """Expected regime durations from geometric HMM model.

    E[D_k] = 1 / (1 - A[k,k]) for A[k,k] < 1; None if A[k,k] >= 1.

    This is the MODEL-based expected duration, distinct from the EMPIRICAL
    mean duration observed in historical state assignments.
    """
    result = []
    for k in range(model_A.shape[0]):
        a_kk = float(model_A[k, k])
        result.append(1.0 / (1.0 - a_kk) if a_kk < 1.0 else None)
    return result


# ---------------------------------------------------------------------------
# Economic state label suggestion
# ---------------------------------------------------------------------------

def _suggest_label(means: pd.Series) -> tuple[str, str]:
    """Suggest an economic label from feature means in original units.

    Labels are based on documented feature characteristics, NOT on state
    numbers. Ambiguous or uncertain regimes are labeled 'unlabeled'.

    Rules (all thresholds are relative comparisons, not absolute cutoffs):
      Expansion : positive spx_return AND low spx_realvol AND low vix_avg
      Contraction: negative spx_return AND moderate spx_realvol
      Stress/Crisis: large negative spx_return OR very high spx_realvol OR
                      very high vix_avg
      Otherwise : unlabeled

    These are heuristic descriptions, not established business-cycle regimes.
    Economic investment value is not established by label assignment.
    """
    spx_ret = float(means.get("spx_return", float("nan")))
    realvol = float(means.get("spx_realvol", float("nan")))
    vix_avg = float(means.get("vix_avg", float("nan")))

    import math
    if any(math.isnan(v) for v in [spx_ret, realvol]):
        return "unlabeled", "Insufficient features for classification"

    # Stress/Crisis threshold: annualized vol above ~40% or very high VIX
    if realvol > 0.40 or (not math.isnan(vix_avg) and vix_avg > 35.0):
        basis = (f"high realized vol ({realvol:.3f} ann.) "
                 + (f"/ high VIX avg ({vix_avg:.1f})" if not math.isnan(vix_avg) else ""))
        return "stress", basis

    if spx_ret > 0.001 and realvol < 0.20:
        vix_note = ""
        if not math.isnan(vix_avg):
            if vix_avg > 25.0:
                return "unlabeled", "Positive return but elevated VIX"
            vix_note = f", low VIX avg ({vix_avg:.1f})"
        return "expansion", (f"positive spx_return ({spx_ret:.4f}), "
                             f"low realized vol ({realvol:.3f} ann.){vix_note}")

    if spx_ret < -0.001:
        return "contraction", (f"negative spx_return ({spx_ret:.4f}), "
                               f"realized vol {realvol:.3f} ann.")

    return "unlabeled", (f"spx_return {spx_ret:.4f} near zero; "
                         "insufficient separation for classification")


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def format_report(report: RegimeReport, model_A: Optional[np.ndarray] = None) -> str:
    """Format a human-readable regime transition summary.

    Mirrors C++ print_transition_summary() output structure.
    """
    A = report.model_A if model_A is None else model_A
    lines: list[str] = []
    n = report.n_states

    lines.append(f"\n{'='*60}")
    lines.append(f" Economic Regime Transition Report")
    lines.append(f"{'='*60}")
    lines.append(f"T={report.T} weekly obs  |  "
                 f"{len(report.periods)} regime periods  |  "
                 f"{len(report.transitions)} transitions\n")

    # Per-state duration table
    lines.append(f"{'State':<7}{'Episodes':>10}{'%Time':>8}{'MeanDur':>10}"
                 f"{'StdDur':>9}{'Min':>6}{'Max':>6}")
    lines.append("-" * 56)
    for ds in report.duration_stats:
        lines.append(f"{ds.state:<7}{ds.n_episodes:>10}{100*ds.pct_time:>7.1f}%"
                     f"{ds.mean_dur:>10.1f}{ds.std_dur:>9.1f}"
                     f"{ds.min_dur:>6}{ds.max_dur:>6}")

    # Empirical transition matrix
    lines.append(f"\nEmpirical Transition Matrix (from Viterbi state counts):")
    for i in range(n):
        row_str = "  ".join(f"{report.empirical_A[i, j]:7.3f}" for j in range(n))
        lines.append(f"  State {i} →  {row_str}")

    # Model Baum-Welch transition matrix
    if A is not None:
        lines.append(f"\nBaum-Welch Transition Matrix A (estimated):")
        for i in range(n):
            row_str = "  ".join(f"{A[i, j]:7.3f}" for j in range(n))
            lines.append(f"  State {i} →  {row_str}")

        # Expected durations from model
        lines.append(f"\nExpected duration 1/(1-A[i,i]) (geometric model):")
        for i, ed in enumerate(expected_durations(A)):
            ed_str = f"{ed:.1f} weeks" if ed is not None else "infinite"
            lines.append(f"  State {i}: {ed_str}")

    # Characterizations
    if report.characterizations:
        lines.append(f"\nRegime Characterization (original feature units):")
        for c in report.characterizations:
            lines.append(f"  State {c.state}: {c.suggested_label.upper()}")
            lines.append(f"    Basis: {c.label_basis}")
            for fn in report.feature_names:
                if fn in c.feature_means.index:
                    lines.append(f"    {fn:20s} mean={c.feature_means[fn]:+.4f}  "
                                 f"std={c.feature_stds[fn]:.4f}")
    elif report.feature_mean_normed:
        lines.append(f"\nFeature Means per State (normalized):")
        header = f"{'Feature':>14}" + "".join(f"{'State '+str(k):>10}" for k in range(n))
        lines.append(header)
        lines.append("-" * (14 + 10 * n))
        for d, fn in enumerate(report.feature_names):
            row_str = "".join(f"{report.feature_mean_normed[k][d]:>10.3f}"
                              for k in range(n))
            lines.append(f"{fn:>14}{row_str}")

    # Top-5 longest periods
    sorted_periods = sorted(report.periods, key=lambda p: p.duration, reverse=True)
    lines.append(f"\nTop-5 Longest Regime Periods:")
    for p in sorted_periods[:5]:
        date_str = ""
        if p.date_start and p.date_end:
            date_str = f"  [{p.date_start}..{p.date_end}]"
        lines.append(f"  State {p.state}  "
                     f"t=[{p.start_idx}..{p.end_idx}]  "
                     f"duration={p.duration}{date_str}")

    return "\n".join(lines)
