"""Integration tests for the portfolio CLI.

Covers:
- cmd_demo: runs offline without arguments
- cmd_evaluate: synthetic prices via --data-dir omitted
- cmd_optimize: synthetic prices, deterministic
- _parse_portfolio: symbols/weights parsing
- _parse_dates: start/end date parsing
- _make_demo_prices: shape and determinism
- Fail clearly when data-dir missing or symbols absent

All tests are offline (no data, no network).
"""
import argparse
import json
import sys
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from fxtrading.portfolio.cli import (
    _make_demo_prices,
    _parse_portfolio,
    _parse_dates,
    _build_utility,
    cmd_demo,
    cmd_evaluate,
    cmd_optimize,
)
from fxtrading.portfolio.definition import PortfolioSpec


# ─── _make_demo_prices ────────────────────────────────────────────────────────


class TestMakeDemoPrices:

    def test_shape(self):
        df = _make_demo_prices(["SPY", "QQQ"], n_days=200, seed=42)
        assert df.shape == (200, 2)
        assert list(df.columns) == ["SPY", "QQQ"]

    def test_positive_prices(self):
        df = _make_demo_prices(["A", "B", "C"], n_days=100, seed=0)
        assert (df > 0).all().all()

    def test_deterministic(self):
        df1 = _make_demo_prices(["SPY"], n_days=100, seed=7)
        df2 = _make_demo_prices(["SPY"], n_days=100, seed=7)
        np.testing.assert_array_equal(df1.values, df2.values)

    def test_different_seeds_differ(self):
        df1 = _make_demo_prices(["SPY"], n_days=100, seed=1)
        df2 = _make_demo_prices(["SPY"], n_days=100, seed=2)
        assert not np.allclose(df1.values, df2.values)

    def test_index_is_business_days(self):
        df = _make_demo_prices(["A"], n_days=10, seed=0)
        # DatetimeIndex created with freq="B"
        assert isinstance(df.index, pd.DatetimeIndex)


# ─── _parse_portfolio ─────────────────────────────────────────────────────────


class TestParsePortfolio:

    def _args(self, symbols: str, weights: str, name: str = "Test") -> argparse.Namespace:
        ns = argparse.Namespace()
        ns.symbols = symbols
        ns.weights = weights
        ns.name = name
        return ns

    def test_basic_parse(self):
        p = _parse_portfolio(self._args("SPY,QQQ", "0.6,0.4"))
        assert list(p.symbols) == ["SPY", "QQQ"]
        assert abs(sum(p.weights) - 1.0) < 1e-10

    def test_weights_normalised(self):
        p = _parse_portfolio(self._args("A,B,C", "1,1,1"))
        assert abs(sum(p.weights) - 1.0) < 1e-10
        for w in p.weights:
            assert abs(w - 1 / 3) < 1e-10

    def test_mismatched_symbols_weights_raises(self):
        with pytest.raises(ValueError):
            _parse_portfolio(self._args("A,B", "0.5,0.3,0.2"))

    def test_whitespace_stripped(self):
        p = _parse_portfolio(self._args(" SPY , QQQ ", " 0.6 , 0.4 "))
        assert list(p.symbols) == ["SPY", "QQQ"]

    def test_name_preserved(self):
        p = _parse_portfolio(self._args("A,B", "0.5,0.5", name="MyPort"))
        assert p.name == "MyPort"


# ─── _parse_dates ─────────────────────────────────────────────────────────────


class TestParseDates:

    def _args(self, start=None, end=None) -> argparse.Namespace:
        ns = argparse.Namespace()
        ns.start_date = start
        ns.end_date = end
        return ns

    def test_explicit_dates(self):
        start, end = _parse_dates(self._args("2020-01-01", "2023-01-01"))
        assert start == pd.Timestamp("2020-01-01")
        assert end == pd.Timestamp("2023-01-01")

    def test_no_start_defaults_to_5_years_before_end(self):
        start, end = _parse_dates(self._args(end="2025-01-01"))
        expected_start = pd.Timestamp("2025-01-01") - pd.DateOffset(years=5)
        assert start == expected_start

    def test_no_end_defaults_to_today(self):
        _, end = _parse_dates(self._args())
        assert end <= pd.Timestamp.now().normalize() + pd.Timedelta(days=1)

    def test_start_before_end(self):
        start, end = _parse_dates(self._args("2020-01-01", "2023-01-01"))
        assert start < end


# ─── _build_utility ───────────────────────────────────────────────────────────


class TestBuildUtility:

    def _args(self, utility: str = "prospect_theory", rf: float = 0.04,
              tail_fraction: float = 0.05) -> argparse.Namespace:
        ns = argparse.Namespace()
        ns.utility = utility
        ns.rf = rf
        ns.tail_fraction = tail_fraction
        return ns

    def test_prospect_theory(self):
        from fxtrading.portfolio.utility import ProspectTheoryUtilityFunction
        uf = _build_utility(self._args("prospect_theory"))
        assert isinstance(uf, ProspectTheoryUtilityFunction)

    def test_convex_loss(self):
        from fxtrading.portfolio.utility import ConvexLossUtilityFunction
        uf = _build_utility(self._args("convex_loss"))
        assert isinstance(uf, ConvexLossUtilityFunction)

    def test_cvar(self):
        from fxtrading.portfolio.utility import CVaRUtilityFunction
        uf = _build_utility(self._args("cvar"))
        assert isinstance(uf, CVaRUtilityFunction)

    def test_sortino(self):
        from fxtrading.portfolio.utility import SortinoRatioUtilityFunction
        uf = _build_utility(self._args("sortino"))
        assert isinstance(uf, SortinoRatioUtilityFunction)

    def test_omega(self):
        from fxtrading.portfolio.utility import OmegaRatioUtilityFunction
        uf = _build_utility(self._args("omega"))
        assert isinstance(uf, OmegaRatioUtilityFunction)

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            _build_utility(self._args("magical_utility"))


# ─── cmd_demo ─────────────────────────────────────────────────────────────────


class TestCmdDemo:

    def test_runs_without_error(self, capsys):
        cmd_demo(argparse.Namespace())

    def test_prints_summary(self, capsys):
        cmd_demo(argparse.Namespace())
        out = capsys.readouterr().out
        assert "Portfolio:" in out
        assert "Final allocation:" in out

    def test_shows_three_assets(self, capsys):
        cmd_demo(argparse.Namespace())
        out = capsys.readouterr().out
        for sym in ("SPY", "QQQ", "IWM"):
            assert sym in out


# ─── cmd_evaluate ─────────────────────────────────────────────────────────────


class TestCmdEvaluate:

    def _make_args(self, symbols="A,B", weights="0.5,0.5",
                   data_dir=None, utility="prospect_theory"):
        ns = argparse.Namespace()
        ns.symbols = symbols
        ns.weights = weights
        ns.name = "Test"
        ns.start_date = "2020-01-01"
        ns.end_date = "2020-07-01"
        ns.data_dir = data_dir
        ns.utility = utility
        ns.rf = 0.04
        ns.tail_fraction = 0.05
        ns.time_period_days = 45
        return ns

    def test_runs_offline_without_data_dir(self, capsys):
        """Without --data-dir, synthetic demo prices are used."""
        cmd_evaluate(self._make_args())
        out = capsys.readouterr().out
        result = json.loads(out)
        assert "weighted_utility" in result
        assert "sharpe_ratio" in result

    def test_output_is_valid_json(self, capsys):
        cmd_evaluate(self._make_args())
        out = capsys.readouterr().out
        result = json.loads(out)
        assert isinstance(result, dict)

    def test_contains_expected_fields(self, capsys):
        cmd_evaluate(self._make_args())
        out = capsys.readouterr().out
        result = json.loads(out)
        for field in ("name", "symbols", "weights", "full_period_cagr",
                      "average_cagr", "sharpe_ratio", "max_drawdown",
                      "weighted_utility", "n_observations"):
            assert field in result, f"Missing field: {field}"

    def test_all_utility_types(self, capsys):
        for ut in ("prospect_theory", "convex_loss", "cvar", "sortino", "omega"):
            cmd_evaluate(self._make_args(utility=ut))
            out = capsys.readouterr().out
            result = json.loads(out)
            assert result["utility_type"] is not None

    def test_data_dir_missing_raises(self, tmp_path):
        ns = self._make_args(data_dir=str(tmp_path / "nonexistent"))
        with pytest.raises(Exception):
            cmd_evaluate(ns)


# ─── cmd_optimize ─────────────────────────────────────────────────────────────


class TestCmdOptimize:

    def _make_args(self, symbols="A,B", weights="0.5,0.5",
                   data_dir=None, objective="utility"):
        ns = argparse.Namespace()
        ns.symbols = symbols
        ns.weights = weights
        ns.name = "Test"
        ns.start_date = "2020-01-01"
        ns.end_date = "2020-07-01"
        ns.data_dir = data_dir
        ns.utility = "prospect_theory"
        ns.rf = 0.04
        ns.tail_fraction = 0.05
        ns.time_period_days = 45
        ns.objective = objective
        ns.step_size = 0.05
        ns.max_epochs = 3
        ns.min_improvement = 0.0
        ns.max_weight = 0.9
        ns.annealing_temperature = 0.0
        ns.annealing_decay = 0.95
        ns.n_starts = 1
        ns.seed = 42
        ns.json = False
        return ns

    def test_runs_offline(self, capsys):
        cmd_optimize(self._make_args())
        out = capsys.readouterr().out
        assert "Portfolio:" in out
        assert "Final allocation:" in out

    def test_json_flag_emits_json(self, capsys):
        ns = self._make_args()
        ns.json = True
        cmd_optimize(ns)
        out = capsys.readouterr().out
        # Last line(s) should be JSON — find the JSON block
        lines = out.strip().split("\n")
        # JSON output follows the summary
        json_start = next(
            (i for i, line in enumerate(lines) if line.strip().startswith("{")), None
        )
        assert json_start is not None
        json_text = "\n".join(lines[json_start:])
        result = json.loads(json_text)
        assert "portfolio_name" in result

    def test_sharpe_objective(self, capsys):
        cmd_optimize(self._make_args(objective="sharpe"))
        out = capsys.readouterr().out
        assert "sharpe" in out.lower() or "Portfolio:" in out
