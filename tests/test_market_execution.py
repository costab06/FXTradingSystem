"""FXMarket migrated component tests — Acceptance Tasks 1-3.

Coverage map
------------
Task 1  Migrate original FXMarket tests: TestSmartOrderRouter (5 tests),
        TestOANDAFeed (2 tests).  All other FXMarket tests are already
        covered by existing FXTradingSystem test files:
          test_hff.py         ← FXMarket test_hff.py     (58 tests, identical)
          test_afml.py        ← FXMarket test_afml.py    (116 tests, identical)
          test_market.py      ← FXMarket test_market.py  TestQuote + TestMarketAggregator
          test_dukascopy.py   ← FXMarket test_dukascopy.py (all 21 tests,
                                 fixed via hist._client = mock_client)

Task 2  Deterministic offline functional coverage for all migrated components:
        execution models, SOR, OANDAFeed, StrategyBase/Context,
        Wallet, backtest engine, StrategyManager.

Task 3  Numerical / behavioral parity:
        - JPY pip correction (endswith("JPY") vs "JPY" in pair)
        - HRP _quasi_diag linkage fix (n_leaves = link.shape[0] + 1)
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from fxtrading.market.aggregator import MarketAggregator
from fxtrading.market.models import (
    AggregatedQuote,
    FeedStatus,
    Fill,
    OrderRequest,
    OrderStatus,
    OrderType,
    Quote,
    RoutingDecision,
    Side,
)
from fxtrading.market.sor import SmartOrderRouter, _extract_fill_price
from fxtrading.market.feeds.oanda import OANDAFeed, _from_oanda, _to_oanda
from fxtrading.market.strategy.base import StrategyBase, StrategyContext
from fxtrading.market.strategy.backtest import (
    Wallet,
    _metrics,
    _update_pos,
    run_backtest,
)
from fxtrading.market.strategy.manager import StrategyManager, _validate_name

UTC = timezone.utc


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _quote(provider: str, pair: str, bid: float, ask: float, age: float = 0.0) -> Quote:
    ts = datetime.now(UTC) - timedelta(seconds=age)
    return Quote(provider=provider, pair=pair, bid=bid, ask=ask, timestamp=ts)


def _make_ticks(n: int, pair: str = "EURUSD",
                bid: float = 1.0810, ask: float = 1.0812) -> list[Quote]:
    base_ts = datetime(2024, 6, 17, 10, 0, 0, tzinfo=UTC)
    return [
        Quote(provider="dukascopy", pair=pair, bid=bid, ask=ask,
              timestamp=base_ts + timedelta(seconds=i))
        for i in range(n)
    ]


# ── Task 2: Execution models ───────────────────────────────────────────────────

class TestExecutionModels:
    def test_side_values(self):
        assert Side.BUY.value == "buy"
        assert Side.SELL.value == "sell"

    def test_order_type_values(self):
        assert OrderType.MARKET.value == "market"
        assert OrderType.LIMIT.value == "limit"

    def test_order_status_values(self):
        expected = {"filled", "rejected", "partial", "cancelled", "error", "pending"}
        assert {s.value for s in OrderStatus} == expected

    def test_order_request_defaults(self):
        req = OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        assert req.order_type == OrderType.MARKET
        assert req.limit_price is None
        assert req.max_slippage_pips == 3.0
        assert len(req.order_id) == 32          # uuid4().hex

    def test_order_id_unique_per_instance(self):
        r1 = OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        r2 = OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        assert r1.order_id != r2.order_id

    def test_fill_defaults(self):
        f = Fill(
            order_id="abc", provider="oanda", pair="EURUSD",
            side=Side.BUY, quantity=100_000,
            fill_price=1.0812, requested_price=1.0812,
        )
        assert f.status == OrderStatus.FILLED
        assert f.slippage_pips == 0.0
        assert f.commission == 0.0
        assert isinstance(f.timestamp, datetime)

    def test_routing_decision_fields(self):
        q = _quote("oanda", "EURUSD", 1.0810, 1.0812)
        req = OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        rd = RoutingDecision(
            order_id=req.order_id, pair="EURUSD", side=Side.BUY,
            selected_provider="oanda", selected_price=1.0812,
            all_quotes=[q], reason="Best ask",
        )
        assert rd.pair == "EURUSD"
        assert rd.selected_provider == "oanda"
        assert isinstance(rd.timestamp, datetime)


# ── Task 1+2: SmartOrderRouter ─────────────────────────────────────────────────

class TestSmartOrderRouter:
    def _make_agg(self, quotes: list[Quote]) -> MarketAggregator:
        agg = MagicMock(spec=MarketAggregator)
        agg.all_quotes.side_effect = lambda pair: [q for q in quotes if q.pair == pair]
        return agg

    def _make_feed(self, fill_price: float) -> MagicMock:
        feed = MagicMock()
        feed.place_order = AsyncMock(return_value={
            "orderFillTransaction": {"price": str(fill_price)}
        })
        return feed

    # Migrated from FXMarket test_market.py ────────────────────────────────────

    def test_buy_routes_to_best_ask(self):
        quotes = [
            _quote("oanda", "EURUSD", 1.0810, 1.0813),
            _quote("ib",    "EURUSD", 1.0811, 1.0812),   # better ask
        ]
        sor = SmartOrderRouter(self._make_agg(quotes),
                               {"oanda": self._make_feed(1.0813),
                                "ib":    self._make_feed(1.0812)},
                               stale_seconds=5.0)
        fill = asyncio.run(sor.execute(
            OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        ))
        assert fill.status == OrderStatus.FILLED
        assert fill.provider == "ib"
        assert fill.fill_price == pytest.approx(1.0812)

    def test_sell_routes_to_best_bid(self):
        quotes = [
            _quote("oanda", "EURUSD", 1.0811, 1.0813),   # better bid
            _quote("ib",    "EURUSD", 1.0810, 1.0812),
        ]
        sor = SmartOrderRouter(self._make_agg(quotes),
                               {"oanda": self._make_feed(1.0811),
                                "ib":    self._make_feed(1.0810)},
                               stale_seconds=5.0)
        fill = asyncio.run(sor.execute(
            OrderRequest(pair="EURUSD", side=Side.SELL, quantity=100_000)
        ))
        assert fill.status == OrderStatus.FILLED
        assert fill.provider == "oanda"

    def test_no_quotes_returns_rejected(self):
        sor = SmartOrderRouter(self._make_agg([]), {}, stale_seconds=5.0)
        fill = asyncio.run(sor.execute(
            OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        ))
        assert fill.status == OrderStatus.REJECTED

    def test_slippage_exceeded_skips_provider(self):
        quotes = [_quote("oanda", "EURUSD", 1.0810, 1.0815)]
        sor = SmartOrderRouter(self._make_agg(quotes),
                               {"oanda": self._make_feed(1.0815)},
                               stale_seconds=5.0)
        fill = asyncio.run(sor.execute(
            OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000,
                         limit_price=1.0810, max_slippage_pips=3.0)
        ))
        assert fill.status == OrderStatus.REJECTED

    def test_failover_on_execution_error(self):
        quotes = [
            _quote("oanda", "EURUSD", 1.0810, 1.0812),
            _quote("ib",    "EURUSD", 1.0810, 1.0813),
        ]
        bad = MagicMock()
        bad.place_order = AsyncMock(side_effect=RuntimeError("connection lost"))
        sor = SmartOrderRouter(self._make_agg(quotes),
                               {"oanda": bad, "ib": self._make_feed(1.0813)},
                               stale_seconds=5.0)
        fill = asyncio.run(sor.execute(
            OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        ))
        assert fill.status == OrderStatus.FILLED
        assert fill.provider == "ib"

    # New coverage (Task 2) ────────────────────────────────────────────────────

    def test_stale_quotes_filtered_by_sor(self):
        quotes = [_quote("oanda", "EURUSD", 1.0810, 1.0812, age=10.0)]
        sor = SmartOrderRouter(self._make_agg(quotes),
                               {"oanda": self._make_feed(1.0812)},
                               stale_seconds=5.0)
        fill = asyncio.run(sor.execute(
            OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        ))
        assert fill.status == OrderStatus.REJECTED

    def test_fill_records_slippage_pips(self):
        # fill_price from provider is 1 pip worse than quoted ask
        quotes = [_quote("oanda", "EURUSD", 1.0810, 1.0812)]
        sor = SmartOrderRouter(self._make_agg(quotes),
                               {"oanda": self._make_feed(1.0813)},   # 1 pip worse
                               stale_seconds=5.0)
        fill = asyncio.run(sor.execute(
            OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000,
                         max_slippage_pips=5.0)
        ))
        assert fill.status == OrderStatus.FILLED
        assert fill.slippage_pips == pytest.approx(1.0)

    def test_rejected_fill_provider_is_none(self):
        sor = SmartOrderRouter(self._make_agg([]), {}, stale_seconds=5.0)
        fill = asyncio.run(sor.execute(
            OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000)
        ))
        assert fill.provider == "none"
        assert fill.fill_price == 0.0


# ── Task 2: _extract_fill_price ────────────────────────────────────────────────

class TestExtractFillPrice:
    def test_oanda_nested_path(self):
        assert _extract_fill_price(
            {"orderFillTransaction": {"price": "1.08120"}}, 1.0
        ) == pytest.approx(1.0812)

    def test_generic_price_key(self):
        assert _extract_fill_price({"price": "1.08130"}, 1.0) == pytest.approx(1.0813)

    def test_avg_fill_price_key(self):
        assert _extract_fill_price({"avgFillPrice": "1.08140"}, 1.0) == pytest.approx(1.0814)

    def test_fallback_to_quoted_price(self):
        assert _extract_fill_price({"unknown_key": "x"}, 1.0815) == pytest.approx(1.0815)

    def test_malformed_nested_falls_through(self):
        assert _extract_fill_price(
            {"orderFillTransaction": {"price": "not_a_number"}}, 1.0816
        ) == pytest.approx(1.0816)


# ── Task 1+2: OANDAFeed ────────────────────────────────────────────────────────

class TestOANDAFeed:
    # Migrated from FXMarket test_market.py ────────────────────────────────────

    def test_parse_price_message(self):
        feed = OANDAFeed(api_key="test", account_id="123", pairs=["EURUSD"])
        msg = {
            "type": "PRICE",
            "instrument": "EUR_USD",
            "bids": [{"price": "1.08100", "liquidity": 2_000_000}],
            "asks": [{"price": "1.08120", "liquidity": 1_000_000}],
            "time": "2025-01-01T12:00:00.000000Z",
        }
        quote = feed._parse_price(msg)
        assert quote is not None
        assert quote.pair == "EURUSD"
        assert quote.bid == pytest.approx(1.0810)
        assert quote.ask == pytest.approx(1.0812)
        assert quote.provider == "oanda"

    def test_parse_price_missing_bids_returns_none(self):
        feed = OANDAFeed(api_key="test", account_id="123", pairs=["EURUSD"])
        msg = {"type": "PRICE", "instrument": "EUR_USD", "bids": [], "asks": []}
        assert feed._parse_price(msg) is None

    # New coverage (Task 2) ────────────────────────────────────────────────────

    def test_to_oanda_conversion(self):
        assert _to_oanda("EURUSD") == "EUR_USD"
        assert _to_oanda("USDJPY") == "USD_JPY"
        assert _to_oanda("GBPUSD") == "GBP_USD"

    def test_from_oanda_conversion(self):
        assert _from_oanda("EUR_USD") == "EURUSD"
        assert _from_oanda("USD_JPY") == "USDJPY"

    def test_parse_price_bid_ask_sizes(self):
        feed = OANDAFeed(api_key="test", account_id="123", pairs=["EURUSD"])
        msg = {
            "type": "PRICE",
            "instrument": "EUR_USD",
            "bids": [{"price": "1.08100", "liquidity": 2_000_000}],
            "asks": [{"price": "1.08120", "liquidity": 500_000}],
            "time": "2025-01-01T12:00:00.000000Z",
        }
        quote = feed._parse_price(msg)
        assert quote is not None
        assert quote.bid_size == pytest.approx(2_000_000.0)
        assert quote.ask_size == pytest.approx(500_000.0)

    def test_parse_price_invalid_timestamp_fallback(self):
        feed = OANDAFeed(api_key="test", account_id="123", pairs=["EURUSD"])
        msg = {
            "type": "PRICE",
            "instrument": "EUR_USD",
            "bids": [{"price": "1.08100"}],
            "asks": [{"price": "1.08120"}],
            "time": "not-a-valid-timestamp",
        }
        quote = feed._parse_price(msg)
        assert quote is not None
        assert quote.timestamp.tzinfo is not None   # fell back to datetime.now(UTC)

    def _mock_httpx_client(self, mock_httpx, status: int, response_data: dict) -> AsyncMock:
        mock_client = AsyncMock()
        mock_ctx = MagicMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_client)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_httpx.AsyncClient.return_value = mock_ctx
        mock_resp = MagicMock()
        mock_resp.status_code = status
        mock_resp.json.return_value = response_data
        mock_client.post = AsyncMock(return_value=mock_resp)
        return mock_client

    def test_place_order_market_buy(self):
        feed = OANDAFeed(api_key="key", account_id="123", pairs=["EURUSD"])
        expected = {"orderFillTransaction": {"price": "1.08120"}}

        with patch("fxtrading.market.feeds.oanda.httpx") as mock_httpx:
            mc = self._mock_httpx_client(mock_httpx, 201, expected)
            result = asyncio.run(feed.place_order("EURUSD", "BUY", 100_000))

        assert result == expected
        payload = mc.post.call_args.kwargs["json"]
        order = payload["order"]
        assert order["units"] == "100000"        # positive for BUY
        assert order["timeInForce"] == "FOK"
        assert order["instrument"] == "EUR_USD"

    def test_place_order_market_sell_negative_units(self):
        feed = OANDAFeed(api_key="key", account_id="123", pairs=["EURUSD"])

        with patch("fxtrading.market.feeds.oanda.httpx") as mock_httpx:
            mc = self._mock_httpx_client(mock_httpx, 201, {})
            asyncio.run(feed.place_order("EURUSD", "SELL", 50_000))

        order = mc.post.call_args.kwargs["json"]["order"]
        assert order["units"] == "-50000"        # negative for SELL

    def test_place_order_limit_uses_gtc(self):
        feed = OANDAFeed(api_key="key", account_id="123", pairs=["EURUSD"])

        with patch("fxtrading.market.feeds.oanda.httpx") as mock_httpx:
            mc = self._mock_httpx_client(mock_httpx, 201, {})
            asyncio.run(feed.place_order("EURUSD", "BUY", 100_000,
                                         order_type="LIMIT", limit_price=1.0810))

        order = mc.post.call_args.kwargs["json"]["order"]
        assert order["timeInForce"] == "GTC"
        assert float(order["price"]) == pytest.approx(1.0810)


# ── Task 2: StrategyBase / StrategyContext ─────────────────────────────────────

class TestStrategyBase:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            StrategyBase()  # type: ignore[abstract]

    def test_context_fields_accessible(self):
        bids = np.array([1.0810, 1.0811, 1.0812])
        asks = np.array([1.0812, 1.0813, 1.0814])
        mids = (bids + asks) / 2
        ctx = StrategyContext(
            pair="EURUSD", bid=bids, ask=asks, mid=mids,
            timestamps=[datetime.now(UTC)],
            position=0.0, avg_price=0.0,
        )
        assert ctx.pair == "EURUSD"
        assert len(ctx.mid) == 3
        assert ctx.position == 0.0
        assert ctx.avg_price == 0.0

    def test_lifecycle_hooks_no_raise(self):
        class _Minimal(StrategyBase):
            def on_tick(self, ctx): return None

        s = _Minimal()
        s.on_start()
        s.on_stop()
        s.on_fill(None)

    def test_default_attributes(self):
        class _Minimal(StrategyBase):
            def on_tick(self, ctx): return None

        s = _Minimal()
        assert s.pair == "EURUSD"
        assert s.quantity == 10_000
        assert s.warmup_hours == 24
        assert s.max_history == 5_000


# ── Task 2: Wallet ─────────────────────────────────────────────────────────────

class TestWallet:
    def test_create_domestic_quote_splits_evenly(self):
        # domestic=USD == quote currency of EURUSD
        w = Wallet.create(capital=100.0, domestic="USD",
                          base="EUR", quote="USD",
                          initial_ask=1.0, initial_bid=1.0)
        assert w.balances["USD"] == pytest.approx(50.0)
        assert w.balances["EUR"] == pytest.approx(50.0)   # 50 / 1.0

    def test_create_domestic_base(self):
        # domestic=EUR == base currency of EURUSD
        w = Wallet.create(capital=100.0, domestic="EUR",
                          base="EUR", quote="USD",
                          initial_ask=1.1, initial_bid=1.09)
        assert w.balances["EUR"] == pytest.approx(50.0)
        assert w.balances["USD"] == pytest.approx(54.5)   # 50 * 1.09

    def test_create_domestic_neither_treated_as_quote(self):
        # domestic=GBP is neither base nor quote — treated same as domestic=quote
        w = Wallet.create(capital=100.0, domestic="GBP",
                          base="EUR", quote="USD",
                          initial_ask=2.0, initial_bid=2.0)
        assert w.balances["USD"] == pytest.approx(50.0)
        assert w.balances["EUR"] == pytest.approx(25.0)   # 50 / 2.0

    def test_value_in_domestic_quote_round_trips(self):
        w = Wallet.create(capital=100.0, domestic="USD",
                          base="EUR", quote="USD",
                          initial_ask=1.0, initial_bid=1.0)
        assert w.value_in_domestic(mid=1.0) == pytest.approx(100.0)

    def test_value_in_domestic_base_round_trips(self):
        w = Wallet.create(capital=100.0, domestic="EUR",
                          base="EUR", quote="USD",
                          initial_ask=1.1, initial_bid=1.1)
        # EUR=50, USD=55; value = 50 + 55/1.1 = 100
        assert w.value_in_domestic(mid=1.1) == pytest.approx(100.0)

    def test_can_buy_has_funds(self):
        w = Wallet.create(capital=1000.0, domestic="USD",
                          base="EUR", quote="USD",
                          initial_ask=1.0, initial_bid=1.0)
        assert w.can_buy(10.0, 1.0) is True

    def test_can_buy_insufficient_funds(self):
        w = Wallet.create(capital=100.0, domestic="USD",
                          base="EUR", quote="USD",
                          initial_ask=1.0, initial_bid=1.0)
        # USD=50; would cost 1000
        assert w.can_buy(1000.0, 1.0) is False

    def test_can_sell_has_funds(self):
        w = Wallet.create(capital=100.0, domestic="USD",
                          base="EUR", quote="USD",
                          initial_ask=1.0, initial_bid=1.0)
        assert w.can_sell(10.0) is True

    def test_buy_updates_balances(self):
        w = Wallet.create(capital=100.0, domestic="USD",
                          base="EUR", quote="USD",
                          initial_ask=1.0, initial_bid=1.0)
        w.buy(10.0, 1.0)
        assert w.balances["EUR"] == pytest.approx(60.0)
        assert w.balances["USD"] == pytest.approx(40.0)

    def test_sell_updates_balances(self):
        w = Wallet.create(capital=100.0, domestic="USD",
                          base="EUR", quote="USD",
                          initial_ask=1.0, initial_bid=1.0)
        w.sell(10.0, 1.0)
        assert w.balances["EUR"] == pytest.approx(40.0)
        assert w.balances["USD"] == pytest.approx(60.0)


# ── Task 2: Backtest engine internals ─────────────────────────────────────────

class TestUpdatePos:
    def test_open_long(self):
        pos, avg = _update_pos(0.0, 0.0, 10_000.0, 1.0810)
        assert pos == pytest.approx(10_000.0)
        assert avg == pytest.approx(1.0810)

    def test_close_to_zero(self):
        pos, avg = _update_pos(10_000.0, 1.0810, -10_000.0, 1.0815)
        assert pos == pytest.approx(0.0)
        assert avg == pytest.approx(0.0)

    def test_add_to_long_vwap_average(self):
        # 10k @ 1.0810, then 10k @ 1.0812 → avg 1.0811
        pos, avg = _update_pos(10_000.0, 1.0810, 10_000.0, 1.0812)
        assert pos == pytest.approx(20_000.0)
        assert avg == pytest.approx(1.0811)

    def test_open_short(self):
        pos, avg = _update_pos(0.0, 0.0, -10_000.0, 1.0810)
        assert pos == pytest.approx(-10_000.0)
        assert avg == pytest.approx(1.0810)


class TestMetrics:
    def test_no_trades_returns_summary(self):
        m = _metrics([], 10_000.0, 10_000.0, 10_100.0, "USD", "USD", 1.0)
        assert m["num_closing_trades"] == 0
        assert m["total_return_pct"] == pytest.approx(1.0)   # (100/10000)*100

    def test_all_wins_no_profit_factor(self):
        m = _metrics([10.0, 20.0, 30.0], 10_000.0, 10_000.0, 10_060.0, "USD", "USD", 1.0)
        assert m["num_closing_trades"] == 3
        assert m["win_rate_pct"] == pytest.approx(100.0)
        assert m["profit_factor"] is None   # no losses → undefined

    def test_mixed_trades_metrics(self):
        m = _metrics([10.0, -5.0, 8.0, -3.0],
                     10_000.0, 10_000.0, 10_010.0, "USD", "USD", 1.0)
        assert m["num_closing_trades"] == 4
        assert m["win_rate_pct"] == pytest.approx(50.0)
        assert m["profit_factor"] == pytest.approx(18.0 / 8.0, abs=0.01)
        assert "sharpe_ratio" in m
        assert "max_drawdown" in m


# ── Task 2: run_backtest (mocked DukascopyHistory) ────────────────────────────

class TestRunBacktest:
    # Simple strategy stubs ────────────────────────────────────────────────────

    class _AlwaysBuy(StrategyBase):
        pair = "EURUSD"; quantity = 1_000; warmup_hours = 0; max_history = 100
        def on_tick(self, ctx): return "buy"

    class _NullStrategy(StrategyBase):
        pair = "EURUSD"; quantity = 1_000; warmup_hours = 0; max_history = 100
        def on_tick(self, ctx): return None

    class _ErrorStrategy(StrategyBase):
        pair = "EURUSD"; quantity = 1_000; warmup_hours = 0; max_history = 100
        def on_tick(self, ctx): raise ValueError("intentional")

    _START = datetime(2024, 6, 17, 10, 0, 0, tzinfo=UTC)
    _END   = datetime(2024, 6, 17, 11, 0, 0, tzinfo=UTC)

    def _run(self, strategy, ticks, **kw):
        with patch("fxtrading.market.strategy.backtest.DukascopyHistory") as MockHist:
            MockHist.return_value.fetch_range = AsyncMock(return_value=ticks)
            return asyncio.run(run_backtest(strategy, self._START, self._END, **kw))

    def test_empty_ticks_produces_no_data_error(self):
        result = self._run(self._NullStrategy(), [])
        assert result["status"] == "done"
        assert result["metrics"].get("error") == "No tick data for this range"

    def test_buy_signal_creates_trade(self):
        ticks = _make_ticks(20)
        result = self._run(self._AlwaysBuy(), ticks, capital=10_000.0)
        assert result["status"] == "done"
        assert any("buy" in t["side"].lower() for t in result["trades"])

    def test_eob_close_appended_when_long(self):
        ticks = _make_ticks(20)
        result = self._run(self._AlwaysBuy(), ticks, capital=10_000.0)
        assert any("close" in t["side"].lower() for t in result["trades"])

    def test_strategy_exception_does_not_crash(self):
        ticks = _make_ticks(10)
        result = self._run(self._ErrorStrategy(), ticks)
        # Per-tick exceptions are caught; backtest completes normally
        assert result["status"] == "done"

    def test_result_contains_expected_keys(self):
        ticks = _make_ticks(5)
        result = self._run(self._NullStrategy(), ticks)
        for key in ("id", "status", "pair", "metrics", "trades",
                    "equity_curve", "price_series"):
            assert key in result


# ── Task 2: StrategyManager ────────────────────────────────────────────────────

class TestStrategyManager:
    def _make_manager(self, tmp_path: Path) -> StrategyManager:
        return StrategyManager(strategy_dir=tmp_path,
                               aggregator=MagicMock(),
                               sor=MagicMock())

    def test_seed_creates_example_strategies(self, tmp_path):
        mgr = self._make_manager(tmp_path)
        names = mgr.list_names()
        assert "ewma_cross" in names
        assert "ewma_cross_theta" in names

    def test_save_and_read_code(self, tmp_path):
        mgr = self._make_manager(tmp_path)
        code = "# stub\n"
        mgr.save_code("my_strat", code)
        assert mgr.read_code("my_strat") == code

    def test_delete_removes_file(self, tmp_path):
        mgr = self._make_manager(tmp_path)
        mgr.save_code("temp_strat", "# stub\n")
        assert "temp_strat" in mgr.list_names()
        mgr.delete("temp_strat")
        assert "temp_strat" not in mgr.list_names()

    def test_read_missing_raises_file_not_found(self, tmp_path):
        mgr = self._make_manager(tmp_path)
        with pytest.raises(FileNotFoundError):
            mgr.read_code("nonexistent")

    def test_validate_name_rejects_path_traversal(self):
        with pytest.raises(ValueError):
            _validate_name("../etc/passwd")

    def test_validate_name_rejects_spaces(self):
        with pytest.raises(ValueError):
            _validate_name("strat name")

    def test_validate_name_accepts_alphanumeric_with_underscores(self):
        _validate_name("my_strategy_01")   # should not raise

    def test_status_stopped_before_start(self, tmp_path):
        mgr = self._make_manager(tmp_path)
        assert mgr.status("ewma_cross") == "stopped"


# ── Task 3: JPY pip correction parity ─────────────────────────────────────────

class TestJPYPipParity:
    """Verify the endswith("JPY") correction applied during migration.

    Original FXMarket sor.py + strategy/runner.py used ``"JPY" in pair``,
    which incorrectly applies the 0.01 pip divisor to any pair *containing*
    "JPY" anywhere in the name.  The migrated code uses ``pair.endswith("JPY")``.
    """

    def _slippage(self, pair: str, side: Side,
                  limit_price: float, execute_price: float) -> float:
        agg = MagicMock(spec=MarketAggregator)
        sor = SmartOrderRouter(agg, {})
        order = OrderRequest(pair=pair, side=side, quantity=1_000,
                              limit_price=limit_price, max_slippage_pips=999.0)
        bid = execute_price - 0.001 if side == Side.BUY else execute_price
        ask = execute_price if side == Side.BUY else execute_price + 0.001
        quote = _quote("oanda", pair, bid=bid, ask=ask)
        return sor._slippage_pips(order, quote)

    def test_usdjpy_buy_uses_jpy_divisor(self):
        # limit=149.50, ask=149.51 → delta=0.01 → 0.01/0.01 = 1.0 pip
        order = OrderRequest(pair="USDJPY", side=Side.BUY, quantity=100_000,
                              limit_price=149.50, max_slippage_pips=5.0)
        quote = _quote("oanda", "USDJPY", bid=149.50, ask=149.51)
        sor = SmartOrderRouter(MagicMock(spec=MarketAggregator), {})
        assert sor._slippage_pips(order, quote) == pytest.approx(1.0)

    def test_eurjpy_sell_uses_jpy_divisor(self):
        # limit=165.00, bid=164.99 → delta=0.01 → 0.01/0.01 = 1.0 pip
        order = OrderRequest(pair="EURJPY", side=Side.SELL, quantity=100_000,
                              limit_price=165.00, max_slippage_pips=5.0)
        quote = _quote("oanda", "EURJPY", bid=164.99, ask=165.02)
        sor = SmartOrderRouter(MagicMock(spec=MarketAggregator), {})
        assert sor._slippage_pips(order, quote) == pytest.approx(1.0)

    def test_eurusd_uses_standard_divisor(self):
        # limit=1.0810, ask=1.0815 → delta=0.0005 → 0.0005/0.0001 = 5.0 pips
        order = OrderRequest(pair="EURUSD", side=Side.BUY, quantity=100_000,
                              limit_price=1.0810, max_slippage_pips=10.0)
        quote = _quote("oanda", "EURUSD", bid=1.0810, ask=1.0815)
        sor = SmartOrderRouter(MagicMock(spec=MarketAggregator), {})
        assert sor._slippage_pips(order, quote) == pytest.approx(5.0)

    def test_no_limit_price_zero_slippage(self):
        order = OrderRequest(pair="USDJPY", side=Side.BUY, quantity=100_000)
        assert order.limit_price is None
        quote = _quote("oanda", "USDJPY", bid=149.50, ask=149.60)
        sor = SmartOrderRouter(MagicMock(spec=MarketAggregator), {})
        assert sor._slippage_pips(order, quote) == 0.0

    def test_jpyusd_hypothetical_uses_non_jpy_divisor(self):
        """Hypothetical "JPYUSD" does not end in "JPY" → standard 0.0001 divisor.

        Old bug (``"JPY" in pair``): "JPYUSD" would use 0.01 → 10x too lenient.
        Fixed (``pair.endswith("JPY")``): uses 0.0001 → correct.
        """
        order = OrderRequest(pair="JPYUSD", side=Side.BUY, quantity=100_000,
                              limit_price=0.00670, max_slippage_pips=99.0)
        # ask=0.00671, delta=0.00001 → 0.00001/0.0001 = 0.1 pip (endswith, correct)
        quote = _quote("oanda", "JPYUSD", bid=0.00670, ask=0.00671)
        sor = SmartOrderRouter(MagicMock(spec=MarketAggregator), {})
        slippage = sor._slippage_pips(order, quote)
        assert slippage == pytest.approx(0.1, abs=0.001)


# ── Task 3: HRP quasi-diag parity ─────────────────────────────────────────────

class TestHRPQuasiDiag:
    """Verify the _quasi_diag fix: leaf indices correct for n ≥ 3 assets.

    FXMarket bug:   n_leaves = link[-1,3] - link.shape[0] = 4-3 = 1 (wrong).
    After fix:      n_leaves = link.shape[0] + 1 = 4 (correct).

    linkage format: each row is [left, right, distance, count].
    Internal nodes numbered n, n+1, ...  Leaves are 0..n-1.
    """

    @staticmethod
    def _linkage_4() -> np.ndarray:
        """Balanced 4-asset dendrogram: (0,1)→4, (2,3)→5, (4,5)→6."""
        return np.array([
            [0, 1, 0.1, 2],
            [2, 3, 0.2, 2],
            [4, 5, 0.3, 4],
        ], dtype=float)

    def test_returns_all_four_leaves(self):
        from fxtrading.afml.hrp import _get_quasi_diag
        order = _get_quasi_diag(self._linkage_4())
        assert len(order) == 4
        assert set(order) == {0, 1, 2, 3}

    def test_no_internal_node_ids_in_output(self):
        from fxtrading.afml.hrp import _get_quasi_diag
        link = self._linkage_4()
        order = _get_quasi_diag(link)
        n_leaves = link.shape[0] + 1   # 4
        assert all(0 <= idx < n_leaves for idx in order)

    def test_sibling_leaves_are_adjacent(self):
        """Assets 0,1 and assets 2,3 must each appear next to each other."""
        from fxtrading.afml.hrp import _get_quasi_diag
        order = _get_quasi_diag(self._linkage_4())
        assert abs(order.index(0) - order.index(1)) == 1
        assert abs(order.index(2) - order.index(3)) == 1

    def test_three_asset_dendrogram(self):
        from fxtrading.afml.hrp import _get_quasi_diag
        # (0,1)→3, (3,2)→4
        link = np.array([
            [0, 1, 0.1, 2],
            [3, 2, 0.2, 3],
        ], dtype=float)
        order = _get_quasi_diag(link)
        assert len(order) == 3
        assert set(order) == {0, 1, 2}

    def test_hrp_weights_sum_to_one(self):
        """Full HRP pipeline smoke-test: weights sum to 1."""
        import pandas as pd
        from fxtrading.afml.hrp import hrp

        rng = np.random.default_rng(42)
        returns = pd.DataFrame(
            rng.standard_normal((252, 5)),
            columns=list("ABCDE"),
        )
        weights = hrp(returns)
        assert weights.sum() == pytest.approx(1.0, abs=1e-10)
        assert all(weights >= 0)
