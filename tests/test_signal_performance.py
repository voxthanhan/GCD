#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for scripts/signal_performance.py

Covers:
  1. Signal classification & direction
  2. SignalRecord dataclass
  3. Format helpers (_pct, _f2, _sig, etc.)
  4. Statistical functions (_sample_stdev, _t_test, _sortino)
  5. compute_forward_returns — core forward return engine
  6. compute_metrics — full metrics computation
  7. Layer 1-5 analysis functions
  8. Export functions (CSV, Markdown)
"""

import csv
import math
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.signal_performance import (
    # Constants & classification
    SIGNAL_ORDER,
    BULLISH_SIGNALS,
    BEARISH_SIGNALS,
    NEUTRAL_SIGNALS,
    ACTION_MAP,
    P_BULLISH_BINS,
    signal_direction,
    # Data types
    SignalRecord,
    ForwardRecord,
    # Core computation
    compute_forward_returns,
    compute_metrics,
    # Aggregation
    _gather,
    # Layers
    layer1_signal_returns,
    layer2_regime_analysis,
    layer3_confidence_analysis,
    layer4_risk_metrics,
    layer5_action_map,
    # Format helpers
    _pct,
    _pct_abs,
    _f2,
    _sig,
    _action_display,
    # Statistical helpers
    _sample_stdev,
    _t_test,
    _t_cdf,
    _beta_incomplete_reg,
    _sortino,
    # Export
    export_csv,
    export_markdown,
)


# ============================================================================
# Fixtures — synthetic data builders
# ============================================================================

def _make_signal_record(
    symbol: str = "VNM",
    scan_date: str = "2025-01-01",
    signal: str = "MUA MẠNH",
    total_score: float = 80.0,
    signal_confidence: float = 0.9,
    p_bullish: float = 0.8,
    p_neutral: float = 0.1,
    p_bearish: float = 0.1,
    close: float = 100.0,
    open_price: float = 99.0,
    high: float = 101.0,
    low: float = 98.0,
    market_state: str = "UPTREND",
) -> SignalRecord:
    """Helper to create a SignalRecord with sensible defaults."""
    return SignalRecord(
        symbol=symbol,
        scan_date=scan_date,
        signal=signal,
        total_score=total_score,
        signal_confidence=signal_confidence,
        p_bullish=p_bullish,
        p_neutral=p_neutral,
        p_bearish=p_bearish,
        close=close,
        open_price=open_price,
        high=high,
        low=low,
        market_state=market_state,
    )


def _make_price_series(
    prices: list,
    signal: str = "MUA MẠNH",
    symbol: str = "VNM",
    market_state: str = "UPTREND",
    p_bullish: float = 0.8,
) -> list:
    """
    Build a list of SignalRecords from (open, close, high, low) tuples.
    scan_date auto-incremented.
    """
    records = []
    for i, (o, c, h, l) in enumerate(prices):
        records.append(_make_signal_record(
            symbol=symbol,
            scan_date=f"2025-01-{i+1:02d}",
            signal=signal,
            close=c,
            open_price=o,
            high=h,
            low=l,
            market_state=market_state,
            p_bullish=p_bullish,
        ))
    return records


# ============================================================================
# 1. Signal Classification
# ============================================================================

class TestSignalClassification:
    """Test signal_direction() and signal set coverage."""

    def test_bullish_signals_return_positive_one(self):
        for sig in BULLISH_SIGNALS:
            assert signal_direction(sig) == 1.0, f"{sig} should be +1.0"

    def test_bearish_signals_return_negative_one(self):
        for sig in BEARISH_SIGNALS:
            assert signal_direction(sig) == -1.0, f"{sig} should be -1.0"

    def test_neutral_signals_return_zero(self):
        for sig in NEUTRAL_SIGNALS:
            assert signal_direction(sig) == 0.0, f"{sig} should be 0.0"

    def test_unknown_signal_returns_zero(self):
        assert signal_direction("RANDOM_SIGNAL") == 0.0
        assert signal_direction("") == 0.0

    def test_all_signal_order_classified(self):
        """Every signal in SIGNAL_ORDER must belong to exactly one set."""
        all_classified = BULLISH_SIGNALS | BEARISH_SIGNALS | NEUTRAL_SIGNALS
        for sig in SIGNAL_ORDER:
            assert sig in all_classified, f"{sig} not classified"

    def test_signal_sets_disjoint(self):
        """No signal should belong to multiple categories."""
        assert BULLISH_SIGNALS.isdisjoint(BEARISH_SIGNALS)
        assert BULLISH_SIGNALS.isdisjoint(NEUTRAL_SIGNALS)
        assert BEARISH_SIGNALS.isdisjoint(NEUTRAL_SIGNALS)

    def test_action_map_covers_all_signals(self):
        """ACTION_MAP should have an entry for every signal in SIGNAL_ORDER."""
        for sig in SIGNAL_ORDER:
            assert sig in ACTION_MAP, f"{sig} missing from ACTION_MAP"


# ============================================================================
# 2. SignalRecord Dataclass
# ============================================================================

class TestSignalRecord:
    """Test SignalRecord __post_init__ auto-computes direction."""

    def test_bullish_signal_direction(self):
        rec = _make_signal_record(signal="MUA MẠNH")
        assert rec.direction == 1.0

    def test_bearish_signal_direction(self):
        rec = _make_signal_record(signal="BÁN MẠNH")
        assert rec.direction == -1.0

    def test_neutral_signal_direction(self):
        rec = _make_signal_record(signal="TRUNG LẬP")
        assert rec.direction == 0.0

    def test_all_fields_populated(self):
        rec = _make_signal_record(symbol="HPG", scan_date="2025-03-01")
        assert rec.symbol == "HPG"
        assert rec.scan_date == "2025-03-01"


# ============================================================================
# 3. Format Helpers
# ============================================================================

class TestFormatHelpers:
    """Test _pct, _pct_abs, _f2, _sig, _action_display."""

    def test_pct_positive(self):
        assert _pct(0.05) == "+5.00%"

    def test_pct_negative(self):
        assert _pct(-0.123) == "-12.30%"

    def test_pct_zero(self):
        assert _pct(0.0) == "+0.00%"

    def test_pct_abs(self):
        assert _pct_abs(0.75) == "75.0%"
        assert _pct_abs(0.0) == "0.0%"
        assert _pct_abs(1.0) == "100.0%"

    def test_f2_normal(self):
        assert _f2(1.234) == "1.23"
        assert _f2(-0.5) == "-0.50"

    def test_f2_infinity(self):
        assert _f2(float("inf")) == "∞"
        assert _f2(float("-inf")) == "-∞"

    def test_f2_large_value(self):
        result = _f2(99999.0)
        assert "." not in result  # Should use .0f format

    def test_sig_significant(self):
        assert _sig(0.01) == "★"
        assert _sig(0.04) == "★"

    def test_sig_marginal(self):
        assert _sig(0.05) == "☆"
        assert _sig(0.09) == "☆"

    def test_sig_not_significant(self):
        assert _sig(0.10) == "·"
        assert _sig(0.50) == "·"

    def test_action_display_icons(self):
        assert "LONG" in _action_display("LONG")
        assert "EXIT" in _action_display("EXIT_FULL")
        assert "SHORT" in _action_display("SHORT")
        assert "WATCH" in _action_display("WATCH")
        assert "SKIP" in _action_display("SKIP")

    def test_action_display_unknown_returns_raw(self):
        assert _action_display("UNKNOWN") == "UNKNOWN"


# ============================================================================
# 4. Statistical Functions
# ============================================================================

class TestStatisticalFunctions:
    """Test _sample_stdev, _t_test, _sortino."""

    def test_sample_stdev_known_value(self):
        """stdev([2,4,4,4,5,5,7,9]) ≈ 2.1381 (sample, n-1)."""
        data = [2, 4, 4, 4, 5, 5, 7, 9]
        result = _sample_stdev(data)
        # Population stdev = 2.0, but sample stdev (n-1) = √(32/7) ≈ 2.1381
        assert abs(result - 2.138089935299395) < 1e-10

    def test_sample_stdev_single_value(self):
        assert _sample_stdev([5.0]) == 0.0

    def test_sample_stdev_empty(self):
        assert _sample_stdev([]) == 0.0

    def test_sample_stdev_identical_values(self):
        assert _sample_stdev([3.0, 3.0, 3.0, 3.0]) == 0.0

    def test_t_test_significant_positive(self):
        """Large positive mean with small variance → t > 0, small p."""
        returns = [0.1] * 100
        returns = [r + (i % 2) * 0.001 for i, r in enumerate(returns)]
        t_stat, p_value = _t_test(returns)
        assert t_stat > 0
        assert p_value < 0.05

    def test_t_test_zero_mean(self):
        """Symmetric returns around 0 → t ≈ 0, p ≈ 1."""
        returns = [0.01, -0.01, 0.02, -0.02, 0.03, -0.03]
        t_stat, p_value = _t_test(returns)
        assert abs(t_stat) < 1.0
        assert p_value > 0.1

    def test_t_test_insufficient_data(self):
        t_stat, p_value = _t_test([0.05])
        assert t_stat == 0.0
        assert p_value == 1.0

    def test_t_test_empty(self):
        t_stat, p_value = _t_test([])
        assert t_stat == 0.0
        assert p_value == 1.0

    def test_t_test_zero_stdev(self):
        """Identical returns → near-zero stdev → guard returns t=0, p=1.
        The epsilon guard (std < 1e-15) catches floating-point noise."""
        # All identical floats: stdev ≈ 8.5e-18 (< 1e-15 guard threshold)
        t_stat, p_value = _t_test([0.05, 0.05, 0.05])
        assert t_stat == 0.0
        assert p_value == 1.0
        # Also works with exact zero
        t0, p0 = _t_test([0.0, 0.0, 0.0])
        assert t0 == 0.0
        assert p0 == 1.0

    def test_t_distribution_small_n(self):
        """Verify t-distribution p-value accuracy for small samples.
        For df=4 (n=5), critical t=2.7764 should give two-tailed p ≈ 0.05."""
        # df=4: t=2.7764 → p ≈ 0.050
        p = 2.0 * (1.0 - _t_cdf(2.7764, 4))
        assert abs(p - 0.05) < 0.001, f"df=4 p={p}, expected ~0.05"
        # df=9: t=2.2622 → p ≈ 0.050
        p = 2.0 * (1.0 - _t_cdf(2.2622, 9))
        assert abs(p - 0.05) < 0.001, f"df=9 p={p}, expected ~0.05"
        # df=29: t=2.0452 → p ≈ 0.050
        p = 2.0 * (1.0 - _t_cdf(2.0452, 29))
        assert abs(p - 0.05) < 0.001, f"df=29 p={p}, expected ~0.05"

    def test_beta_incomplete_reg_boundaries(self):
        """I_x(a,b) boundary conditions."""
        assert _beta_incomplete_reg(2.0, 0.5, 0.0) == 0.0
        assert _beta_incomplete_reg(2.0, 0.5, 1.0) == 1.0

    def test_sortino_positive_only(self):
        """All positive returns → no downside → Sortino = inf."""
        result = _sortino([0.01, 0.02, 0.03, 0.01], horizon=5)
        assert result == float("inf")

    def test_sortino_empty(self):
        assert _sortino([], horizon=5) == 0.0

    def test_sortino_mixed_returns(self):
        """Mixed returns → finite positive or negative Sortino."""
        returns = [0.05, -0.02, 0.03, -0.01, 0.04]
        result = _sortino(returns, horizon=5)
        assert math.isfinite(result)
        assert result > 0  # net positive returns

    def test_sortino_annualization(self):
        """Test that Sortino uses annualization factor √(252/h)."""
        returns = [0.05, -0.02, 0.03, -0.01]
        s5 = _sortino(returns, horizon=5)
        s20 = _sortino(returns, horizon=20)
        # Shorter horizon → higher annualization → larger absolute sortino
        assert abs(s5) > abs(s20)


# ============================================================================
# 5. compute_forward_returns
# ============================================================================

class TestComputeForwardReturns:
    """Test the core forward return computation engine."""

    @pytest.fixture
    def simple_series(self):
        """5-day price series with known values.
        Day 0: signal day      (open=99, close=100, high=101, low=98)
        Day 1: entry day        (open=100, close=102, high=103, low=99)
        Day 2:                  (open=101, close=104, high=105, low=100)
        Day 3:                  (open=103, close=106, high=107, low=102)
        Day 4:                  (open=105, close=108, high=109, low=104)
        """
        return _make_price_series([
            (99,  100, 101, 98),
            (100, 102, 103, 99),
            (101, 104, 105, 100),
            (103, 106, 107, 102),
            (105, 108, 109, 104),
        ], signal="MUA MẠNH")

    def test_basic_raw_return(self, simple_series):
        """Signal at Day 0 → entry at open[Day 1]=100.
        T+1: exit at close[Day 1]=102 → raw = 102/100 - 1 = 0.02
        T+3: exit at close[Day 3]=106 → raw = 106/100 - 1 = 0.06
        """
        results = compute_forward_returns(simple_series, horizons=[1, 3])
        # First signal (Day 0)
        fwd0 = results[0]
        assert fwd0.entry_price == 100.0
        assert abs(fwd0.raw_ret[1] - 0.02) < 1e-10
        assert abs(fwd0.raw_ret[3] - 0.06) < 1e-10

    def test_directional_return_bullish(self, simple_series):
        """Bullish signal (direction=+1) × positive raw → positive dir_ret."""
        results = compute_forward_returns(simple_series, horizons=[1])
        fwd0 = results[0]
        # dir_ret = raw × +1.0
        assert fwd0.dir_ret[1] == fwd0.raw_ret[1]

    def test_directional_return_bearish(self):
        """Bearish signal: dir_ret = raw × (-1). If price goes down (raw<0),
        dir_ret should be positive (correct prediction)."""
        series = _make_price_series([
            (100, 100, 101, 99),   # signal day: BÁN MẠNH
            (100,  96, 101, 95),   # entry: open=100, close=96 → raw = -0.04
            (96,   93, 97,  92),
        ], signal="BÁN MẠNH")
        results = compute_forward_returns(series, horizons=[1])
        fwd0 = results[0]
        raw = fwd0.raw_ret[1]
        assert raw < 0, "Price should have gone down"
        assert fwd0.dir_ret[1] > 0, "Bearish signal + price-down → positive dir_ret"
        assert abs(fwd0.dir_ret[1] - (-raw)) < 1e-10

    def test_directional_return_neutral_is_none(self):
        """Neutral signal → direction=0 → dir_ret should be None."""
        series = _make_price_series([
            (99, 100, 101, 98),
            (100, 102, 103, 99),
        ], signal="TRUNG LẬP")
        results = compute_forward_returns(series, horizons=[1])
        assert results[0].dir_ret[1] is None

    def test_mdd_calculation(self, simple_series):
        """MDD for T+3 from Day 0: entry=open[1]=100,
        lows in [Day 1..Day 3] = [99, 100, 102]
        min_low = 99 → MDD = 99/100 - 1 = -0.01
        """
        results = compute_forward_returns(simple_series, horizons=[3])
        fwd0 = results[0]
        expected_mdd = 99.0 / 100.0 - 1.0  # -0.01
        assert abs(fwd0.mdd[3] - expected_mdd) < 1e-10

    def test_insufficient_data_returns_empty(self):
        """n < 2 → no forward records."""
        single = [_make_signal_record()]
        results = compute_forward_returns(single, horizons=[1])
        assert results == []

    def test_empty_data_returns_empty(self):
        results = compute_forward_returns([], horizons=[1])
        assert results == []

    def test_horizon_exceeds_data(self, simple_series):
        """Horizon larger than available data → None returns."""
        results = compute_forward_returns(simple_series, horizons=[100])
        for fwd in results:
            assert fwd.raw_ret[100] is None
            assert fwd.dir_ret[100] is None
            assert fwd.mdd[100] is None

    def test_zero_entry_price_skipped(self):
        """If open_price[T+1] is 0, that record should be skipped."""
        series = _make_price_series([
            (99,  100, 101, 98),
            (0,   102, 103, 99),  # open=0 → skip
            (101, 104, 105, 100),
        ], signal="MUA")
        results = compute_forward_returns(series, horizons=[1])
        # Day 0 signal: entry at Day 1 open=0 → skipped
        # Day 1 signal: entry at Day 2 open=101 → valid
        assert len(results) == 1
        assert results[0].entry_price == 101.0

    def test_multiple_signals_in_series(self, simple_series):
        """Each signal day (except last) should produce a ForwardRecord."""
        results = compute_forward_returns(simple_series, horizons=[1])
        # 5 records → 4 forward records (last signal has no T+1)
        assert len(results) == 4

    def test_entry_date_is_next_day(self, simple_series):
        """entry_date should be the scan_date of the T+1 bar."""
        results = compute_forward_returns(simple_series, horizons=[1])
        assert results[0].entry_date == "2025-01-02"
        assert results[1].entry_date == "2025-01-03"


# ============================================================================
# 6. compute_metrics
# ============================================================================

class TestComputeMetrics:
    """Test the metrics engine."""

    def test_known_returns(self):
        """Verify basic metrics with known data."""
        returns = [0.10, -0.05, 0.08, -0.02, 0.06]
        m = compute_metrics(returns, horizon=5)

        assert m["count"] == 5
        expected_mean = sum(returns) / 5
        assert abs(m["mean"] - expected_mean) < 1e-10
        # Median of sorted [-0.05, -0.02, 0.06, 0.08, 0.10] = 0.06
        assert abs(m["median"] - 0.06) < 1e-10
        # Win rate: 3 wins out of 5
        assert abs(m["win_rate"] - 0.6) < 1e-10

    def test_empty_returns(self):
        """Empty returns → zero/default metrics."""
        m = compute_metrics([], horizon=5)
        assert m["count"] == 0
        assert m["mean"] == 0.0
        assert m["sharpe"] == 0.0
        assert m["p_value"] == 1.0

    def test_single_return(self):
        m = compute_metrics([0.05], horizon=5)
        assert m["count"] == 1
        assert m["stdev"] == 0.0
        assert m["sharpe"] == 0.0  # stdev=0 → sharpe=0

    def test_all_wins(self):
        returns = [0.01, 0.02, 0.03, 0.04]
        m = compute_metrics(returns, horizon=5)
        assert m["win_rate"] == 1.0
        assert m["avg_loss"] == 0.0
        assert m["profit_factor"] == float("inf")

    def test_all_losses(self):
        returns = [-0.01, -0.02, -0.03]
        m = compute_metrics(returns, horizon=5)
        assert m["win_rate"] == 0.0
        assert m["avg_win"] == 0.0
        assert m["profit_factor"] == 0.0

    def test_sharpe_annualization(self):
        """Sharpe = (mean/std) × √(252/h). Shorter horizon → higher ann."""
        returns = [0.01, -0.005, 0.02, -0.01, 0.015, -0.003, 0.008, -0.002,
                   0.012, -0.007, 0.018, -0.004, 0.009, -0.006, 0.011]
        m5  = compute_metrics(returns, horizon=5)
        m20 = compute_metrics(returns, horizon=20)
        # Same raw data → same mean/std → h=5 gets higher annualized
        if m5["stdev"] > 0:
            assert abs(m5["sharpe"]) > abs(m20["sharpe"])

    def test_mdd_metrics(self):
        """Verify MDD-related metrics with known MDDs."""
        returns = [0.05, -0.02, 0.03]
        mdds = [-0.03, -0.08, -0.01]
        m = compute_metrics(returns, mdds=mdds, horizon=5)

        expected_avg_mdd = sum(mdds) / len(mdds)
        assert abs(m["avg_mdd"] - expected_avg_mdd) < 1e-10
        assert m["worst_mdd"] == -0.08
        # One MDD < -0.05 out of 3
        assert abs(m["pct_mdd_over_5"] - 1 / 3) < 1e-10

    def test_calmar_ratio(self):
        """Calmar = annualized_return / |worst_mdd|."""
        returns = [0.02, 0.03, 0.01]
        mdds = [-0.05, -0.10, -0.02]
        m = compute_metrics(returns, mdds=mdds, horizon=5)
        mean = sum(returns) / len(returns)
        ann_ret = mean * (252 / 5)
        expected_calmar = ann_ret / abs(-0.10)
        assert abs(m["calmar"] - expected_calmar) < 1e-10

    def test_win_threshold(self):
        """Custom win_threshold changes win/loss classification."""
        returns = [0.01, 0.02, 0.03, 0.04, 0.05]
        # With threshold=0: all wins
        m0 = compute_metrics(returns, horizon=5, win_threshold=0.0)
        assert m0["win_rate"] == 1.0
        # With threshold=0.03: only 0.03, 0.04, 0.05 are wins
        m3 = compute_metrics(returns, horizon=5, win_threshold=0.03)
        assert abs(m3["win_rate"] - 0.6) < 1e-10

    def test_expectancy(self):
        """expectancy = win_rate × avg_win - (1 - win_rate) × |avg_loss|."""
        returns = [0.10, -0.05, 0.08, -0.02]
        m = compute_metrics(returns, horizon=5)
        expected = m["win_rate"] * m["avg_win"] - (1 - m["win_rate"]) * abs(m["avg_loss"])
        assert abs(m["expectancy"] - expected) < 1e-10

    def test_profit_factor(self):
        """profit_factor = sum(wins) / |sum(losses)|."""
        returns = [0.10, -0.04, 0.06]
        m = compute_metrics(returns, horizon=5)
        expected_pf = (0.10 + 0.06) / abs(-0.04)
        assert abs(m["profit_factor"] - expected_pf) < 1e-10

    def test_median_even_count(self):
        """Even number of returns → median = avg of two middle values."""
        returns = [0.01, 0.02, 0.03, 0.04]
        m = compute_metrics(returns, horizon=5)
        assert abs(m["median"] - 0.025) < 1e-10

    def test_median_odd_count(self):
        returns = [0.01, 0.02, 0.03]
        m = compute_metrics(returns, horizon=5)
        assert abs(m["median"] - 0.02) < 1e-10


# ============================================================================
# 7. Layer Functions
# ============================================================================

@pytest.fixture
def sample_forward_records():
    """Build a set of ForwardRecords across multiple signals for layer tests."""
    all_records = []

    for sig in ["MUA MẠNH", "BÁN MẠNH", "TRUNG LẬP"]:
        direction = signal_direction(sig)
        for i in range(20):
            base = _make_signal_record(
                signal=sig,
                scan_date=f"2025-01-{i+1:02d}",
                market_state="UPTREND" if i < 10 else "DOWNTREND",
                p_bullish=0.2 + (i / 25),  # 0.2..0.96
            )
            fwd = ForwardRecord(
                base=base,
                entry_price=100.0,
                entry_date=f"2025-01-{i+2:02d}",
            )
            # Simulate returns: bullish signals tend positive, bearish negative
            raw_val = 0.02 + (i * 0.001) if sig in BULLISH_SIGNALS else (
                -0.02 - (i * 0.001) if sig in BEARISH_SIGNALS else 0.001 * (i - 10)
            )
            for h in [1, 5, 10]:
                fwd.raw_ret[h] = raw_val * (h / 5)
                fwd.dir_ret[h] = (
                    raw_val * direction * (h / 5)
                    if direction != 0.0 else None
                )
                fwd.mdd[h] = -abs(raw_val * 0.5 * (h / 5))

            all_records.append(fwd)

    return all_records


class TestLayerFunctions:
    """Test Layer 1-5 analysis functions."""

    # -- Layer 1 --

    def test_layer1_returns_all_signals(self, sample_forward_records):
        results = layer1_signal_returns(sample_forward_records, horizons=[1, 5])
        for sig in SIGNAL_ORDER:
            assert sig in results

    def test_layer1_structure(self, sample_forward_records):
        """Each signal has 'raw' and 'dir' sub-dicts keyed by horizon."""
        results = layer1_signal_returns(sample_forward_records, horizons=[5])
        for sig in ["MUA MẠNH", "BÁN MẠNH"]:
            assert "raw" in results[sig]
            assert "dir" in results[sig]
            assert "5d" in results[sig]["raw"]
            assert "5d" in results[sig]["dir"]

    def test_layer1_neutral_dir_empty(self, sample_forward_records):
        """Neutral signal should have empty dir metrics (count=0)."""
        results = layer1_signal_returns(sample_forward_records, horizons=[5])
        dir_m = results["TRUNG LẬP"]["dir"]["5d"]
        assert dir_m["count"] == 0

    def test_layer1_bullish_raw_metrics(self, sample_forward_records):
        results = layer1_signal_returns(sample_forward_records, horizons=[5])
        raw_m = results["MUA MẠNH"]["raw"]["5d"]
        assert raw_m["count"] == 20
        assert raw_m["mean"] > 0  # bullish returns should be positive

    def test_layer1_bearish_dir_metrics(self, sample_forward_records):
        """Bearish signal: dir_ret = raw × (-1). Since raw is negative,
        dir should be positive (correct prediction)."""
        results = layer1_signal_returns(sample_forward_records, horizons=[5])
        dir_m = results["BÁN MẠNH"]["dir"]["5d"]
        assert dir_m["count"] == 20
        assert dir_m["mean"] > 0  # direction-adjusted: correct prediction → positive

    # -- Layer 2 --

    def test_layer2_returns_regimes(self, sample_forward_records):
        results, regimes = layer2_regime_analysis(
            sample_forward_records, horizon=5
        )
        assert "UPTREND" in regimes
        assert "DOWNTREND" in regimes

    def test_layer2_structure(self, sample_forward_records):
        results, regimes = layer2_regime_analysis(
            sample_forward_records, horizon=5
        )
        for sig in SIGNAL_ORDER:
            assert sig in results
            for r in regimes:
                assert r in results[sig]

    # -- Layer 3 --

    def test_layer3_p_bullish_bins(self, sample_forward_records):
        results = layer3_confidence_analysis(
            sample_forward_records, horizon=5
        )
        for sig in SIGNAL_ORDER:
            assert sig in results
            for bin_name in P_BULLISH_BINS:
                assert bin_name in results[sig]

    def test_layer3_bin_coverage(self, sample_forward_records):
        """With p_bullish ranging 0.2..0.96, all bins should get data
        for non-neutral signals."""
        results = layer3_confidence_analysis(
            sample_forward_records, horizon=5
        )
        total_count = 0
        bins_with_data = 0
        for bin_name in P_BULLISH_BINS:
            m = results["MUA MẠNH"][bin_name]
            count = m.get("count", 0)
            total_count += count
            if count > 0:
                bins_with_data += 1
        # With p_bullish 0.2..0.96 spanning all 3 bins, at least 2 bins
        # must have data, and total count must match input records
        assert bins_with_data >= 2, (
            f"Expected at least 2 bins with data, got {bins_with_data}"
        )
        assert total_count == 20, (
            f"Total bin count {total_count} should equal 20 MUA MẠNH records"
        )

    # -- Layer 4 --

    def test_layer4_pass_through(self, sample_forward_records):
        """Layer 4 should pass through raw metrics from Layer 1."""
        l1 = layer1_signal_returns(sample_forward_records, horizons=[5])
        l4 = layer4_risk_metrics(l1, horizons=[5])

        for sig in SIGNAL_ORDER:
            raw_m = l1.get(sig, {}).get("raw", {}).get("5d", {})
            l4_m = l4[sig].get("5d", {})
            if raw_m.get("count", 0) > 0:
                assert l4_m["count"] == raw_m["count"]
                assert abs(l4_m["avg_mdd"] - raw_m["avg_mdd"]) < 1e-10
                assert abs(l4_m["worst_mdd"] - raw_m["worst_mdd"]) < 1e-10

    # -- Layer 5 --

    def test_layer5_sorted_by_dir_sharpe(self, sample_forward_records):
        l1 = layer1_signal_returns(sample_forward_records, horizons=[5])
        rows = layer5_action_map(l1, primary_horizon=5)
        # Verify descending dir_sharpe order
        sharpes = [r["dir_sharpe"] for r in rows]
        for i in range(len(sharpes) - 1):
            assert sharpes[i] >= sharpes[i + 1]

    def test_layer5_no_short_when_disabled(self, sample_forward_records):
        l1 = layer1_signal_returns(sample_forward_records, horizons=[5])
        rows = layer5_action_map(l1, primary_horizon=5, allow_short=False)
        for r in rows:
            assert r["action"] != "SHORT", "SHORT should be EXIT_FULL when allow_short=False"

    def test_layer5_short_when_enabled(self, sample_forward_records):
        l1 = layer1_signal_returns(sample_forward_records, horizons=[5])
        rows = layer5_action_map(l1, primary_horizon=5, allow_short=True)
        ban_manh = [r for r in rows if r["signal"] == "BÁN MẠNH"]
        assert len(ban_manh) == 1
        assert ban_manh[0]["action"] == "SHORT"

    def test_layer5_all_signals_present(self, sample_forward_records):
        l1 = layer1_signal_returns(sample_forward_records, horizons=[5])
        rows = layer5_action_map(l1, primary_horizon=5)
        signals_in_rows = {r["signal"] for r in rows}
        for sig in SIGNAL_ORDER:
            assert sig in signals_in_rows

    def test_layer5_direction_categories(self, sample_forward_records):
        l1 = layer1_signal_returns(sample_forward_records, horizons=[5])
        rows = layer5_action_map(l1, primary_horizon=5)
        for r in rows:
            sig = r["signal"]
            if sig in BULLISH_SIGNALS:
                assert r["direction_cat"] == "BULLISH"
            elif sig in BEARISH_SIGNALS:
                assert r["direction_cat"] == "BEARISH"
            else:
                assert r["direction_cat"] == "NEUTRAL"


# ============================================================================
# 8. Export Functions
# ============================================================================

class TestExportFunctions:
    """Test CSV and Markdown export."""

    @pytest.fixture
    def export_data(self, sample_forward_records):
        """Pre-compute all layers for export tests."""
        horizons = [1, 5]
        l1 = layer1_signal_returns(sample_forward_records, horizons)
        l2, regimes = layer2_regime_analysis(sample_forward_records, 5)
        l3 = layer3_confidence_analysis(sample_forward_records, 5)
        l4 = layer4_risk_metrics(l1, horizons)
        l5 = layer5_action_map(l1, 5)
        return {
            "l1": l1, "l2": l2, "l3": l3, "l4": l4, "l5": l5,
            "regimes": regimes, "horizons": horizons,
        }

    def test_export_csv_creates_file(self, export_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_output.csv"
            export_csv(export_data["l1"], export_data["l5"],
                       export_data["horizons"], path)
            assert path.exists()

    def test_export_csv_header(self, export_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_output.csv"
            export_csv(export_data["l1"], export_data["l5"],
                       export_data["horizons"], path)
            with open(path, "r", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                header = next(reader)
            assert "Signal" in header
            assert "Direction" in header
            assert "Horizon" in header
            assert "Raw_N" in header
            assert "Dir_Sharpe(ann)" in header

    def test_export_csv_data_rows(self, export_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_output.csv"
            export_csv(export_data["l1"], export_data["l5"],
                       export_data["horizons"], path)
            with open(path, "r", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                rows = list(reader)
            # At least header + some data rows
            assert len(rows) > 1

    def test_export_markdown_creates_file(self, export_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_output.md"
            export_markdown(
                export_data["l1"], export_data["l2"], export_data["l3"],
                export_data["l4"], export_data["l5"],
                export_data["regimes"], export_data["horizons"], 5,
                path, ("2025-01-01", "2025-01-20"), False,
            )
            assert path.exists()

    def test_export_markdown_sections(self, export_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_output.md"
            export_markdown(
                export_data["l1"], export_data["l2"], export_data["l3"],
                export_data["l4"], export_data["l5"],
                export_data["regimes"], export_data["horizons"], 5,
                path, ("2025-01-01", "2025-01-20"), False,
            )
            content = path.read_text(encoding="utf-8")
            assert "## 1." in content
            assert "## 2." in content
            assert "## 3." in content
            assert "## 4." in content
            assert "## 5." in content
            assert "Signal Performance Report" in content

    def test_export_markdown_allow_short_flag(self, export_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_output.md"
            export_markdown(
                export_data["l1"], export_data["l2"], export_data["l3"],
                export_data["l4"], export_data["l5"],
                export_data["regimes"], export_data["horizons"], 5,
                path, ("2025-01-01", "2025-01-20"), True,
            )
            content = path.read_text(encoding="utf-8")
            assert "allowed" in content


# ============================================================================
# 9. Edge Cases & Regression
# ============================================================================

class TestEdgeCases:
    """Additional edge cases and regression tests."""

    def test_p_bullish_bins_cover_full_range(self):
        """Bins should cover [0.0, 1.0) with no gaps."""
        all_boundaries = sorted(
            [(lo, hi) for lo, hi in P_BULLISH_BINS.values()],
            key=lambda x: x[0],
        )
        assert all_boundaries[0][0] == 0.0
        assert all_boundaries[-1][1] > 1.0  # includes 1.0
        for i in range(len(all_boundaries) - 1):
            assert all_boundaries[i][1] == all_boundaries[i + 1][0], \
                f"Gap between {all_boundaries[i]} and {all_boundaries[i + 1]}"

    def test_gather_with_none_group_fn(self):
        """_gather should skip records where group_fn returns None."""
        series = _make_price_series([
            (99, 100, 101, 98),
            (100, 102, 103, 99),
            (101, 104, 105, 100),
        ], signal="MUA MẠNH")
        fwds = compute_forward_returns(series, horizons=[1])

        # group_fn returns None → skip all
        result = _gather(fwds, [1], lambda f: None, ret_field="raw")
        assert len(result) == 0

    def test_gather_groups_correctly(self):
        """_gather should group by the return of group_fn."""
        series = _make_price_series([
            (99, 100, 101, 98),
            (100, 102, 103, 99),
            (101, 104, 105, 100),
        ], signal="MUA MẠNH")
        fwds = compute_forward_returns(series, horizons=[1])

        result = _gather(fwds, [1], lambda f: f.base.signal, ret_field="raw")
        assert "MUA MẠNH" in result
        assert len(result["MUA MẠNH"][1][0]) == len(fwds)

    def test_compute_metrics_with_none_mdds(self):
        """MDDs list with None values should be filtered."""
        returns = [0.01, 0.02, 0.03]
        mdds = [None, -0.05, None]
        m = compute_metrics(returns, mdds=mdds, horizon=5)
        assert m["avg_mdd"] == -0.05
        assert m["worst_mdd"] == -0.05

    def test_forward_returns_multiple_horizons(self):
        """All requested horizons should be computed for each record."""
        series = _make_price_series([
            (99,  100, 101, 98),
            (100, 102, 103, 99),
            (101, 104, 105, 100),
            (103, 106, 107, 102),
            (105, 108, 109, 104),
            (107, 110, 111, 106),
        ], signal="MUA")
        horizons = [1, 3, 5]
        results = compute_forward_returns(series, horizons=horizons)
        for fwd in results:
            for h in horizons:
                assert h in fwd.raw_ret

    def test_action_map_no_short_converts_correctly(self):
        """BÁN MẠNH with allow_short=False should be EXIT_FULL."""
        simple = _make_price_series([
            (99, 100, 101, 98),
            (100, 102, 103, 99),
        ], signal="BÁN MẠNH")
        fwds = compute_forward_returns(simple, horizons=[1])
        l1 = layer1_signal_returns(fwds, horizons=[1])
        rows = layer5_action_map(l1, primary_horizon=1, allow_short=False)
        ban_manh = [r for r in rows if r["signal"] == "BÁN MẠNH"]
        assert ban_manh[0]["action"] == "EXIT_FULL"

    def test_sortino_all_negative_returns(self):
        """All negative returns: mean < 0, finite sortino."""
        returns = [-0.01, -0.02, -0.03, -0.04]
        result = _sortino(returns, horizon=5)
        assert math.isfinite(result)
        assert result < 0

    def test_metrics_risk_adj_return(self):
        """risk_adj_return = mean / |avg_mdd|."""
        returns = [0.05, 0.03, 0.01]
        mdds = [-0.02, -0.04, -0.03]
        m = compute_metrics(returns, mdds=mdds, horizon=5)
        mean = sum(returns) / len(returns)
        avg_mdd = sum(mdds) / len(mdds)
        expected = mean / abs(avg_mdd)
        assert abs(m["risk_adj_return"] - expected) < 1e-10

    def test_zero_worst_mdd_calmar_zero(self):
        """If worst_mdd = 0, calmar should be 0 (no division by zero)."""
        returns = [0.01, 0.02]
        mdds = [0.0, 0.0]
        m = compute_metrics(returns, mdds=mdds, horizon=5)
        assert m["calmar"] == 0.0

    def test_mdd_none_when_all_lows_invalid(self):
        """MDD should be None (not 0.0) when all low values are invalid."""
        series = _make_price_series([
            (99,  100, 101, 98),   # signal day
            (100, 102, 103, 0),    # entry day: low=0 (invalid)
            (101, 104, 105, 0),    # exit day: low=0 (invalid)
        ], signal="MUA MẠNH")
        results = compute_forward_returns(series, horizons=[2])
        fwd0 = results[0]
        assert fwd0.mdd[2] is None, (
            f"MDD should be None when all lows are invalid, got {fwd0.mdd[2]}"
        )
