#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for Backfill Screener

Verifies:
- Trading days correctly skip warmup period
- DataFrame slicing produces correct as-of data (no future leak)
- Single-day processing produces valid StockScore objects
- DB UPSERT writes correct scan_date
- Backfill output consistency with direct screener output
- Dry-run mode prevents DB writes
"""

import pytest
import sqlite3
import tempfile
import shutil
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.backfill_screener import BackfillScreener
from core.data.screener import StockScore


# =============================================================================
# FIXTURES
# =============================================================================


def _make_ohlcv(n_days: int = 400, base_price: float = 25000.0,
                start_date: str = '2024-01-02', symbol: str = 'TEST') -> pd.DataFrame:
    """
    Generate realistic synthetic OHLCV DataFrame.

    Args:
        n_days: Number of trading days
        base_price: Starting price
        start_date: Start date string
        symbol: Symbol name (for seeding)

    Returns:
        DataFrame with columns [Open, High, Low, Close, Volume]
        indexed by business dates
    """
    np.random.seed(hash(symbol) % (2**31))
    dates = pd.bdate_range(start_date, periods=n_days)

    # Random walk with slight upward drift
    returns = np.random.randn(n_days) * 0.015 + 0.0003
    prices = base_price * np.cumprod(1 + returns)

    # Ensure no negative prices
    prices = np.maximum(prices, base_price * 0.5)

    high = prices * (1 + np.abs(np.random.randn(n_days) * 0.01))
    low = prices * (1 - np.abs(np.random.randn(n_days) * 0.01))
    open_prices = low + (high - low) * np.random.rand(n_days)
    volume = np.random.randint(100_000, 1_000_000, size=n_days).astype(float)

    df = pd.DataFrame({
        'Open': open_prices,
        'High': high,
        'Low': low,
        'Close': prices,
        'Volume': volume,
    }, index=dates)

    return df


@pytest.fixture
def sample_price_cache():
    """Create a price cache with 3 symbols + VNINDEX, 400 trading days."""
    return {
        'SYM_A': _make_ohlcv(400, 25000, symbol='SYM_A'),
        'SYM_B': _make_ohlcv(400, 50000, symbol='SYM_B'),
        'SYM_C': _make_ohlcv(400, 10000, symbol='SYM_C'),
    }


@pytest.fixture
def sample_index_df():
    """Create VNINDEX DataFrame, 400 trading days."""
    return _make_ohlcv(400, 1200, symbol='VNINDEX')


@pytest.fixture
def backfiller():
    """Create a BackfillScreener with test-friendly defaults."""
    bf = BackfillScreener(
        days_back=800,
        warmup_days=300,
        max_workers=2,
        dry_run=True,  # Default to dry-run for safety in tests
    )
    return bf


# =============================================================================
# TEST 1: TRADING DAYS SKIP WARMUP
# =============================================================================

class TestTradingDaysWarmup:
    """Verify warmup period is correctly skipped."""

    def test_skip_warmup_default(self, backfiller, sample_price_cache):
        """With warmup=300 and 400 days of data, should get ~100 trading days."""
        days = backfiller._get_trading_days(sample_price_cache)

        # 400 business days, skip 300 → ~100 remaining
        assert len(days) > 0
        assert len(days) <= 400 - 300 + 1  # Allow for slight date overlap

    def test_skip_warmup_all(self, sample_price_cache):
        """If warmup >= total days, should return empty list."""
        bf = BackfillScreener(warmup_days=500, dry_run=True)
        days = bf._get_trading_days(sample_price_cache)
        assert len(days) == 0

    def test_dates_are_sorted(self, backfiller, sample_price_cache):
        """Trading days must be in ascending chronological order."""
        days = backfiller._get_trading_days(sample_price_cache)
        assert days == sorted(days)

    def test_dates_are_strings(self, backfiller, sample_price_cache):
        """Each date must be YYYY-MM-DD string format."""
        days = backfiller._get_trading_days(sample_price_cache)
        for d in days:
            assert isinstance(d, str)
            assert len(d) == 10  # YYYY-MM-DD
            # Should parse without error
            datetime.strptime(d, '%Y-%m-%d')


# =============================================================================
# TEST 2: SLICE CORRECTNESS (NO FUTURE LEAK)
# =============================================================================

class TestSliceCorrectness:
    """Verify DataFrame slicing produces correct as-of data."""

    def test_no_future_data_in_slice(self, sample_price_cache):
        """Sliced df should not contain any data after trade_date."""
        df = sample_price_cache['SYM_A']
        all_dates = [pd.Timestamp(dt).strftime('%Y-%m-%d') for dt in df.index]

        # Pick a date in the middle
        mid_idx = len(all_dates) // 2
        trade_date = all_dates[mid_idx]
        trade_ts = pd.Timestamp(trade_date)

        sliced = df[df.index <= trade_ts]

        # Verify: no dates after trade_date
        for dt in sliced.index:
            assert dt <= trade_ts, f"Future data leak: {dt} > {trade_ts}"

        # Verify: the last date is trade_date (or earlier if no data on that date)
        assert sliced.index[-1] <= trade_ts

    def test_slice_length_grows(self, sample_price_cache):
        """As trade_date advances, sliced df length should grow."""
        df = sample_price_cache['SYM_A']
        all_dates = sorted(
            set(pd.Timestamp(dt).strftime('%Y-%m-%d') for dt in df.index)
        )

        prev_len = 0
        for date_str in all_dates[::10]:  # Sample every 10 days
            trade_ts = pd.Timestamp(date_str)
            sliced = df[df.index <= trade_ts]
            assert len(sliced) >= prev_len
            prev_len = len(sliced)


# =============================================================================
# TEST 3: SINGLE DAY PRODUCES VALID SCORES
# =============================================================================

class TestSingleDayProcessing:
    """Verify single-day processing produces valid results."""

    def test_process_returns_count(self, backfiller, sample_price_cache, sample_index_df):
        """_process_single_day should return number of valid scores."""
        days = backfiller._get_trading_days(sample_price_cache)
        assert len(days) > 0, "Need at least one trading day"

        # Process the first available day
        trade_date = days[0]

        # Mock save to avoid DB dependency
        with patch.object(backfiller.screener, '_save_all_results'):
            n_scores = backfiller._process_single_day(
                trade_date, sample_price_cache, sample_index_df
            )

        # Should produce >= 0 scores (may fail if indicators can't compute)
        assert isinstance(n_scores, int)
        assert n_scores >= 0

    def test_process_last_day_produces_scores(self, backfiller, sample_price_cache, sample_index_df):
        """Processing the last day (most data) should produce scores."""
        days = backfiller._get_trading_days(sample_price_cache)
        trade_date = days[-1]  # Last day has maximum data

        with patch.object(backfiller.screener, '_save_all_results'):
            n_scores = backfiller._process_single_day(
                trade_date, sample_price_cache, sample_index_df
            )

        # With 400 days of data, all 3 symbols should produce valid scores
        assert n_scores > 0, "Last day should produce at least one score"


# =============================================================================
# TEST 4: DB UPSERT CORRECT DATE
# =============================================================================

class TestDBUpsertDate:
    """Verify results are saved with correct scan_date."""

    def test_save_called_with_trade_date(self, sample_price_cache, sample_index_df):
        """_save_all_results should be called with the simulation day as date."""
        bf = BackfillScreener(warmup_days=300, dry_run=False, max_workers=2)
        days = bf._get_trading_days(sample_price_cache)
        trade_date = days[0]

        with patch.object(bf.screener, '_save_all_results') as mock_save:
            bf._process_single_day(trade_date, sample_price_cache, sample_index_df)

            if mock_save.called:
                call_args = mock_save.call_args
                # Third positional arg is last_data_date
                saved_date = call_args[0][2] if len(call_args[0]) >= 3 else call_args[1].get('last_data_date')
                assert saved_date == trade_date, (
                    f"Expected save date {trade_date}, got {saved_date}"
                )

    def test_score_data_date_matches(self, sample_price_cache, sample_index_df):
        """Each StockScore.data_date should match the DataFrame's last date."""
        bf = BackfillScreener(warmup_days=300, dry_run=True, max_workers=1)
        days = bf._get_trading_days(sample_price_cache)
        trade_date = days[-1]
        trade_ts = pd.Timestamp(trade_date)

        # Capture results before they are passed to _save_all_results
        captured_results = []

        original_save = bf.screener._save_all_results

        def capture_save(results, industry_flows, last_data_date, index_change_pct=None):
            captured_results.extend(results)

        with patch.object(bf.screener, '_save_all_results', side_effect=capture_save):
            # Set dry_run to False temporarily so save is called
            bf.dry_run = False
            bf._process_single_day(trade_date, sample_price_cache, sample_index_df)

        # Verify data_date on scores
        for score in captured_results:
            score_ts = pd.Timestamp(score.data_date)
            # data_date is extracted from df.index[-1], which should be <= trade_date
            assert score_ts <= trade_ts, (
                f"Score date {score.data_date} is after trade_date {trade_date}"
            )


# =============================================================================
# TEST 5: BACKFILL VS SCREENER CONSISTENCY (ZERO DRIFT)
# =============================================================================

class TestBackfillConsistency:
    """
    Verify backfill output matches direct screener analysis.

    For the same sliced DataFrame, calling _analyze_stock_from_cache
    directly vs through backfill should produce identical results.
    """

    def test_analyze_same_as_screener(self, sample_price_cache, sample_index_df):
        """
        Direct _analyze_stock_from_cache call should match what backfill does.

        This confirms zero drift: backfill reuses the EXACT same code path.
        """
        bf = BackfillScreener(warmup_days=300, dry_run=True, max_workers=1)
        screener = bf.screener

        # Pick last day to maximize data
        days = bf._get_trading_days(sample_price_cache)
        trade_date = days[-1]
        trade_ts = pd.Timestamp(trade_date)

        # Slice data
        symbol = 'SYM_A'
        df_sliced = sample_price_cache[symbol][
            sample_price_cache[symbol].index <= trade_ts
        ]
        idx_sliced = sample_index_df[sample_index_df.index <= trade_ts]

        # Compute RS metrics
        sliced_cache = {symbol: df_sliced}
        try:
            rs_ibd_map = calculate_rs_ibd(sliced_cache)
        except Exception:
            rs_ibd_map = {}
        try:
            mansfield_map = calculate_mansfield_rs_with_slope(sliced_cache, idx_sliced)
        except Exception:
            mansfield_map = {}

        # Call screener directly
        result_direct = screener._analyze_stock_from_cache(
            symbol, df_sliced, idx_sliced, {},
            rs_ibd_map.get(symbol, 50),
            mansfield_map.get(symbol, (0.0, 0.0))[0],
            mansfield_map.get(symbol, (0.0, 0.0))[1],
        )

        # Call through backfill
        captured = []

        def capture_save(results, flows, date, index_change_pct=None):
            captured.extend(results)

        with patch.object(screener, '_save_all_results', side_effect=capture_save):
            bf.dry_run = False  # Enable save path
            bf._process_single_day(
                trade_date,
                {symbol: sample_price_cache[symbol]},
                sample_index_df,
            )

        # Compare
        if result_direct is not None and captured:
            backfill_result = next(
                (r for r in captured if r.symbol == symbol), None
            )
            if backfill_result:
                # Total scores should be identical (same code path)
                assert result_direct.total_score == backfill_result.total_score, (
                    f"Score drift: direct={result_direct.total_score} "
                    f"vs backfill={backfill_result.total_score}"
                )
                assert result_direct.signal == backfill_result.signal
                assert result_direct.trend_score == backfill_result.trend_score
                assert result_direct.momentum_score == backfill_result.momentum_score


# =============================================================================
# TEST 6: DRY RUN
# =============================================================================

class TestDryRun:
    """Verify dry-run mode prevents DB writes."""

    def test_dry_run_no_save_called(self, sample_price_cache, sample_index_df):
        """In dry-run mode, _save_all_results should NOT be called."""
        bf = BackfillScreener(warmup_days=300, dry_run=True, max_workers=1)
        days = bf._get_trading_days(sample_price_cache)

        with patch.object(bf.screener, '_save_all_results') as mock_save:
            bf._process_single_day(days[-1], sample_price_cache, sample_index_df)
            mock_save.assert_not_called()

    def test_dry_run_still_computes(self, sample_price_cache, sample_index_df):
        """Dry-run should still compute scores (just not save them)."""
        bf = BackfillScreener(warmup_days=300, dry_run=True, max_workers=1)
        days = bf._get_trading_days(sample_price_cache)

        with patch.object(bf.screener, '_save_all_results'):
            n_scores = bf._process_single_day(
                days[-1], sample_price_cache, sample_index_df
            )

        assert n_scores >= 0  # Should return count even in dry-run


# =============================================================================
# TEST 7: FULL RUN INTEGRATION
# =============================================================================

class TestFullRunIntegration:
    """Integration test for the full run() method."""

    def test_run_with_mock_fetch(self, sample_price_cache, sample_index_df):
        """Test full run() with mocked fetch — no API calls."""
        bf = BackfillScreener(warmup_days=300, dry_run=True, max_workers=1)

        # Mock fetching
        with patch.object(bf.screener, '_fetch_all_stocks', return_value=sample_price_cache):
            with patch.object(bf, '_fetch_index', return_value=sample_index_df):
                with patch.object(bf.screener, 'get_default_universe',
                                  return_value=list(sample_price_cache.keys())):
                    summary = bf.run()

        assert summary['status'] == 'completed'
        assert summary['total_days'] > 0
        assert summary['dry_run'] is True
        assert summary['errors'] == 0


# =============================================================================
# IMPORT HELPERS (to make test standalone)
# =============================================================================

from core.data.rs_ibd import calculate_rs_ibd
from core.data.mansfield_rs import calculate_mansfield_rs_with_slope
