#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for ObjectiveFunction bug fixes.

Verifies:
- Bug #1: Fold failures are logged with trial/fold diagnostics
- Bug #2: Date key type normalization (str, datetime, pd.Timestamp)
- Bug #3: Phase metric overrides applied even when metric_config=None
- Bug #4: get_baseline_metrics() uses CPCV folds
"""

import logging
import pytest
import numpy as np
import pandas as pd
from datetime import datetime
from unittest.mock import MagicMock, patch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from optimizer.objective import ObjectiveFunction, ObjectiveConfig


# =========================================================================
# Helpers
# =========================================================================

def _make_snapshots(dates, n_stocks=5):
    """Create minimal snapshot dicts for testing.
    
    Args:
        dates: List of date values (str, datetime, or pd.Timestamp)
        n_stocks: Number of stocks per date
    """
    snapshots = []
    for date in dates:
        for i in range(n_stocks):
            snapshots.append({
                'symbol': f'STOCK{i:02d}',
                'date': date,
                'close': 100.0 + i,
                'prev_close': 99.0 + i,
                'indicators': {
                    'rsi': 50.0,
                    'mfi': 50.0,
                    'adx': 25.0,
                    'plus_di': 20.0,
                    'minus_di': 15.0,
                    'atr_pct': 2.0,
                    'volume_ratio': 1.0,
                    'clv': 0.0,
                    'macd_histogram': 0.0,
                    'vwap': 100.0,
                    'relative_strength': 50.0,
                    'distance_to_resistance': 5.0,
                    'risk_reward': 2.0,
                    'market_regime': 'BULL',
                },
                'rs_ibd': 50,
                'mansfield_rs': 0.0,
                'mansfield_slope': 0.0,
            })
    return snapshots


def _make_forward_returns(dates_str, n_stocks=5, horizon=10):
    """Create forward returns DataFrame with string dates."""
    records = []
    np.random.seed(42)
    for date_str in dates_str:
        for i in range(n_stocks):
            ret = np.random.normal(0.02, 0.05)
            records.append({
                'symbol': f'STOCK{i:02d}',
                'date': pd.Timestamp(date_str),
                'forward_return_10d': ret,
                'max_drawdown_10d': -abs(ret) * 0.5,
                'hit_10d': 1 if ret > 0 else 0,
            })
    return pd.DataFrame(records)


# =========================================================================
# Bug #3: Phase Metric Overrides
# =========================================================================

class TestPhaseMetricOverrides:
    """Verify phase-specific metric weight overrides are applied."""

    def test_overrides_applied_when_metric_config_none(self):
        """Phase overrides must apply even when metric_config=None."""
        dates_str = [f'2024-01-{d:02d}' for d in range(1, 21)]
        snapshots = _make_snapshots(dates_str, n_stocks=5)
        fwd = _make_forward_returns(dates_str, n_stocks=5)

        # Mock SearchSpaceBuilder to return phase overrides
        mock_builder = MagicMock()
        mock_builder.optimizer_config = {
            'metrics': {
                'phase_overrides': {
                    'phase_b': {
                        'sharpe_ratio': 0.10,
                        'signal_precision': 0.50,
                    }
                }
            }
        }

        with patch('optimizer.objective.SearchSpaceBuilder', return_value=mock_builder), \
             patch('optimizer.objective.CPCVSplitter') as mock_cv:
            mock_cv.return_value.split.return_value = [
                (np.array([0, 1, 2]), np.array([3, 4]))
            ]
            obj = ObjectiveFunction(
                snapshots=snapshots,
                forward_returns=fwd,
                phase='phase_b',
                metric_config=None,  # <-- was causing overrides to be skipped
            )

        # The metric_calc should have overridden weights
        weights = obj.metric_calc.config.metric_weights
        assert weights['sharpe_ratio'] == 0.10, (
            f"Expected sharpe_ratio=0.10 from override, got {weights['sharpe_ratio']}"
        )
        assert weights['signal_precision'] == 0.50, (
            f"Expected signal_precision=0.50 from override, got {weights['signal_precision']}"
        )
        # Non-overridden weights should keep defaults
        assert weights['hit_rate'] == 0.20

    def test_overrides_applied_when_metric_config_provided(self):
        """Phase overrides must merge into an explicit MetricConfig."""
        from optimizer.metrics import MetricConfig

        dates_str = [f'2024-01-{d:02d}' for d in range(1, 21)]
        snapshots = _make_snapshots(dates_str, n_stocks=5)
        fwd = _make_forward_returns(dates_str, n_stocks=5)

        explicit_config = MetricConfig(
            metric_weights={
                'sharpe_ratio': 0.50,
                'hit_rate': 0.50,
            }
        )

        mock_builder = MagicMock()
        mock_builder.optimizer_config = {
            'metrics': {
                'phase_overrides': {
                    'phase_b': {
                        'sharpe_ratio': 0.20,
                    }
                }
            }
        }

        with patch('optimizer.objective.SearchSpaceBuilder', return_value=mock_builder), \
             patch('optimizer.objective.CPCVSplitter') as mock_cv:
            mock_cv.return_value.split.return_value = [
                (np.array([0, 1, 2]), np.array([3, 4]))
            ]
            obj = ObjectiveFunction(
                snapshots=snapshots,
                forward_returns=fwd,
                phase='phase_b',
                metric_config=explicit_config,
            )

        weights = obj.metric_calc.config.metric_weights
        # Override should replace sharpe
        assert weights['sharpe_ratio'] == 0.20
        # Explicit hit_rate should remain
        assert weights['hit_rate'] == 0.50

    def test_no_overrides_keeps_defaults(self):
        """When no phase overrides exist, default weights are preserved."""
        from optimizer.metrics import MetricConfig

        dates_str = [f'2024-01-{d:02d}' for d in range(1, 21)]
        snapshots = _make_snapshots(dates_str, n_stocks=5)
        fwd = _make_forward_returns(dates_str, n_stocks=5)

        mock_builder = MagicMock()
        mock_builder.optimizer_config = {}  # No overrides at all

        with patch('optimizer.objective.SearchSpaceBuilder', return_value=mock_builder), \
             patch('optimizer.objective.CPCVSplitter') as mock_cv:
            mock_cv.return_value.split.return_value = [
                (np.array([0, 1, 2]), np.array([3, 4]))
            ]
            obj = ObjectiveFunction(
                snapshots=snapshots,
                forward_returns=fwd,
                phase='phase_a',
                metric_config=None,
            )

        # Should get MetricConfig defaults
        default_weights = MetricConfig().metric_weights
        assert obj.metric_calc.config.metric_weights == default_weights


# =========================================================================
# Bug #4: Baseline CPCV Consistency
# =========================================================================

class TestBaselineCPCV:
    """Verify get_baseline_metrics() uses CPCV folds, not full dataset."""

    def test_baseline_uses_cpcv_folds(self):
        """get_baseline_metrics() must call compute() per fold, not once."""
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        obj.config = ObjectiveConfig()
        obj.snapshots = []
        obj.prior_config = {}

        # 3 folds
        fold_dates = [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-01-02'),
                      pd.Timestamp('2024-01-03')]
        obj._fold_test_date_sets = [{d} for d in fold_dates]

        n_symbols = 15
        fwd_records = []
        for d in fold_dates:
            for i in range(n_symbols):
                fwd_records.append({
                    'symbol': f'S{i:02d}', 'date': d,
                    'forward_return_10d': 0.01, 'max_drawdown_10d': -0.01,
                    'hit_10d': 1,
                })
        obj._fwd_subset = pd.DataFrame(fwd_records)

        # Mock metric calculator
        obj.metric_calc = MagicMock()
        obj.metric_calc.compute.return_value = {
            'sharpe_ratio': 1.0, 'hit_rate': 0.6,
        }
        obj.metric_calc.compute_composite.return_value = 0.7

        # Mock ScoringEngine
        scored_records = []
        for d in fold_dates:
            for i in range(n_symbols):
                scored_records.append({
                    'symbol': f'S{i:02d}', 'date': d.strftime('%Y-%m-%d'),
                    'total_score': 50.0,
                })
        scored_df = pd.DataFrame(scored_records)
        mock_engine = MagicMock()
        mock_engine.batch_score_from_snapshots.return_value = scored_df

        with patch('optimizer.objective.ScoringEngine', return_value=mock_engine):
            result = obj.get_baseline_metrics()

        # compute() should be called 3 times (once per fold), NOT once
        assert obj.metric_calc.compute.call_count == 3, (
            f"Expected 3 calls (per fold), got {obj.metric_calc.compute.call_count}"
        )

        # Result should contain composite
        assert 'composite' in result
        assert result['composite'] == 0.7

    def test_baseline_empty_scored_returns_empty(self):
        """When scoring returns empty, baseline should return empty metrics."""
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        obj.config = ObjectiveConfig()
        obj.snapshots = []
        obj.prior_config = {}
        obj._fold_test_date_sets = []

        obj.metric_calc = MagicMock()
        obj.metric_calc._empty_metrics.return_value = {
            'sharpe_ratio': 0.0, 'hit_rate': 0.5,
        }

        mock_engine = MagicMock()
        mock_engine.batch_score_from_snapshots.return_value = pd.DataFrame()

        with patch('optimizer.objective.ScoringEngine', return_value=mock_engine):
            result = obj.get_baseline_metrics()

        assert result['composite'] == 0.0
        assert 'sharpe_ratio' in result


# =========================================================================
# Bug #2: Date Key Type Normalization
# =========================================================================

class TestDateKeyNormalization:
    """Verify _index_by_date normalizes all date types to 'YYYY-MM-DD' strings."""

    def test_string_dates(self):
        """String date keys should work directly."""
        dates = ['2024-01-15', '2024-01-16', '2024-01-17']
        snapshots = _make_snapshots(dates)
        
        # Call _index_by_date directly (via class method)
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        by_date = obj._index_by_date(snapshots)
        
        assert '2024-01-15' in by_date
        assert '2024-01-16' in by_date
        assert '2024-01-17' in by_date
        assert len(by_date) == 3

    def test_datetime_dates(self):
        """datetime objects should be normalized to string keys."""
        dates = [
            datetime(2024, 1, 15),
            datetime(2024, 1, 16),
            datetime(2024, 1, 17),
        ]
        snapshots = _make_snapshots(dates)
        
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        by_date = obj._index_by_date(snapshots)
        
        # Keys must be strings, not datetime objects
        assert '2024-01-15' in by_date
        assert '2024-01-16' in by_date
        assert '2024-01-17' in by_date
        assert datetime(2024, 1, 15) not in by_date

    def test_timestamp_dates(self):
        """pd.Timestamp dates should be normalized to string keys."""
        dates = [
            pd.Timestamp('2024-01-15'),
            pd.Timestamp('2024-01-16'),
            pd.Timestamp('2024-01-17'),
        ]
        snapshots = _make_snapshots(dates)
        
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        by_date = obj._index_by_date(snapshots)
        
        assert '2024-01-15' in by_date
        assert '2024-01-16' in by_date
        assert all(isinstance(k, str) for k in by_date.keys())

    def test_mixed_date_types_grouped_correctly(self):
        """Same date as str/datetime/Timestamp should be grouped under one key."""
        snapshots = [
            {'symbol': 'A', 'date': '2024-01-15', 'close': 100, 'prev_close': 99,
             'indicators': {}, 'rs_ibd': 50, 'mansfield_rs': 0, 'mansfield_slope': 0},
            {'symbol': 'B', 'date': datetime(2024, 1, 15), 'close': 101, 'prev_close': 100,
             'indicators': {}, 'rs_ibd': 50, 'mansfield_rs': 0, 'mansfield_slope': 0},
            {'symbol': 'C', 'date': pd.Timestamp('2024-01-15'), 'close': 102, 'prev_close': 101,
             'indicators': {}, 'rs_ibd': 50, 'mansfield_rs': 0, 'mansfield_slope': 0},
        ]
        
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        by_date = obj._index_by_date(snapshots)
        
        # All three should be under the same key
        assert len(by_date) == 1
        assert '2024-01-15' in by_date
        assert len(by_date['2024-01-15']) == 3

    def test_numpy_datetime64(self):
        """np.datetime64 should also be normalized."""
        dates = [np.datetime64('2024-01-15'), np.datetime64('2024-01-16')]
        snapshots = _make_snapshots(dates, n_stocks=2)
        
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        by_date = obj._index_by_date(snapshots)
        
        assert '2024-01-15' in by_date
        assert '2024-01-16' in by_date


# =========================================================================
# Bug #1: Fold Failure Logging
# =========================================================================

class TestFoldFailureLogging:
    """Verify that scoring/metric failures are logged with diagnostic info."""

    def test_batch_scoring_failure_logs_warning(self, caplog):
        """When batch scoring fails, a WARNING should be logged."""
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        obj.config = ObjectiveConfig()
        obj.snapshots = []
        obj.prior_config = {}
        obj.prior_params = {}
        
        # Mock search space
        obj.search_space = MagicMock()
        obj.search_space.sample.return_value = {'w_trend': 0.3}
        obj.search_space.to_config.return_value = {}
        
        # Mock trial
        trial = MagicMock()
        trial.number = 42
        
        # Mock ScoringEngine to raise on batch_score
        mock_engine = MagicMock()
        mock_engine.batch_score_from_snapshots.side_effect = RuntimeError(
            "engine init failed"
        )
        
        with patch('optimizer.objective.ScoringEngine', return_value=mock_engine):
            with caplog.at_level(logging.WARNING, logger='optimizer.objective'):
                result = obj(trial)
        
        # Should return -inf
        assert result == float('-inf')
        
        # Should log warning with trial number
        assert any('Trial 42' in msg for msg in caplog.messages)
        
        # Should set user attributes on trial
        trial.set_user_attr.assert_any_call('all_folds_failed', True)

    def test_all_folds_metrics_fail_logs_warning(self, caplog):
        """When ALL folds fail metric computation, a WARNING should be logged."""
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        obj.config = ObjectiveConfig()
        obj.snapshots = []
        obj.prior_config = {}
        obj.prior_params = {}
        
        # Pre-computed fold date sets (3 folds), each with one date
        fold_dates = [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-01-02'),
                      pd.Timestamp('2024-01-03')]
        obj._fold_test_date_sets = [{d} for d in fold_dates]
        
        # Forward returns: 15 symbols × 3 dates = 45 rows (15 per fold > threshold 10)
        n_symbols = 15
        fwd_records = []
        for d in fold_dates:
            for i in range(n_symbols):
                fwd_records.append({
                    'symbol': f'S{i:02d}', 'date': d,
                    'forward_return_10d': 0.01, 'max_drawdown_10d': -0.01, 'hit_10d': 1,
                })
        obj._fwd_subset = pd.DataFrame(fwd_records)
        
        # Mock search space
        obj.search_space = MagicMock()
        obj.search_space.sample.return_value = {}
        obj.search_space.to_config.return_value = {}
        
        # Mock metric calculator to always raise
        obj.metric_calc = MagicMock()
        obj.metric_calc.compute.side_effect = ZeroDivisionError("division by zero")
        
        # Mock trial
        trial = MagicMock()
        trial.number = 42
        
        # Mock ScoringEngine to return scored data matching fold dates
        scored_records = []
        for d in fold_dates:
            for i in range(n_symbols):
                scored_records.append({
                    'symbol': f'S{i:02d}', 'date': d.strftime('%Y-%m-%d'),
                    'total_score': 50.0, 'trend_score': 50.0,
                    'momentum_score': 50.0, 'volume_score': 50.0,
                    'volatility_score': 50.0, 'signal': 'NEUTRAL',
                    'p_bullish': 0.33, 'p_neutral': 0.34, 'p_bearish': 0.33,
                    'signal_confidence': 0.5, 'leader_status': 'NEUTRAL',
                    'leadership_score': 50.0, 'entry_zone_score': 50.0,
                })
        scored_df = pd.DataFrame(scored_records)
        mock_engine = MagicMock()
        mock_engine.batch_score_from_snapshots.return_value = scored_df
        
        with patch('optimizer.objective.ScoringEngine', return_value=mock_engine):
            with caplog.at_level(logging.WARNING, logger='optimizer.objective'):
                result = obj(trial)
        
        # Should return -inf (all folds failed)
        assert result == float('-inf')
        
        # Should log warning
        assert any('Trial 42' in msg for msg in caplog.messages)
        
        # Should set user attributes
        trial.set_user_attr.assert_any_call('all_folds_failed', True)

    def test_partial_fold_failure_returns_valid_result(self, caplog):
        """When only SOME folds fail, should return valid result from successful folds."""
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        obj.config = ObjectiveConfig()
        obj.snapshots = []
        obj.prior_config = {}
        obj.prior_params = {}
        
        # 3 folds with different date sets
        fold_dates = [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-01-02'),
                      pd.Timestamp('2024-01-03')]
        obj._fold_test_date_sets = [{d} for d in fold_dates]
        
        n_symbols = 15
        fwd_records = []
        for d in fold_dates:
            for i in range(n_symbols):
                fwd_records.append({
                    'symbol': f'S{i:02d}', 'date': d,
                    'forward_return_10d': 0.01, 'max_drawdown_10d': -0.01, 'hit_10d': 1,
                })
        obj._fwd_subset = pd.DataFrame(fwd_records)
        
        # Mock search space
        obj.search_space = MagicMock()
        obj.search_space.sample.return_value = {}
        obj.search_space.to_config.return_value = {}
        
        # Mock metric calculator: first fold succeeds, second fails, third succeeds
        obj.metric_calc = MagicMock()
        obj.metric_calc.compute.side_effect = [
            {'sharpe': 1.0}, ValueError("missing column"), {'sharpe': 0.8}
        ]
        obj.metric_calc.compute_composite.side_effect = [0.5, 0.4]
        
        # Mock trial
        trial = MagicMock()
        trial.number = 7
        trial.should_prune.return_value = False
        
        # Mock ScoringEngine
        scored_records = []
        for d in fold_dates:
            for i in range(n_symbols):
                scored_records.append({
                    'symbol': f'S{i:02d}', 'date': d.strftime('%Y-%m-%d'),
                    'total_score': 50.0, 'trend_score': 50.0,
                    'momentum_score': 50.0, 'volume_score': 50.0,
                    'volatility_score': 50.0, 'signal': 'NEUTRAL',
                    'p_bullish': 0.33, 'p_neutral': 0.34, 'p_bearish': 0.33,
                    'signal_confidence': 0.5, 'leader_status': 'NEUTRAL',
                    'leadership_score': 50.0, 'entry_zone_score': 50.0,
                })
        scored_df = pd.DataFrame(scored_records)
        mock_engine = MagicMock()
        mock_engine.batch_score_from_snapshots.return_value = scored_df
        
        with patch('optimizer.objective.ScoringEngine', return_value=mock_engine):
            with caplog.at_level(logging.WARNING, logger='optimizer.objective'):
                result = obj(trial)
        
        # Should return valid result (median of successful folds)
        assert result > float('-inf')
        assert isinstance(result, float)
        
        # No WARNING logged (only DEBUG for individual fold failures)
        warning_msgs = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warning_msgs) == 0

    def test_fold_errors_stored_in_trial_attrs(self):
        """Fold error details should be stored as trial user attributes."""
        obj = ObjectiveFunction.__new__(ObjectiveFunction)
        obj.config = ObjectiveConfig()
        obj.snapshots = []
        obj.prior_config = {}
        obj.prior_params = {}
        
        fold_dates = [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-01-02')]
        obj._fold_test_date_sets = [{d} for d in fold_dates]
        
        n_symbols = 15
        fwd_records = []
        for d in fold_dates:
            for i in range(n_symbols):
                fwd_records.append({
                    'symbol': f'S{i:02d}', 'date': d,
                    'forward_return_10d': 0.01, 'max_drawdown_10d': -0.01, 'hit_10d': 1,
                })
        obj._fwd_subset = pd.DataFrame(fwd_records)
        
        obj.search_space = MagicMock()
        obj.search_space.sample.return_value = {}
        obj.search_space.to_config.return_value = {}
        
        obj.metric_calc = MagicMock()
        obj.metric_calc.compute.side_effect = RuntimeError("engine init failed")
        
        trial = MagicMock()
        trial.number = 99
        
        scored_records = []
        for d in fold_dates:
            for i in range(n_symbols):
                scored_records.append({
                    'symbol': f'S{i:02d}', 'date': d.strftime('%Y-%m-%d'),
                    'total_score': 50.0, 'trend_score': 50.0,
                    'momentum_score': 50.0, 'volume_score': 50.0,
                    'volatility_score': 50.0, 'signal': 'NEUTRAL',
                    'p_bullish': 0.33, 'p_neutral': 0.34, 'p_bearish': 0.33,
                    'signal_confidence': 0.5, 'leader_status': 'NEUTRAL',
                    'leadership_score': 50.0, 'entry_zone_score': 50.0,
                })
        scored_df = pd.DataFrame(scored_records)
        mock_engine = MagicMock()
        mock_engine.batch_score_from_snapshots.return_value = scored_df
        
        with patch('optimizer.objective.ScoringEngine', return_value=mock_engine):
            result = obj(trial)
        
        assert result == float('-inf')
        
        # Check user attrs contain error info
        call_args = {
            call[0][0]: call[0][1]
            for call in trial.set_user_attr.call_args_list
        }
        assert call_args['all_folds_failed'] is True
        assert 'RuntimeError' in call_args['fold_error_sample']
        assert 'engine init failed' in call_args['fold_error_sample']

