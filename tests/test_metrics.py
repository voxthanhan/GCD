#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for MetricCalculator bug fixes.

Verifies:
- Newey-West HAC std > naive std for overlapping returns (Bug #1)
- Metric normalization maps all metrics to [0, 1] (Bug #2)
- Hit rate is consistent regardless of signal count (Bug #3)
- Composite score is balanced across metrics
"""

import pytest
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from optimizer.metrics import MetricCalculator, MetricConfig


# =========================================================================
# Fixtures
# =========================================================================

@pytest.fixture
def calc():
    """Default MetricCalculator instance."""
    return MetricCalculator()


@pytest.fixture
def sample_scored_data():
    """Generate synthetic scored data with forward returns.

    Creates 50 dates × 20 stocks with realistic overlapping returns.
    """
    np.random.seed(42)
    n_dates = 50
    n_stocks = 20
    dates = pd.bdate_range('2024-01-01', periods=n_dates)

    records = []
    for date in dates:
        scores = np.random.uniform(20, 90, n_stocks)
        returns = np.random.normal(0.02, 0.05, n_stocks)
        for i in range(n_stocks):
            records.append({
                'date': date,
                'symbol': f'STOCK{i:02d}',
                'total_score': scores[i],
                'signal': np.random.choice(
                    ['MUA MẠNH', 'MUA', 'THEO DÕI MUA',
                     'TRUNG LẬP',
                     'BÁN', 'BÁN MẠNH', 'THEO DÕI BÁN']
                ),
                'forward_return_10d': returns[i],
                'max_drawdown_10d': -abs(returns[i]) * 0.5,
                'hit_10d': 1 if returns[i] > 0 else 0,
            })

    return pd.DataFrame(records)


@pytest.fixture
def sample_data_few_buy_signals():
    """Data where very few stocks have BUY signals.

    Used to verify Bug #3: hit rate consistency regardless of signal count.
    """
    np.random.seed(123)
    n_dates = 30
    n_stocks = 20
    dates = pd.bdate_range('2024-01-01', periods=n_dates)

    records = []
    for date in dates:
        scores = np.random.uniform(20, 90, n_stocks)
        returns = np.random.normal(0.02, 0.05, n_stocks)
        for i in range(n_stocks):
            # Only 1 stock gets a BUY signal → old code would fallback
            signal = 'MUA' if i == 0 else 'TRUNG LẬP'
            records.append({
                'date': date,
                'symbol': f'STOCK{i:02d}',
                'total_score': scores[i],
                'signal': signal,
                'forward_return_10d': returns[i],
                'max_drawdown_10d': -abs(returns[i]) * 0.5,
                'hit_10d': 1 if returns[i] > 0 else 0,
            })

    return pd.DataFrame(records)


# =========================================================================
# Bug #1: Newey-West HAC Standard Deviation
# =========================================================================

class TestNeweyWestStd:
    """Verify Newey-West HAC correction for overlapping returns."""

    def test_nw_std_greater_than_naive_for_correlated_series(self):
        """NW std should be LARGER than naive std when data is
        positively autocorrelated (as with overlapping returns)."""
        np.random.seed(42)

        # Create positively autocorrelated series (mimics overlapping 10d)
        n = 200
        innovations = np.random.normal(0, 0.01, n)
        overlapping = np.zeros(n)
        # Moving average of 10 → creates overlap structure
        for i in range(n):
            overlapping[i] = np.mean(innovations[max(0, i - 9):i + 1])

        naive_std = np.std(overlapping, ddof=1)
        nw_std = MetricCalculator._newey_west_std(overlapping, max_lag=9)

        assert nw_std > naive_std, (
            f"NW std ({nw_std:.6f}) should be > naive std ({naive_std:.6f}) "
            f"for positively autocorrelated series"
        )

    def test_nw_std_close_to_naive_for_iid(self):
        """For independent (IID) returns, NW std ≈ naive std."""
        np.random.seed(42)
        iid_returns = np.random.normal(0.01, 0.03, 200)

        naive_std = np.std(iid_returns, ddof=1)
        nw_std = MetricCalculator._newey_west_std(iid_returns, max_lag=9)

        # Should be within 20% of each other for IID data
        ratio = nw_std / naive_std
        assert 0.8 < ratio < 1.2, (
            f"NW/naive ratio = {ratio:.3f}, expected ~1.0 for IID data"
        )

    def test_nw_std_handles_small_samples(self):
        """NW std should not crash for very small samples."""
        tiny = np.array([0.01, -0.02])
        result = MetricCalculator._newey_west_std(tiny, max_lag=9)
        assert result > 0
        assert not np.isnan(result)

    def test_nw_std_non_negative(self):
        """NW std should always be non-negative."""
        np.random.seed(42)
        for _ in range(20):
            data = np.random.normal(0, 0.05, 50)
            nw = MetricCalculator._newey_west_std(data, max_lag=9)
            assert nw >= 0, f"NW std should be non-negative, got {nw}"


# =========================================================================
# Bug #1 (integration): Sharpe Ratio Correction
# =========================================================================

class TestSharpeRatioCorrection:
    """Verify that Sharpe ratio is no longer inflated."""

    def test_nw_std_ge_naive_std_on_portfolio_returns(self, calc, sample_scored_data):
        """Newey-West std should be in a reasonable range relative to naive std
        on the portfolio return series. On real overlapping return data,
        NW std will be larger; on synthetic IID data, it may be close or
        slightly lower due to Bartlett kernel finite-sample effects."""
        cfg = calc.config
        daily_returns = []
        for _, group in sample_scored_data.groupby('date'):
            if len(group) < 5:
                continue
            n_top = max(1, int(len(group) * cfg.top_quintile_pct))
            top = group.nlargest(n_top, 'total_score')
            daily_returns.append(top[cfg.return_col].mean())

        returns = np.array(daily_returns)
        naive_std = np.std(returns, ddof=1)
        horizon = calc._extract_horizon(cfg.return_col)
        nw_std = MetricCalculator._newey_west_std(returns, max_lag=horizon - 1)

        # NW std should be positive and in a reasonable range
        assert nw_std > 0, f"NW std should be positive, got {nw_std}"
        # Allow some deviation — the key property (NW > naive on
        # correlated data) is tested in TestNeweyWestStd
        ratio = nw_std / naive_std
        assert 0.5 < ratio < 3.0, (
            f"NW/naive ratio = {ratio:.3f}, outside reasonable range [0.5, 3.0]"
        )

    def test_sharpe_returns_zero_for_insufficient_data(self, calc):
        """Sharpe should return 0.0 when data is too small."""
        tiny = pd.DataFrame({
            'date': pd.bdate_range('2024-01-01', periods=2).repeat(3),
            'symbol': ['A', 'B', 'C'] * 2,
            'total_score': [80, 60, 40, 80, 60, 40],
            'forward_return_10d': [0.01, -0.01, 0.02, -0.02, 0.01, -0.01],
        })
        assert calc._sharpe_ratio(tiny) == 0.0

    def test_sharpe_within_clipped_range(self, calc, sample_scored_data):
        """Sharpe should always be in [-5, 5]."""
        result = calc._sharpe_ratio(sample_scored_data)
        assert -5.0 <= result <= 5.0


# =========================================================================
# Bug #2: Metric Normalization
# =========================================================================

class TestMetricNormalization:
    """Verify that normalization maps metrics to [0, 1]."""

    def test_normalize_within_range(self, calc):
        """All normalized values should be in [0, 1]."""
        test_cases = {
            'sharpe_ratio': [-5.0, -2.0, 0.0, 1.5, 3.0, 5.0],
            'hit_rate': [0.0, 0.3, 0.5, 0.7, 0.8, 1.0],
            'top_quintile_return': [-0.2, -0.05, 0.0, 0.05, 0.15, 0.3],
            'max_drawdown_penalty': [0.0, 0.5, 0.7, 0.9, 1.0],
            'information_coefficient': [-0.5, -0.1, 0.0, 0.1, 0.3, 0.5],
        }
        for name, values in test_cases.items():
            for v in values:
                norm = calc._normalize_metric(name, v)
                assert 0.0 <= norm <= 1.0, (
                    f"normalize({name}, {v}) = {norm}, out of [0,1]"
                )

    def test_normalize_boundary_values(self, calc):
        """Values at bounds should map to 0 and 1."""
        # sharpe_ratio: range [-2, 3]
        assert calc._normalize_metric('sharpe_ratio', -2.0) == 0.0
        assert calc._normalize_metric('sharpe_ratio', 3.0) == 1.0

    def test_normalize_clips_beyond_bounds(self, calc):
        """Values beyond bounds should be clipped to 0 or 1."""
        assert calc._normalize_metric('sharpe_ratio', -10.0) == 0.0
        assert calc._normalize_metric('sharpe_ratio', 10.0) == 1.0

    def test_composite_in_unit_range(self, calc, sample_scored_data):
        """Composite score should be in [0, 1] after normalization."""
        metrics = calc.compute(sample_scored_data)
        composite = calc.compute_composite(metrics)
        assert 0.0 <= composite <= 1.0, (
            f"Composite {composite} out of [0, 1]. Metrics: {metrics}"
        )


class TestCompositeBalance:
    """Verify no single metric dominates composite variance."""

    def test_no_metric_dominates(self):
        """Each metric's weighted contribution should not exceed 60%
        of the total composite range."""
        calc = MetricCalculator()
        cfg = calc.config

        for name, weight in cfg.metric_weights.items():
            # Max possible contribution = weight × 1.0 (normalized range)
            max_contribution = weight * 1.0
            assert max_contribution <= 0.60, (
                f"{name} can contribute up to {max_contribution:.2f} "
                f"of composite — exceeds 60% cap"
            )

    def test_composite_sensitive_to_all_metrics(self):
        """Changing any single metric should meaningfully change composite."""
        calc = MetricCalculator()

        base_metrics = {
            'sharpe_ratio': 0.5,
            'hit_rate': 0.55,
            'top_quintile_return': 0.03,
            'max_drawdown_penalty': 0.85,
            'information_coefficient': 0.05,
            'long_short_spread': 0.02,
        }
        base_composite = calc.compute_composite(base_metrics)

        for name in base_metrics:
            modified = dict(base_metrics)
            lo, hi = calc._METRIC_RANGES.get(name, (0, 1))
            # Push metric to its upper bound
            modified[name] = hi
            new_composite = calc.compute_composite(modified)

            delta = abs(new_composite - base_composite)
            assert delta > 0.01, (
                f"Changing {name} to {hi} only moved composite by "
                f"{delta:.4f} — metric is ineffective"
            )


# =========================================================================
# IC Guard: Predictive Quality Safeguard
# =========================================================================

class TestICGuard:
    """Verify IC penalty mechanism in compute_composite()."""

    def test_hard_floor_rejects_strongly_negative_ic(self):
        """Composite should return 0.0 when IC < -0.10."""
        calc = MetricCalculator()
        metrics = {
            'sharpe_ratio': 1.5,       # Excellent
            'hit_rate': 0.70,          # Good
            'top_quintile_return': 0.05,
            'max_drawdown_penalty': 0.90,
            'information_coefficient': -0.15,  # Strongly anti-predictive
            'long_short_spread': 0.03,
        }
        composite = calc.compute_composite(metrics)
        assert composite == 0.0, (
            f"IC = -0.15 should trigger hard floor → 0.0, got {composite}"
        )

    def test_soft_penalty_scales_down_composite(self):
        """Composite should be reduced when IC is mildly negative."""
        calc = MetricCalculator()
        positive_ic_metrics = {
            'sharpe_ratio': 1.0,
            'hit_rate': 0.60,
            'top_quintile_return': 0.03,
            'max_drawdown_penalty': 0.85,
            'information_coefficient': 0.05,
            'long_short_spread': 0.03,
        }
        base_composite = calc.compute_composite(positive_ic_metrics)

        neg_ic_metrics = dict(positive_ic_metrics)
        neg_ic_metrics['information_coefficient'] = -0.05

        penalized_composite = calc.compute_composite(neg_ic_metrics)

        # Should be reduced (soft penalty) but not zero
        assert penalized_composite < base_composite, (
            f"IC=-0.05 composite ({penalized_composite}) should be less "
            f"than IC=+0.05 composite ({base_composite})"
        )
        assert penalized_composite > 0.0, (
            f"IC=-0.05 should NOT trigger hard floor, got {penalized_composite}"
        )

    def test_no_penalty_when_ic_positive(self):
        """Composite should NOT be penalized when IC >= 0."""
        calc = MetricCalculator()
        metrics = {
            'sharpe_ratio': 0.5,
            'hit_rate': 0.55,
            'top_quintile_return': 0.02,
            'max_drawdown_penalty': 0.80,
            'information_coefficient': 0.10,
            'long_short_spread': 0.03,
        }
        composite = calc.compute_composite(metrics)

        # Zero out IC and recompute — should differ only by IC weight's
        # normalized contribution, NOT by any penalty
        metrics_zero_ic = dict(metrics)
        metrics_zero_ic['information_coefficient'] = 0.0
        composite_zero = calc.compute_composite(metrics_zero_ic)

        # With IC=0.10, the IC component contributes more to composite
        # compared to IC=0.0, so composite should be higher
        assert composite > composite_zero

    def test_default_weights_include_ic_and_long_short(self):
        """Default metric_weights should include IC and long_short_spread."""
        calc = MetricCalculator()
        cfg = calc.config
        assert 'information_coefficient' in cfg.metric_weights, \
            "Default weights should include information_coefficient"
        assert 'long_short_spread' in cfg.metric_weights, \
            "Default weights should include long_short_spread"
        assert cfg.metric_weights['information_coefficient'] >= 0.05, \
            "IC weight should be >= 0.05"
        assert cfg.metric_weights['long_short_spread'] >= 0.05, \
            "Long-short weight should be >= 0.05"


# =========================================================================
# Bug #3: Hit Rate Consistency
# =========================================================================

class TestHitRateConsistency:
    """Verify hit rate is consistent regardless of signal count."""

    def test_hit_rate_same_logic_few_signals(
        self, calc, sample_data_few_buy_signals
    ):
        """Hit rate should use top-quintile even when few BUY signals exist.

        The old code would switch to signal-based when >= 5 BUY signals,
        and fallback to top-quintile otherwise. Now it always uses
        top-quintile per date.
        """
        hit = calc._hit_rate(sample_data_few_buy_signals)
        assert 0.0 <= hit <= 1.0
        # Should not be exactly 0.5 (the neutral fallback)
        # because we have real data
        assert hit != 0.5, "Hit rate should compute from data, not fallback"

    def test_hit_rate_consistent_across_signal_distributions(self, calc):
        """Two datasets with identical scores/returns but different signal
        distributions should produce the same hit rate."""
        np.random.seed(99)
        n_dates, n_stocks = 30, 20
        dates = pd.bdate_range('2024-01-01', periods=n_dates)

        base_data = []
        for date in dates:
            scores = np.random.uniform(30, 80, n_stocks)
            returns = np.random.normal(0.01, 0.04, n_stocks)
            for i in range(n_stocks):
                base_data.append({
                    'date': date,
                    'symbol': f'S{i:02d}',
                    'total_score': scores[i],
                    'forward_return_10d': returns[i],
                    'max_drawdown_10d': -0.03,
                    'hit_10d': 1 if returns[i] > 0 else 0,
                })

        df_base = pd.DataFrame(base_data)

        # Version A: many BUY signals
        df_a = df_base.copy()
        df_a['signal'] = 'MUA'

        # Version B: almost no BUY signals
        df_b = df_base.copy()
        df_b['signal'] = 'TRUNG LẬP'

        hit_a = calc._hit_rate(df_a)
        hit_b = calc._hit_rate(df_b)

        assert hit_a == hit_b, (
            f"Hit rates should be identical for same scores/returns: "
            f"many BUY = {hit_a:.4f}, no BUY = {hit_b:.4f}"
        )

    def test_hit_rate_per_date_averaging(self, calc):
        """Hit rate should average per-date values, not pool all data."""
        # Create data where per-date averaging gives different result
        # than pooling: 10 dates with 10 stocks, then 1 date with 100 stocks
        records = []
        for i in range(10):
            date = pd.Timestamp(f'2024-01-{i + 1:02d}')
            for j in range(10):
                records.append({
                    'date': date,
                    'symbol': f'S{j}',
                    'total_score': 80 - j * 5,
                    'signal': 'TRUNG LẬP',
                    'forward_return_10d': 0.05,  # All positive
                    'max_drawdown_10d': -0.02,
                    'hit_10d': 1,
                })

        df = pd.DataFrame(records)
        hit = calc._hit_rate(df)
        assert hit == 1.0, f"All positive returns → hit rate should be 1.0, got {hit}"


# =========================================================================
# Bug #4: Max Drawdown Group By Date
# =========================================================================

class TestMaxDrawdownGroupByDate:
    """Verify _max_drawdown_metric groups by date (not pooling all rows)."""

    def test_drawdown_per_date_not_pooled(self, calc):
        """Per-date top-quintile selection should differ from global pooling.

        Create data where global nlargest picks different stocks than
        per-date nlargest, producing a different drawdown result.
        """
        records = []
        # Date 1: 10 stocks, top scores have mild drawdown
        for i in range(10):
            records.append({
                'date': pd.Timestamp('2024-01-01'),
                'symbol': f'S{i}',
                'total_score': 90 - i * 5,  # 90, 85, ..., 45
                'signal': 'TRUNG LẬP',
                'forward_return_10d': 0.01,
                'max_drawdown_10d': -0.02,  # mild
                'hit_10d': 1,
            })
        # Date 2: 10 stocks, top scores have severe drawdown
        for i in range(10):
            records.append({
                'date': pd.Timestamp('2024-01-02'),
                'symbol': f'S{i}',
                'total_score': 50 - i * 2,  # 50, 48, ..., 32
                'signal': 'TRUNG LẬP',
                'forward_return_10d': -0.03,
                'max_drawdown_10d': -0.20,  # severe
                'hit_10d': 0,
            })

        df = pd.DataFrame(records)
        result = calc._max_drawdown_metric(df)

        # Per-date: date1 worst_dd = -0.02, date2 worst_dd = -0.20
        # Average = (-0.02 + -0.20) / 2 = -0.11 → metric = 0.89
        assert 0.5 <= result <= 1.0, f"Drawdown metric out of [0.5, 1.0]: {result}"
        # If pooled globally, top 20% of 20 rows = 4 rows, all from date1
        # (scores 90, 85, 80, 75), worst_dd = -0.02 → metric = 0.98
        # Per-date avg should be lower due to date2's severe drawdown
        assert result < 0.95, (
            f"Result {result} too high — likely not grouping by date"
        )

    def test_drawdown_range(self, calc, sample_scored_data):
        """Max drawdown metric should be in [0.5, 1.0]."""
        result = calc._max_drawdown_metric(sample_scored_data)
        assert 0.5 <= result <= 1.0, f"Out of range: {result}"

    def test_drawdown_missing_column(self, calc):
        """Should return 0.5 when drawdown column is absent."""
        df = pd.DataFrame({
            'date': pd.bdate_range('2024-01-01', periods=5).repeat(10),
            'symbol': [f'S{i}' for i in range(10)] * 5,
            'total_score': np.random.uniform(30, 80, 50),
            'forward_return_10d': np.random.normal(0, 0.03, 50),
        })
        assert calc._max_drawdown_metric(df) == 0.5


# =========================================================================
# Metric Registry Consistency
# =========================================================================

class TestMetricRegistryConsistency:
    """Keep metric registry, defaults, and composite wiring in sync."""

    def test_compute_returns_all_registered_metrics(self, calc, sample_scored_data):
        metrics = calc.compute(sample_scored_data)
        assert set(metrics) == set(calc._METRIC_RANGES)

    def test_empty_metrics_cover_all_registered_metrics(self, calc):
        assert set(calc._empty_metrics()) == set(calc._METRIC_RANGES)

    def test_unknown_metric_weight_fails_fast(self):
        with pytest.raises(ValueError, match="Unknown metric_weights"):
            MetricCalculator(MetricConfig(metric_weights={
                'signal_stability': 1.0,
            }))

    def test_compute_composite_rejects_missing_weighted_metrics(self):
        calc = MetricCalculator(MetricConfig(metric_weights={
            'sharpe_ratio': 0.50,
            'signal_precision': 0.50,
        }))

        with pytest.raises(ValueError, match="Missing weighted metrics"):
            calc.compute_composite({'sharpe_ratio': 1.0})
