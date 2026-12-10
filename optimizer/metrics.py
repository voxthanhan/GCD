#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Metric Calculators for Weight Optimization

Computes evaluation metrics that measure how well the screener's scores
predict actual stock performance (forward returns).

Metrics:
- Sharpe Ratio: Risk-adjusted return of the top-quintile portfolio
  (Newey-West HAC corrected for overlapping returns)
- Hit Rate: Per-date top-quintile hit rate
- Top Quintile Return: Mean return of the highest-scoring bucket
- Max Drawdown Penalty: Loss control for the top bucket
- Information Coefficient (IC): Rank correlation between score and return
- Long-Short Spread: Separation between top and bottom score buckets
- Signal Precision: BUY-signal hit rate
- Signal Confidence Calibration: p_bullish vs forward-return correlation

All metrics are normalized to [0, 1] before computing the composite score
so configured weights have consistent meaning.
"""

import re
import numpy as np
import pandas as pd
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MetricSpec:
    """Single source of truth for metric computation and normalization."""
    compute_method: str
    value_range: Tuple[float, float]
    neutral_value: float


DEFAULT_METRIC_WEIGHTS: Dict[str, float] = {
    'sharpe_ratio': 0.20,
    'hit_rate': 0.20,
    'top_quintile_return': 0.15,
    'max_drawdown_penalty': 0.05,
    'information_coefficient': 0.20,
    'long_short_spread': 0.20,
}


METRIC_SPECS: Dict[str, MetricSpec] = {
    'sharpe_ratio': MetricSpec('_sharpe_ratio', (-2.0, 3.0), 0.0),
    'hit_rate': MetricSpec('_hit_rate', (0.30, 0.80), 0.5),
    'top_quintile_return': MetricSpec('_top_quintile_return', (-0.10, 0.15), 0.0),
    'max_drawdown_penalty': MetricSpec('_max_drawdown_metric', (0.50, 1.00), 0.5),
    'information_coefficient': MetricSpec('_information_coefficient', (-0.10, 0.30), 0.0),
    'long_short_spread': MetricSpec('_long_short_spread', (-0.05, 0.15), 0.0),
    'signal_precision': MetricSpec('_signal_precision', (0.30, 0.80), 0.5),
    'signal_confidence_calibration': MetricSpec(
        '_signal_confidence_calibration', (-0.10, 0.30), 0.0
    ),
}


@dataclass
class MetricConfig:
    """Configuration for metric calculation."""
    # Which metric to optimize (primary objective)
    primary_metric: str = 'composite'
    
    # Composite metric weights
    #
    # IC and long-short spread are essential for ensuring the optimizer
    # finds configs where score ranking actually predicts returns.
    # Without them, composite can be inflated by max_drawdown_penalty
    # (which has a natural floor of 0.50) and sharpe/hit_rate alone.
    #
    # v2.1: Rebalanced IC+LS from 20% → 40% to force optimizer to
    # prioritize predictive ranking quality. Reduced max_drawdown_penalty
    # from 10% → 5% because its natural floor [0.50, 1.00] inflates
    # composite regardless of config quality.
    metric_weights: Dict[str, float] = field(
        default_factory=lambda: DEFAULT_METRIC_WEIGHTS.copy()
    )
    
    # Portfolio construction
    top_quintile_pct: float = 0.20       # Top 20% = "buy"
    bottom_quintile_pct: float = 0.20    # Bottom 20% = "sell"
    
    # Forward return horizon
    return_col: str = 'forward_return_10d'
    drawdown_col: str = 'max_drawdown_10d'
    hit_col: str = 'hit_10d'
    
    # Signal thresholds
    buy_signal_keywords: List[str] = field(default_factory=lambda: [
        'MUA MẠNH', 'MUA', 'THEO DÕI MUA'
    ])
    sell_signal_keywords: List[str] = field(default_factory=lambda: [
        'BÁN MẠNH', 'BÁN', 'THEO DÕI BÁN'
    ])


class MetricCalculator:
    """
    Calculate optimization metrics from scored stock data.
    
    Usage:
        calc = MetricCalculator()
        metrics = calc.compute(scored_data)
        primary = calc.compute_composite(metrics)
    """
    
    _METRIC_SPECS = METRIC_SPECS
    _METRIC_RANGES = {
        name: spec.value_range for name, spec in _METRIC_SPECS.items()
    }

    def __init__(self, config: Optional[MetricConfig] = None):
        self.config = config or MetricConfig()
        self._validate_metric_weights(self.config.metric_weights)

    @classmethod
    def _validate_metric_weights(cls, metric_weights: Dict[str, float]) -> None:
        """Reject unknown or unusable metric weights at construction time."""
        if not metric_weights:
            raise ValueError("metric_weights must not be empty.")

        known_metrics = set(cls._METRIC_SPECS)
        unknown = sorted(set(metric_weights) - known_metrics)
        if unknown:
            raise ValueError(
                f"Unknown metric_weights: {unknown}. "
                f"Known metrics: {sorted(known_metrics)}"
            )

        negative = sorted(
            name for name, weight in metric_weights.items() if weight < 0
        )
        if negative:
            raise ValueError(
                f"metric_weights must be non-negative. Invalid metrics: {negative}"
            )

        if sum(metric_weights.values()) <= 0:
            raise ValueError("metric_weights must sum to a positive value.")
    
    def compute(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Compute all metrics from scored data with forward returns.
        
        Args:
            data: DataFrame with columns:
                - total_score (float): Screener score
                - signal (str): Signal string
                - forward_return_Nd (float): Forward return
                - max_drawdown_Nd (float): Max drawdown
                - hit_Nd (int): Hit indicator
                
        Returns:
            Dict of metric_name → value
        """
        cfg = self.config
        
        # Filter out rows with NaN returns
        valid = data.dropna(subset=[cfg.return_col])
        
        if len(valid) < 10:
            return self._empty_metrics()
        
        metrics = {}
        for metric_name, spec in self._METRIC_SPECS.items():
            metrics[metric_name] = getattr(self, spec.compute_method)(valid)
        
        return metrics

    def _normalize_metric(self, name: str, value: float) -> float:
        """Normalize a metric to [0, 1] range using predefined bounds.

        Clips to bounds, then linearly scales so that all metrics
        contribute proportionally to their configured weights.
        """
        spec = self._METRIC_SPECS.get(name)
        if spec is None:
            raise ValueError(
                f"Unknown metric '{name}'. "
                f"Known metrics: {sorted(self._METRIC_SPECS)}"
            )

        lo, hi = spec.value_range
        if hi <= lo:
            return 0.5
        return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))

    def compute_composite(self, metrics: Dict[str, float]) -> float:
        """
        Compute composite objective from individual metrics.

        Each metric is normalized to [0, 1] before weighting so that
        the configured weights reflect actual contribution.

        IC Guard (predictive quality safeguard):
        - Hard floor: If IC < -0.05, the signal is actively
          anti-predictive → return 0.0 to reject the config.
        - Soft penalty: If IC ∈ [-0.05, 0), apply multiplicative
          penalty ``max(0.5, 1 + IC * 10)`` to composite. This
          creates a smooth gradient for TPE to learn "IC matters"
          while allowing mildly negative IC during exploration.

        Returns:
            Single float value in [0, 1] (higher = better) for Optuna.
        """
        cfg = self.config
        composite = 0.0

        missing = sorted(
            metric_name
            for metric_name, weight in cfg.metric_weights.items()
            if weight > 0 and metric_name not in metrics
        )
        if missing:
            raise ValueError(
                f"Missing weighted metrics in compute_composite(): {missing}"
            )

        for metric_name, weight in cfg.metric_weights.items():
            if weight == 0:
                continue
            normalized = self._normalize_metric(metric_name, metrics[metric_name])
            composite += weight * normalized

        # --- IC Guard: penalize configs with anti-predictive signals ---
        ic = metrics.get('information_coefficient', 0.0)

        # Hard floor: strongly anti-predictive → reject entirely
        # v2.1: Tightened from -0.10 → -0.05 to reject sooner
        if ic < -0.05:
            return 0.0

        # Soft penalty: mildly anti-predictive → scale down composite
        # v2.1: Increased slope from 5.0 → 10.0 for steeper gradient
        # IC =  0.00 → penalty = 1.00 (no effect)
        # IC = -0.02 → penalty = 0.80
        # IC = -0.05 → penalty = 0.50
        if ic < 0:
            ic_penalty = max(0.5, 1.0 + ic * 10.0)
            composite *= ic_penalty

        # --- Long-Short Guard: top scores must outperform bottom scores ---
        # v2.1: New guard — reject configs with severely inverted ranking
        ls = metrics.get('long_short_spread', 0.0)
        if ls < -0.02:
            return 0.0  # Hard reject: severely inverted ranking
        if ls < 0:
            ls_penalty = max(0.7, 1.0 + ls * 15.0)
            composite *= ls_penalty

        return round(composite, 6)
    
    def compute_from_daily(
        self, 
        daily_scores: pd.DataFrame, 
        forward_returns: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Compute metrics by joining scores with forward returns.
        
        Args:
            daily_scores: DataFrame with symbol, date, total_score, signal
            forward_returns: DataFrame with symbol, date, forward_return_Nd
            
        Returns:
            Dict of metrics
        """
        merged = pd.merge(
            daily_scores, forward_returns,
            on=['symbol', 'date'],
            how='inner'
        )
        return self.compute(merged)
    
    @staticmethod
    def _newey_west_std(returns: np.ndarray, max_lag: int) -> float:
        """Newey-West HAC adjusted standard deviation.

        Corrects for serial correlation caused by overlapping returns.
        Uses Bartlett kernel: w(j) = 1 - j / (max_lag + 1).

        Reference: Newey & West (1987), Lo (2002) "Statistics of Sharpe Ratios".
        """
        n = len(returns)
        if n < 3:
            return float(np.std(returns, ddof=1))

        mean = np.mean(returns)
        demeaned = returns - mean

        # Base variance (γ₀)
        gamma_0 = np.dot(demeaned, demeaned) / n

        # Add autocovariance terms with Bartlett kernel
        nw_var = gamma_0
        for j in range(1, min(max_lag, n - 1) + 1):
            weight = 1.0 - j / (max_lag + 1)  # Bartlett kernel
            gamma_j = np.dot(demeaned[j:], demeaned[:-j]) / n
            nw_var += 2 * weight * gamma_j

        # Ensure non-negative (small-sample edge case)
        return float(np.sqrt(max(nw_var, 1e-12)))

    def _sharpe_ratio(self, data: pd.DataFrame) -> float:
        """Annualized Sharpe ratio of equal-weight top-quintile portfolio.

        Groups by date, takes top quintile, computes per-period returns,
        then annualizes using Newey-West HAC std to correct for serial
        correlation caused by overlapping forward returns.

        Sharpe = (mean / nw_std) * sqrt(252 / horizon)
        """
        cfg = self.config

        try:
            # Group by date, rank stocks, take top quintile
            daily_returns = []

            for date, group in data.groupby('date'):
                if len(group) < 5:
                    continue

                n_top = max(1, int(len(group) * cfg.top_quintile_pct))
                top_stocks = group.nlargest(n_top, 'total_score')

                avg_return = top_stocks[cfg.return_col].mean()
                daily_returns.append(avg_return)

            if len(daily_returns) < 5:
                return 0.0

            returns = np.array(daily_returns)
            mean_ret = np.mean(returns)

            # Newey-West HAC std: corrects for overlapping returns
            # lag = horizon - 1 (e.g., 9 for 10d returns)
            horizon = self._extract_horizon(cfg.return_col)
            nw_lag = max(1, horizon - 1)
            std_ret = self._newey_west_std(returns, max_lag=nw_lag)

            if std_ret < 1e-10 or np.isnan(std_ret):
                return 0.0

            # Annualize: periods_per_year = 252 trading days / horizon days
            periods_per_year = 252.0 / horizon
            sharpe = (mean_ret / std_ret) * np.sqrt(periods_per_year)

            # Clip to reasonable range
            return float(np.clip(sharpe, -5.0, 5.0))

        except Exception:
            return 0.0
    
    @staticmethod
    def _extract_horizon(return_col: str) -> int:
        """Extract horizon days from column name, e.g. 'forward_return_10d' → 10."""
        match = re.search(r'(\d+)d$', return_col)
        return int(match.group(1)) if match else 1
    
    def _hit_rate(self, data: pd.DataFrame) -> float:
        """Per-date top-quintile hit rate.

        Measures % of top-scored stocks with positive forward return,
        computed per date then averaged.  Always uses top-quintile
        selection (never signal-based) for consistency across trials
        regardless of how many BUY signals the trial config produces.
        """
        cfg = self.config

        try:
            daily_hit_rates = []

            for date, group in data.groupby('date'):
                if len(group) < 5:
                    continue
                n_top = max(1, int(len(group) * cfg.top_quintile_pct))
                top = group.nlargest(n_top, 'total_score')
                hits = (top[cfg.return_col] > 0).sum()
                daily_hit_rates.append(hits / len(top))

            if not daily_hit_rates:
                return 0.5

            return float(np.mean(daily_hit_rates))

        except Exception:
            return 0.5
    
    def _top_quintile_return(self, data: pd.DataFrame) -> float:
        """Mean forward return of top-quintile scored stocks."""
        cfg = self.config
        
        try:
            daily_returns = []
            
            for date, group in data.groupby('date'):
                if len(group) < 5:
                    continue
                
                n_top = max(1, int(len(group) * cfg.top_quintile_pct))
                top = group.nlargest(n_top, 'total_score')
                daily_returns.append(top[cfg.return_col].mean())
            
            if not daily_returns:
                return 0.0
            
            return float(np.mean(daily_returns))
        
        except Exception:
            return 0.0
    
    def _max_drawdown_metric(self, data: pd.DataFrame) -> float:
        """
        Max drawdown metric (higher = better, 0 = worst, 1 = no drawdown).

        Groups by date, selects top-quintile per date, takes worst
        drawdown per date, then averages across dates.
        """
        cfg = self.config

        try:
            if cfg.drawdown_col not in data.columns:
                return 0.5

            daily_worst_dds = []

            for date, group in data.groupby('date'):
                if len(group) < 5:
                    continue
                n_top = max(1, int(len(group) * cfg.top_quintile_pct))
                top = group.nlargest(n_top, 'total_score')
                worst_dd = top[cfg.drawdown_col].min()
                if not np.isnan(worst_dd):
                    daily_worst_dds.append(worst_dd)

            if not daily_worst_dds:
                return 0.5

            # Average worst drawdown across dates
            avg_worst_dd = float(np.mean(daily_worst_dds))
            # Clip between -0.5 (50% drawdown) and 0
            avg_worst_dd = max(-0.5, min(0, avg_worst_dd))
            return float(1.0 + avg_worst_dd)  # Range: 0.5 to 1.0

        except Exception:
            return 0.5
    
    def _information_coefficient(self, data: pd.DataFrame) -> float:
        """
        Information Coefficient: Spearman rank correlation between
        total_score and forward_return.
        
        Higher IC = scores better predict returns.
        """
        cfg = self.config
        
        try:
            # Compute per-date IC, then average
            ics = []
            
            for date, group in data.groupby('date'):
                if len(group) < 10:
                    continue
                
                scores = group['total_score'].values
                returns = group[cfg.return_col].values
                
                # Remove NaN
                mask = ~np.isnan(returns)
                if mask.sum() < 10:
                    continue
                
                from scipy.stats import spearmanr
                ic, _ = spearmanr(scores[mask], returns[mask])
                
                if not np.isnan(ic):
                    ics.append(ic)
            
            if not ics:
                return 0.0
            
            return float(np.mean(ics))
        
        except Exception:
            return 0.0
    
    def _long_short_spread(self, data: pd.DataFrame) -> float:
        """
        Long-short spread: top quintile return minus bottom quintile return.
        Higher spread = better score differentiation.
        """
        cfg = self.config
        
        try:
            daily_spreads = []
            
            for date, group in data.groupby('date'):
                if len(group) < 10:
                    continue
                
                n_q = max(1, int(len(group) * cfg.top_quintile_pct))
                top = group.nlargest(n_q, 'total_score')[cfg.return_col].mean()
                bottom = group.nsmallest(n_q, 'total_score')[cfg.return_col].mean()
                
                daily_spreads.append(top - bottom)
            
            if not daily_spreads:
                return 0.0
            
            return float(np.mean(daily_spreads))
        
        except Exception:
            return 0.0
    
    def _signal_precision(self, data: pd.DataFrame) -> float:
        """Precision metric: % of BUY signals with positive forward return.

        Measures signal quality independently from score ranking.
        Signal-classifier phases directly affect which stocks get
        BUY vs NEUTRAL vs SELL signals, so this metric provides
        gradient for Optuna to optimize signal-classifier weights.

        Computed per-date then averaged for consistency.
        """
        cfg = self.config

        try:
            daily_precisions = []

            for date, group in data.groupby('date'):
                if len(group) < 5:
                    continue

                buy_mask = group['signal'].isin(cfg.buy_signal_keywords)
                buy_data = group[buy_mask]

                if len(buy_data) < 1:
                    continue

                hits = (buy_data[cfg.return_col] > 0).mean()
                daily_precisions.append(hits)

            if not daily_precisions:
                return 0.5  # neutral default

            return float(np.mean(daily_precisions))

        except Exception:
            return 0.5

    def _signal_confidence_calibration(self, data: pd.DataFrame) -> float:
        """How well p_bullish predicts actual returns.

        Spearman correlation between p_bullish and forward_return,
        computed per-date then averaged.
        Higher = signal probabilities are well-calibrated.
        """
        cfg = self.config

        try:
            if 'p_bullish' not in data.columns:
                return 0.0

            daily_corrs = []

            for date, group in data.groupby('date'):
                if len(group) < 10:
                    continue

                p_bull = group['p_bullish'].values
                returns = group[cfg.return_col].values

                mask = ~np.isnan(returns) & ~np.isnan(p_bull)
                if mask.sum() < 10:
                    continue

                from scipy.stats import spearmanr
                corr, _ = spearmanr(p_bull[mask], returns[mask])

                if not np.isnan(corr):
                    daily_corrs.append(corr)

            if not daily_corrs:
                return 0.0

            return float(np.mean(daily_corrs))

        except Exception:
            return 0.0

    def _empty_metrics(self) -> Dict[str, float]:
        """Return empty/neutral metrics when data is insufficient."""
        return {
            name: spec.neutral_value
            for name, spec in self._METRIC_SPECS.items()
        }
