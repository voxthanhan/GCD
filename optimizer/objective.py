#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optuna Objective Function

Implements the trial evaluation logic:
1. Sample params from search space
2. Build config overrides  
3. Create ScoringEngine with overrides
4. Score ALL snapshots ONCE (Score-Once-Slice-Many)
5. Pre-merge with forward returns
6. For each CPCV fold: SLICE pre-merged results → evaluate metrics
7. Return aggregated composite metric

Performance: scoring is O(N) per trial instead of O(N × folds).
"""

import gc
import logging
import numpy as np
import optuna
import pandas as pd
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from optimizer.scoring_engine import ScoringEngine
from optimizer.cpcv import CPCVSplitter, CPCVConfig
from optimizer.search_space import SearchSpaceBuilder
from optimizer.metrics import MetricCalculator, MetricConfig

logger = logging.getLogger(__name__)


# Canonical deep merge — shared across optimizer modules
from optimizer.utils import deep_merge as _deep_merge


@dataclass
class ObjectiveConfig:
    """Configuration for objective function."""
    phase: str = 'phase_a'
    primary_horizon: int = 10
    aggregate: str = 'median'     # 'median' or 'mean' across folds


class ObjectiveFunction:
    """
    Optuna objective function for weight optimization.
    
    Flow per trial (Score-Once-Slice-Many):
    1. Sample params from search space → config overrides
    2. Create ScoringEngine with overrides
    3. Score ALL snapshots ONCE with the trial's engine
    4. Pre-merge scored results with forward returns
    5. For each CPCV fold: SLICE pre-merged data by test dates → metrics
    6. Return aggregated metric (median across folds)
    
    This avoids re-scoring the same snapshots across 15 CPCV folds,
    giving ~15× speedup on the scoring step.
    
    Usage:
        objective = ObjectiveFunction(
            snapshots=snapshots,
            forward_returns=fwd_df,
            phase='phase_a'
        )
        study.optimize(objective, n_trials=200)
    """
    
    def __init__(
        self,
        snapshots: List[Dict],
        forward_returns: pd.DataFrame,
        phase: str = 'phase_a',
        cpcv_config: Optional[CPCVConfig] = None,
        metric_config: Optional[MetricConfig] = None,
        config: Optional[ObjectiveConfig] = None,
        prior_config: Optional[Dict[str, Dict]] = None,
        prior_params: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            snapshots: Pre-loaded indicator snapshots from HistoricalDataLoader
            forward_returns: DataFrame with forward returns per (symbol, date)
            phase: Search space phase ('phase_a', 'phase_b', etc.)
            cpcv_config: CPCV settings
            metric_config: Metric calculation settings
            config: Objective settings
            prior_config: Fixed config overrides from prior phases.
                          Merged as base for ScoringEngine before trial params.
                          E.g., Phase B uses best Phase A config as base.
            prior_params: Flat prior params dict (for partial constraint
                          group handling in cross-layer phases like Phase D)
        """
        self.config = config or ObjectiveConfig(phase=phase)
        self.snapshots = snapshots
        self.prior_config = prior_config or {}
        self.prior_params = prior_params or {}
        
        # Build search space
        self.search_space = SearchSpaceBuilder(phase=phase)
        
        # Ensure MetricConfig exists before applying phase overrides
        if metric_config is None:
            metric_config = MetricConfig()
        
        # Apply phase-specific metric weight overrides from optimizer_config
        phase_metric_overrides = self.search_space.optimizer_config.get(
            'metrics', {}
        ).get('phase_overrides', {}).get(phase, {})
        
        if phase_metric_overrides:
            metric_config.metric_weights = {
                **metric_config.metric_weights,
                **phase_metric_overrides,
            }
            # Validate sum ≈ 1.0 to catch config errors early
            total_weight = sum(metric_config.metric_weights.values())
            if abs(total_weight - 1.0) > 0.01:
                logger.warning(
                    "Phase '%s' metric_weights sum to %.3f (expected 1.0). "
                    "Composite metric may be skewed.", phase, total_weight
                )
        
        # Build CV splitter
        self.cv = CPCVSplitter(cpcv_config)
        
        # Metric calculator
        self.metric_calc = MetricCalculator(metric_config)
        
        # Index snapshots by date for efficient fold slicing
        self.snapshot_dates = pd.DatetimeIndex(
            sorted(set(s['date'] for s in snapshots))
        )
        self.snapshots_by_date = self._index_by_date(snapshots)
        
        # Pre-compute CV splits 
        self.cv_splits = self.cv.split(self.snapshot_dates)
        
        # Pre-index forward returns for fast merge (Score-Once-Slice-Many)
        horizon = self.config.primary_horizon
        self._return_col = f'forward_return_{horizon}d'
        self._dd_col = f'max_drawdown_{horizon}d'
        self._hit_col = f'hit_{horizon}d'
        self._fwd_cols = ['symbol', 'date', self._return_col,
                          self._dd_col, self._hit_col]
        
        # Ensure datetime type and keep only needed columns
        self.forward_returns = forward_returns.copy()
        self.forward_returns['date'] = pd.to_datetime(
            self.forward_returns['date']
        )
        self._fwd_subset = self.forward_returns[self._fwd_cols].copy()
        
        # Pre-compute test date sets per fold for fast slicing
        self._fold_test_date_sets = []
        for _train_idx, test_idx in self.cv_splits:
            test_dates = self.snapshot_dates[test_idx]
            date_set = set(test_dates)
            self._fold_test_date_sets.append(date_set)
        
        # Pre-compute static factor scores ONCE for all snapshots.
        # Static factors use _SCORE_CFG (module-level singleton in
        # score_functions.py) and never change between trials.
        # This avoids ~11 CPU-heavy function calls per snapshot per trial.
        self._precompute_cache()
    
    def _precompute_cache(self):
        """Pre-compute static factor scores into snapshot dicts.

        For Phase 1 (no prior_config), uses production config.
        For Phase 2+ (prior_config from prior phase), passes
        ``score_functions`` overrides so that static factors
        (entry_zone, pullback, base_quality, tightness, breakout)
        reflect prior phase calibration instead of production defaults.

        The cache is stored directly in each snapshot dict via
        pass-by-reference, so all subsequent trial engines can read
        it at zero cost.
        """
        # Use prior phase's score_functions config if available,
        # so static factors match the calibration established by
        # earlier optimization phases.
        precompute_overrides = None
        if self.prior_config:
            sf = self.prior_config.get('score_functions')
            if sf:
                precompute_overrides = {'score_functions': sf}
        engine = ScoringEngine(config_overrides=precompute_overrides)
        engine.precompute_static_factors(self.snapshots)
        del engine
    
    def _index_by_date(self, snapshots: List[Dict]) -> Dict[str, List[Dict]]:
        """Group snapshots by date for fast fold slicing.
        
        Keys are normalized to 'YYYY-MM-DD' strings regardless of
        whether snap['date'] is str, datetime, or pd.Timestamp.
        """
        by_date = {}
        for snap in snapshots:
            raw_date = snap['date']
            if isinstance(raw_date, str):
                date_key = raw_date
            else:
                # datetime, pd.Timestamp, np.datetime64, etc.
                date_key = pd.Timestamp(raw_date).strftime('%Y-%m-%d')
            if date_key not in by_date:
                by_date[date_key] = []
            by_date[date_key].append(snap)
        return by_date
    
    def __call__(self, trial: optuna.Trial) -> float:
        """
        Evaluate a single Optuna trial.
        
        Uses Score-Once-Slice-Many: scores ALL snapshots once,
        then slices the pre-merged results per CPCV fold.
        
        Args:
            trial: Optuna Trial object
            
        Returns:
            float: Composite metric (higher = better)
        """
        # Step 1: Sample params (pass prior_params for constraint groups)
        try:
            params = self.search_space.sample(
                trial, prior_params=self.prior_params
            )
        except optuna.TrialPruned:
            raise
        
        # Step 2: Build config overrides — merge prior + trial
        trial_config = self.search_space.to_config(params)
        if self.prior_config:
            config_overrides = _deep_merge(self.prior_config, trial_config)
        else:
            config_overrides = trial_config
        
        # Step 3: Create scoring engine with merged overrides.
        # Detect whether this trial is actively tuning score_functions
        # (Phase 1) or just inheriting them from prior_config (Phase 2+).
        # When inherited, the sf config matches the precompute cache, so
        # we set cache_aligned_sf=True to skip redundant recomputation.
        trial_tunes_sf = 'score_functions' in trial_config
        engine = ScoringEngine(
            config_overrides=config_overrides,
            cache_aligned_sf=(not trial_tunes_sf and bool(self.prior_config)),
        )
        
        # Step 4: Score ALL snapshots ONCE (Score-Once-Slice-Many)
        try:
            all_scored = engine.batch_score_from_snapshots(self.snapshots)
        except Exception as e:
            logger.warning(
                "Trial %d: batch scoring failed: %s: %s",
                trial.number, type(e).__name__, e
            )
            trial.set_user_attr('all_folds_failed', True)
            trial.set_user_attr('scoring_error', str(e))
            return float('-inf')
        
        # Release engine immediately after scoring
        del engine
        
        if all_scored.empty:
            return float('-inf')
        
        # Step 5: Pre-merge with forward returns ONCE
        all_scored['date'] = pd.to_datetime(all_scored['date'])
        
        all_merged = pd.merge(
            all_scored,
            self._fwd_subset,
            on=['symbol', 'date'],
            how='inner'
        )
        
        del all_scored  # Release after merge
        
        if len(all_merged) < 10:
            del all_merged
            return float('-inf')
        
        # Step 6: Slice per fold and compute metrics
        fold_metrics = []
        fold_ics = []  # Track IC per fold for diagnostics
        fold_errors = []
        
        for fold_idx, date_set in enumerate(self._fold_test_date_sets):
            try:
                fold_data = all_merged[
                    all_merged['date'].isin(date_set)
                ]
                
                if len(fold_data) < 10:
                    continue
                
                metrics = self.metric_calc.compute(fold_data)
                composite = self.metric_calc.compute_composite(metrics)
                fold_metrics.append(composite)
                fold_ics.append(metrics.get('information_coefficient', 0.0))
            except Exception as e:
                fold_errors.append((fold_idx, type(e).__name__, str(e)))
                logger.debug(
                    "Trial %d fold %d failed: %s: %s",
                    trial.number, fold_idx, type(e).__name__, e
                )
                continue
            
            # Early pruning: check if trial is hopeless after first few folds
            if fold_idx >= 2 and len(fold_metrics) >= 2:
                current_median = np.median(fold_metrics)
                trial.report(current_median, fold_idx)
                if trial.should_prune():
                    del all_merged
                    raise optuna.TrialPruned()
        
        # Cleanup
        del all_merged
        gc.collect()
        
        if not fold_metrics:
            error_summary = "; ".join(
                f"fold {i}: {t}({m})" for i, t, m in fold_errors[:3]
            )
            logger.warning(
                "Trial %d: ALL %d folds failed → returning -inf. "
                "Errors: %s",
                trial.number, len(fold_errors), error_summary
            )
            trial.set_user_attr('all_folds_failed', True)
            trial.set_user_attr('fold_error_sample', str(fold_errors[:3]))
            return float('-inf')
        
        # Step 7: Aggregate across folds
        if self.config.aggregate == 'median':
            result = float(np.median(fold_metrics))
        else:
            result = float(np.mean(fold_metrics))

        # Track IC diagnostics as trial user attributes
        if fold_ics:
            median_ic = float(np.median(fold_ics))
            trial.set_user_attr('median_ic', round(median_ic, 4))
            if median_ic < 0:
                logger.info(
                    "Trial %d: median IC = %.4f (negative → signal "
                    "anti-predictive). Composite already penalized by "
                    "IC guard.", trial.number, median_ic
                )

        return result
    
    def _evaluate_fold(
        self, 
        engine: ScoringEngine, 
        test_idx: np.ndarray
    ) -> float:
        """
        Evaluate scoring engine on a single CV fold.
        
        LEGACY method — kept for backward compatibility with tests.
        The main __call__ now uses Score-Once-Slice-Many instead.
        
        Args:
            engine: ScoringEngine with trial config
            test_idx: Indices into self.snapshot_dates for test set
            
        Returns:
            Composite metric for this fold
        """
        # Get test dates
        test_dates = self.snapshot_dates[test_idx]
        test_date_strs = [d.strftime('%Y-%m-%d') for d in test_dates]
        
        # Collect snapshots for test dates
        test_snapshots = []
        for date_str in test_date_strs:
            if date_str in self.snapshots_by_date:
                test_snapshots.extend(self.snapshots_by_date[date_str])
        
        if not test_snapshots:
            return 0.0
        
        # Score all test snapshots
        scored_df = engine.batch_score_from_snapshots(test_snapshots)
        
        if scored_df.empty:
            return 0.0
        
        # Ensure date column is datetime
        scored_df['date'] = pd.to_datetime(scored_df['date'])
        
        # Merge with forward returns
        merged = pd.merge(
            scored_df,
            self._fwd_subset,
            on=['symbol', 'date'],
            how='inner'
        )
        
        del scored_df  # Release large DataFrame immediately
        
        if len(merged) < 10:
            del merged
            return 0.0
        
        # Compute metrics
        metrics = self.metric_calc.compute(merged)
        composite = self.metric_calc.compute_composite(metrics)
        
        del merged  # Release after use
        
        return composite
    
    def get_baseline_metrics(self) -> Dict[str, float]:
        """
        Compute metrics using baseline config with CPCV.
        
        Uses the same evaluation protocol as __call__:
        score all → merge → slice per CPCV fold → aggregate median.
        This ensures baseline is directly comparable to trial results.
        
        For Phase A: baseline = production config (no overrides).
        For Phase B/C/D: baseline = prior phase config (the starting
        point that this phase tries to improve upon).
        """
        if self.prior_config:
            engine = ScoringEngine(config_overrides=self.prior_config)
        else:
            engine = ScoringEngine()  # Production config
        
        all_scored = engine.batch_score_from_snapshots(self.snapshots)
        del engine
        
        if all_scored.empty:
            empty = self.metric_calc._empty_metrics()
            empty['composite'] = 0.0
            return empty
        
        all_scored['date'] = pd.to_datetime(all_scored['date'])
        
        all_merged = pd.merge(
            all_scored,
            self._fwd_subset,
            on=['symbol', 'date'],
            how='inner'
        )
        del all_scored
        
        if len(all_merged) < 10:
            del all_merged
            empty = self.metric_calc._empty_metrics()
            empty['composite'] = 0.0
            return empty
        
        # Evaluate per CPCV fold (same protocol as __call__)
        fold_all_metrics = []
        
        for date_set in self._fold_test_date_sets:
            fold_data = all_merged[all_merged['date'].isin(date_set)]
            
            if len(fold_data) < 10:
                continue
            
            try:
                metrics = self.metric_calc.compute(fold_data)
                metrics['composite'] = self.metric_calc.compute_composite(
                    metrics
                )
                fold_all_metrics.append(metrics)
            except Exception as e:
                logger.debug(
                    "Baseline fold failed: %s: %s",
                    type(e).__name__, e
                )
                continue
        
        del all_merged
        
        if not fold_all_metrics:
            empty = self.metric_calc._empty_metrics()
            empty['composite'] = 0.0
            return empty
        
        # Aggregate each metric across folds using median
        result = {}
        all_keys = fold_all_metrics[0].keys()
        for key in all_keys:
            values = [m[key] for m in fold_all_metrics if key in m]
            result[key] = float(np.median(values))

        # Diagnostic: warn early if baseline (prior phase config) has
        # negative IC — this signals cross-phase interaction problems.
        baseline_ic = result.get('information_coefficient', 0.0)
        if baseline_ic < 0:
            logger.warning(
                "⚠ Baseline IC = %.4f (negative). Prior phase config "
                "produces anti-predictive score ranking. This phase's "
                "optimizer must recover IC ≥ 0 to produce usable configs.",
                baseline_ic
            )
        baseline_ls = result.get('long_short_spread', 0.0)
        if baseline_ls < 0:
            logger.warning(
                "⚠ Baseline long-short spread = %.4f (negative). Top-scored "
                "stocks underperform bottom-scored stocks.", baseline_ls
            )

        return result
