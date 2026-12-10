#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for Multi-Phase Weight Optimization (v2.3 — 8 Phases)

Verifies:
- Phase 1-7 search spaces load correctly from YAML
- Phase 1 has only score_functions.* params
- Phase 2 has screener.* params (weights + regime)
- Phase 3 has penalty_reward.* params
- Phase 4 has signal_classifier.* params (core signal: 19 params)
- Phase 5 has signal_classifier.* params (refinement: 28 params)
- Phase 6 has 18 signal_classifier.context.* params (Context Rules)
- Phase 7 has 5 PR↔Signal coupling params (pr_delta + hysteresis.strength)
- Phase 8 has 21 signal_classifier.* params (Structural Context)
- Signal classifier weight expansion (Phase 4)
- No parameter overlap between any phases
- Prior config merge in ObjectiveFunction
- Phase-specific metric weight overrides
- ScoringEngine with penalty_reward overrides
- Phase-specific startup trial configuration
"""

import pytest
import numpy as np
import optuna
import pandas as pd
from copy import deepcopy
from datetime import datetime, timedelta

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from optimizer.search_space import SearchSpaceBuilder
from optimizer.scoring_engine import ScoringEngine
from optimizer.metrics import MetricCalculator, MetricConfig
from optimizer.objective import ObjectiveFunction, ObjectiveConfig
from optimizer.utils import deep_merge as _deep_merge


# =========================================================================
# Search Space Tests
# =========================================================================

class TestMultiPhaseSearchSpace:
    """Test search space parsing for all 6 phases."""
    
    def test_phase_1_params_count(self):
        """Phase 1 should have score_functions.* params defined (Score Internals)."""
        sb = SearchSpaceBuilder(phase='phase_1')
        n = sb.get_n_params()
        assert n > 0, "Phase 1 should have parameters defined"
        
        # All Phase 1 params should be in score_functions namespace
        names = sb.get_param_names()
        assert all(n.startswith('score_functions.') for n in names), \
            f"All Phase 1 params should be score_functions.*: {names}"
    
    def test_phase_2_params_count(self):
        """Phase 2 should have screener.* params (Weight Allocation + Regime)."""
        sb = SearchSpaceBuilder(phase='phase_2')
        n = sb.get_n_params()
        assert n > 0, "Phase 2 should have parameters defined"
        
        # All Phase 2 params should be in screener namespace
        names = sb.get_param_names()
        assert all(n.startswith('screener.') for n in names), \
            f"All Phase 2 params should be screener.*: {names}"
    
    def test_phase_3_params_count(self):
        """Phase 3 should have penalty_reward.* params defined."""
        sb = SearchSpaceBuilder(phase='phase_3')
        n = sb.get_n_params()
        assert n > 0, "Phase 3 should have parameters defined"
        
        # All Phase 3 params should be in penalty_reward namespace
        names = sb.get_param_names()
        assert all(n.startswith('penalty_reward.') for n in names), \
            f"All Phase 3 params should be penalty_reward.*: {names}"
    
    def test_phase_4_params_count(self):
        """Phase 4 should have 19 signal_classifier.* params (Core Signal).
        v8.0: total_bull removed (was double-counting), so 20→19."""
        sb = SearchSpaceBuilder(phase='phase_4')
        n = sb.get_n_params()
        assert n == 19, f"Phase 4 should have 19 params (core signal), got {n}"
        
        names = sb.get_param_names()
        assert all(n.startswith('signal_classifier.') for n in names), \
            f"All Phase 4 params should be signal_classifier.*: {names}"
    
    def test_phase_5_signal_refinement(self):
        """Phase 5 should have 28 signal_classifier.* params (Refinement).
        v9.0: +2 base_bias params (bias_strength, damping_ratio).
        v2.3: +1 base_bias.dead_zone."""
        sb = SearchSpaceBuilder(phase='phase_5')
        n = sb.get_n_params()
        assert n == 28, f"Phase 5 should have 28 params (refinement + base_bias), got {n}"
        
        names = sb.get_param_names()
        assert all(n.startswith('signal_classifier.') for n in names), \
            f"All Phase 5 params should be signal_classifier.*: {names}"
    
    def test_phase_5_no_overlap_with_phase_4(self):
        """Phase 4 and Phase 5 should have zero param overlap."""
        sb4 = SearchSpaceBuilder(phase='phase_4')
        sb5 = SearchSpaceBuilder(phase='phase_5')
        overlap = set(sb4.get_param_names()) & set(sb5.get_param_names())
        assert len(overlap) == 0, \
            f"Phase 4 and Phase 5 must have no overlapping params: {overlap}"
    
    def test_phase_6_context_rules(self):
        """Phase 6 should have 18 signal_classifier.context.* params (Context Rules).
        v2.2: Phase 6 is now Context Rules Fine-Tuning.
        v2.3: +5 params (D7 slope thresholds + divergence, D8 neut_push)."""
        sb = SearchSpaceBuilder(phase='phase_6')
        names = sb.get_param_names()
        n = sb.get_n_params()
        
        assert n == 18, f"Phase 6 should have 18 params (context rules), got {n}"
        assert all(n.startswith('signal_classifier.') for n in names), \
            f"All Phase 6 params should be signal_classifier.*: {names}"
    
    def test_phase_7_pr_signal_coupling(self):
        """Phase 7 should have 5 signal_classifier.* params (PR↔Signal coupling).
        v2.2: Old Phase 6 PR coupling → Phase 7."""
        sb = SearchSpaceBuilder(phase='phase_7')
        names = sb.get_param_names()
        n = sb.get_n_params()
        
        assert n == 5, f"Phase 7 should have 5 params, got {n}"
        assert all(n.startswith('signal_classifier.') for n in names), \
            f"All Phase 7 params should be signal_classifier.*: {names}"
    
    def test_phase_7_has_all_pr_delta_params(self):
        """Phase 7 should include all 4 pr_delta coupling params + hysteresis.strength."""
        sb = SearchSpaceBuilder(phase='phase_7')
        names = sb.get_param_names()
        
        expected = {
            'signal_classifier.pr_delta.sensitivity',
            'signal_classifier.pr_delta.bull_share',
            'signal_classifier.pr_delta.bear_share',
            'signal_classifier.pr_delta.neut_share',
            'signal_classifier.hysteresis.strength',
        }
        assert set(names) == expected, \
            f"Phase 7 params mismatch. Expected: {expected}, got: {set(names)}"
    
    def test_phase_6_no_duplicate_with_phase_3(self):
        """Phase 6 must NOT have any param name duplicated from Phase 3."""
        sb3 = SearchSpaceBuilder(phase='phase_3')
        sb6 = SearchSpaceBuilder(phase='phase_6')
        overlap = set(sb3.get_param_names()) & set(sb6.get_param_names())
        assert len(overlap) == 0, \
            f"Phase 6 has duplicate params from Phase 3: {overlap}"
    
    def test_phase_6_no_duplicate_with_phase_4(self):
        """Phase 6 must NOT have any param name duplicated from Phase 4."""
        sb4 = SearchSpaceBuilder(phase='phase_4')
        sb6 = SearchSpaceBuilder(phase='phase_6')
        overlap = set(sb4.get_param_names()) & set(sb6.get_param_names())
        assert len(overlap) == 0, \
            f"Phase 6 has duplicate params from Phase 4: {overlap}"
    
    def test_phase_7_no_duplicate_with_phase_6(self):
        """Phase 7 must NOT have any param name duplicated from Phase 6."""
        sb6 = SearchSpaceBuilder(phase='phase_6')
        sb7 = SearchSpaceBuilder(phase='phase_7')
        overlap = set(sb6.get_param_names()) & set(sb7.get_param_names())
        assert len(overlap) == 0, \
            f"Phase 7 has duplicate params from Phase 6: {overlap}"
    
    def test_phase_3_new_params(self):
        """Phase 3 should have 20 params after adding 4 new P1 params."""
        sb = SearchSpaceBuilder(phase='phase_3')
        n = sb.get_n_params()
        assert n == 20, f"Phase 3 should have 20 params, got {n}"
    
    def test_phase_1_to_config(self):
        """Phase 1 params should generate score_functions config overrides."""
        sb = SearchSpaceBuilder(phase='phase_1')
        
        # Create mock params
        mock_params = {}
        for name, defn in sb.param_defs.items():
            if defn.get('type') == 'float':
                mock_params[name] = (defn['low'] + defn['high']) / 2
            elif defn.get('type') == 'int':
                mock_params[name] = (defn['low'] + defn['high']) // 2
        
        config = sb.to_config(mock_params)
        assert 'score_functions' in config, \
            "Phase 1 should produce score_functions config overrides"
    
    def test_phase_2_to_config(self):
        """Phase 2 params should generate screener config overrides."""
        sb = SearchSpaceBuilder(phase='phase_2')
        
        mock_params = {}
        for name, defn in sb.param_defs.items():
            if defn.get('type') == 'float':
                mock_params[name] = (defn['low'] + defn['high']) / 2
            elif defn.get('type') == 'int':
                mock_params[name] = (defn['low'] + defn['high']) // 2
        
        config = sb.to_config(mock_params)
        assert 'screener' in config, \
            "Phase 2 should produce screener config overrides"
    
    def test_phase_3_to_config(self):
        """Phase 3 params should generate penalty_reward config overrides."""
        sb = SearchSpaceBuilder(phase='phase_3')
        
        mock_params = {}
        for name, defn in sb.param_defs.items():
            if defn.get('type') == 'float':
                mock_params[name] = (defn['low'] + defn['high']) / 2
            elif defn.get('type') == 'int':
                mock_params[name] = (defn['low'] + defn['high']) // 2
        
        config = sb.to_config(mock_params)
        assert 'penalty_reward' in config, \
            "Phase 3 should produce penalty_reward config overrides"
    
    def test_phase_4_to_config(self):
        """Phase 4 params should generate signal_classifier config overrides."""
        sb = SearchSpaceBuilder(phase='phase_4')
        
        mock_params = {}
        for name, defn in sb.param_defs.items():
            if defn.get('type') == 'float':
                mock_params[name] = (defn['low'] + defn['high']) / 2
            elif defn.get('type') == 'int':
                mock_params[name] = (defn['low'] + defn['high']) // 2
        
        config = sb.to_config(mock_params)
        assert 'signal_classifier' in config, \
            "Phase 4 should produce signal_classifier config overrides"
    
    def test_phase_8_structural_context(self):
        """Phase 8 should have 21 signal_classifier.* params (Structural Context).
        v2.3: New phase covering Positional Awareness, R/R Gate, Fibonacci Context."""
        sb = SearchSpaceBuilder(phase='phase_8')
        names = sb.get_param_names()
        n = sb.get_n_params()
        
        assert n == 21, f"Phase 8 should have 21 params, got {n}"
        assert all(n.startswith('signal_classifier.') for n in names), \
            f"All Phase 8 params should be signal_classifier.*: {names}"
    
    def test_phase_8_no_overlap_with_phase_5(self):
        """Phase 8 and Phase 5 should have zero param overlap."""
        sb5 = SearchSpaceBuilder(phase='phase_5')
        sb8 = SearchSpaceBuilder(phase='phase_8')
        overlap = set(sb5.get_param_names()) & set(sb8.get_param_names())
        assert len(overlap) == 0, \
            f"Phase 8 and Phase 5 must have no overlapping params: {overlap}"
    
    def test_phase_8_no_overlap_with_phase_6(self):
        """Phase 8 and Phase 6 should have zero param overlap."""
        sb6 = SearchSpaceBuilder(phase='phase_6')
        sb8 = SearchSpaceBuilder(phase='phase_8')
        overlap = set(sb6.get_param_names()) & set(sb8.get_param_names())
        assert len(overlap) == 0, \
            f"Phase 8 and Phase 6 must have no overlapping params: {overlap}"
    
    def test_phase_dimensions_reasonable(self):
        """All phases should have ≤ 30 params (TPE efficiency threshold).
        v9.0: Raised from 25→30; Phase 5 at 28 is well within range."""
        for phase in ['phase_1', 'phase_2', 'phase_3', 'phase_4', 'phase_5', 'phase_6', 'phase_7', 'phase_8']:
            sb = SearchSpaceBuilder(phase=phase)
            n = sb.get_n_params()
            assert n <= 30, \
                f"{phase} has {n} params — exceeds TPE efficiency threshold of 30"


# =========================================================================
# Phase-specific Startup Trials Tests
# =========================================================================

class TestPhaseStartupTrials:
    """Test phase-specific startup trial configuration."""
    
    def test_phase_startup_overrides_exist(self):
        """Config should have phase_startup_overrides in study settings."""
        sb = SearchSpaceBuilder(phase='phase_1')
        study_cfg = sb.get_study_config()
        
        overrides = study_cfg.get('phase_startup_overrides', {})
        assert len(overrides) > 0, \
            "study.phase_startup_overrides should be configured"
    
    def test_all_phases_have_startup_override(self):
        """Each phase should have a configured startup trial count."""
        sb = SearchSpaceBuilder(phase='phase_1')
        study_cfg = sb.get_study_config()
        overrides = study_cfg.get('phase_startup_overrides', {})
        
        for phase in ['phase_1', 'phase_2', 'phase_3', 'phase_4', 'phase_5', 'phase_6', 'phase_7', 'phase_8']:
            assert phase in overrides, \
                f"{phase} should have a startup trial override"
            assert isinstance(overrides[phase], int), \
                f"{phase} startup should be int, got {type(overrides[phase])}"
    
    def test_startup_proportional_to_dimensions(self):
        """Higher-dim phases should have more startup trials."""
        sb = SearchSpaceBuilder(phase='phase_1')
        study_cfg = sb.get_study_config()
        overrides = study_cfg.get('phase_startup_overrides', {})
        
        # Phase 4 or 5 (20+ dims each) should have more startup than Phase 7 (5 dims)
        assert overrides.get('phase_4', 0) > overrides.get('phase_7', 0), \
            "Phase 4 (more params) should have more startup trials than Phase 7"
        assert overrides.get('phase_5', 0) > overrides.get('phase_7', 0), \
            "Phase 5 (more params) should have more startup trials than Phase 7"


# =========================================================================
# Phase 5 Constraint Tests
# =========================================================================

class TestPhase7Constraints:
    """Test Phase 7 cross-layer params (no sum-to-one in Phase 7 v2.2)."""
    
    def test_phase_7_samples_successfully(self):
        """Phase 7 should sample all 5 PR↔Signal coupling params."""
        sb = SearchSpaceBuilder(phase='phase_7')
        
        study = optuna.create_study(direction='maximize')
        
        def objective(trial):
            try:
                params = sb.sample(trial)
                
                # Phase 7 v2.2 has only signal_classifier.* params
                assert 'screener.default_weights.trend' not in params, \
                    "Phase 7 should NOT have screener.default_weights params"
                
                # Should have all PR delta coupling params
                assert 'signal_classifier.pr_delta.sensitivity' in params
                assert 'signal_classifier.pr_delta.bull_share' in params
                assert 'signal_classifier.pr_delta.bear_share' in params
                assert 'signal_classifier.pr_delta.neut_share' in params
                assert 'signal_classifier.hysteresis.strength' in params
                
                return 0.0
            except optuna.TrialPruned:
                raise
        
        study.optimize(objective, n_trials=5, catch=(ValueError,))
        completed = [t for t in study.trials 
                     if t.state == optuna.trial.TrialState.COMPLETE]
        assert len(completed) > 0, "At least 1 Phase 7 trial should complete"
    
    def test_signal_threshold_ordering_enforced(self):
        """Trials violating strong >= moderate >= weak must be pruned."""
        sb = SearchSpaceBuilder(phase='phase_4')
        study = optuna.create_study(direction='maximize')
        
        def objective(trial):
            params = sb.sample(trial)
            # If we get here, ordering must be valid
            strong = params.get('signal_classifier.signal_thresholds.strong.p_min')
            moderate = params.get('signal_classifier.signal_thresholds.moderate.p_min')
            weak = params.get('signal_classifier.signal_thresholds.weak.p_min')
            if strong is not None and moderate is not None and weak is not None:
                assert strong >= moderate >= weak, \
                    f"Ordering violated: strong={strong}, moderate={moderate}, weak={weak}"
            return 0.0
        
        study.optimize(objective, n_trials=30, catch=(optuna.TrialPruned, ValueError))
        completed = [t for t in study.trials 
                     if t.state == optuna.trial.TrialState.COMPLETE]
        assert len(completed) > 0, "At least 1 Phase 4 trial should complete with valid ordering"


# =========================================================================
# Config Merge Tests
# =========================================================================

class TestConfigMerge:
    """Test deep merge utility for prior + trial configs."""
    
    def test_deep_merge_basic(self):
        """Deep merge should recursively merge dicts."""
        base = {'a': {'b': 1, 'c': 2}, 'd': 3}
        override = {'a': {'b': 10, 'e': 5}, 'f': 6}
        
        result = _deep_merge(base, override)
        
        assert result['a']['b'] == 10    # Overridden
        assert result['a']['c'] == 2     # Preserved from base
        assert result['a']['e'] == 5     # New key from override
        assert result['d'] == 3          # Preserved from base
        assert result['f'] == 6          # New key from override
    
    def test_deep_merge_non_mutating(self):
        """Deep merge should not mutate the input dicts."""
        base = {'a': {'b': 1}}
        override = {'a': {'c': 2}}
        
        result = _deep_merge(base, override)
        
        assert 'c' not in base['a']     # Base should not be modified
        assert 'b' not in override['a'] # Override should not be modified
    
    def test_prior_plus_trial_merge(self):
        """Merging prior (Phase 1+2) + trial (Phase 3) configs."""
        prior_config = {
            'screener': {
                'default_weights': {'trend': 0.35, 'momentum': 0.30,
                                    'volume': 0.20, 'volatility': 0.15},
            },
            'score_functions': {
                'trend': {'weights': {'position': 0.25}},
            },
        }
        
        trial_config = {
            'penalty_reward': {
                'extension': {'upside': {'max_penalty': 30}},
            },
        }
        
        merged = _deep_merge(prior_config, trial_config)
        
        # Prior configs preserved
        assert merged['screener']['default_weights']['trend'] == 0.35
        assert merged['score_functions']['trend']['weights']['position'] == 0.25
        
        # Trial config added
        assert merged['penalty_reward']['extension']['upside']['max_penalty'] == 30


# =========================================================================
# Phase Metric Overrides Tests
# =========================================================================

class TestPhaseMetricOverrides:
    """Test that phase-specific metric weights are loaded correctly."""
    
    def test_phase_3_metric_weights(self):
        """Phase 3 should have metric overrides including IC weight for ranking quality."""
        sb = SearchSpaceBuilder(phase='phase_3')
        phase_overrides = sb.optimizer_config.get(
            'metrics', {}
        ).get('phase_overrides', {}).get('phase_3', {})
        
        assert len(phase_overrides) > 0, \
            "Phase 3 should have metric overrides"
        # v2.2: Phase 3 emphasizes sharpe + IC for ranking quality + robustness
        assert phase_overrides.get('sharpe_ratio', 0) >= 0.20, \
            "Phase 3 should prioritize sharpe_ratio"
        assert phase_overrides.get('information_coefficient', 0) >= 0.05, \
            "Phase 3 should have IC weight >= 0.05"
        total = sum(phase_overrides.values())
        assert abs(total - 1.0) < 0.01, \
            f"Phase 3 metric weights should sum to 1.0, got {total}"
    
    def test_phase_4_metric_weights(self):
        """Phase 4 should include signal-based metrics at 50% total."""
        sb = SearchSpaceBuilder(phase='phase_4')
        phase_overrides = sb.optimizer_config.get(
            'metrics', {}
        ).get('phase_overrides', {}).get('phase_4', {})
        
        assert 'signal_precision' in phase_overrides, \
            "Phase 4 should have signal_precision weight"
        assert 'signal_confidence_calibration' in phase_overrides, \
            "Phase 4 should have signal_confidence_calibration weight"
        
        signal_total = (
            phase_overrides.get('signal_precision', 0) +
            phase_overrides.get('signal_confidence_calibration', 0)
        )
        assert signal_total >= 0.40, \
            f"Phase 4 signal metrics should sum to >= 0.40, got {signal_total}"
    
    def test_phase_6_metric_weights(self):
        """Phase 6 should have balanced metric weights."""
        sb = SearchSpaceBuilder(phase='phase_6')
        phase_overrides = sb.optimizer_config.get(
            'metrics', {}
        ).get('phase_overrides', {}).get('phase_6', {})
        
        assert len(phase_overrides) > 0, "Phase 6 should have metric overrides"
        
        total = sum(phase_overrides.values())
        assert abs(total - 1.0) < 0.01, \
            f"Phase 6 metric weights should sum to 1.0, got {total}"

    def test_phase_metric_weights_use_registered_metrics(self):
        """All YAML metric overrides must reference registered metrics."""
        sb = SearchSpaceBuilder(phase='phase_8')
        phase_overrides = sb.optimizer_config.get(
            'metrics', {}
        ).get('phase_overrides', {})

        known_metrics = set(MetricCalculator()._METRIC_RANGES)
        for phase_name, weights in phase_overrides.items():
            assert set(weights).issubset(known_metrics), (
                f"{phase_name} contains unknown metrics: "
                f"{sorted(set(weights) - known_metrics)}"
            )
    
    def test_metric_config_override_applied(self):
        """MetricConfig should be updated when phase overrides exist."""
        base_config = MetricConfig(
            metric_weights={
                'sharpe_ratio': 0.40,
                'hit_rate': 0.30,
                'top_quintile_return': 0.20,
                'max_drawdown_penalty': 0.10,
            }
        )
        
        # Simulate what ObjectiveFunction.__init__ does
        sb = SearchSpaceBuilder(phase='phase_3')
        phase_overrides = sb.optimizer_config.get(
            'metrics', {}
        ).get('phase_overrides', {}).get('phase_3', {})
        
        if phase_overrides:
            base_config.metric_weights = {
                **base_config.metric_weights,
                **phase_overrides,
            }
        
        # v2.2: max_drawdown_penalty from phase_3 override is 0.05
        assert base_config.metric_weights['max_drawdown_penalty'] == 0.05
    
    def test_phase_1_has_override(self):
        """Phase 1 (Score Internals) should have metric overrides (v2.2)."""
        sb = SearchSpaceBuilder(phase='phase_1')
        phase_overrides = sb.optimizer_config.get(
            'metrics', {}
        ).get('phase_overrides', {}).get('phase_1', {})
        
        # v2.2: All phases now have overrides emphasizing IC+LS for ranking
        assert len(phase_overrides) > 0, \
            "Phase 1 should have metric overrides (v2.2)"
        total = sum(phase_overrides.values())
        assert abs(total - 1.0) < 0.01, \
            f"Phase 1 metric weights should sum to 1.0, got {total}"
    
    def test_phase_2_has_override(self):
        """Phase 2 (Weights + Regime) should have metric overrides (v2.2)."""
        sb = SearchSpaceBuilder(phase='phase_2')
        phase_overrides = sb.optimizer_config.get(
            'metrics', {}
        ).get('phase_overrides', {}).get('phase_2', {})
        
        # v2.2: All phases now have overrides emphasizing IC+LS for ranking
        assert len(phase_overrides) > 0, \
            "Phase 2 should have metric overrides (v2.2)"
        total = sum(phase_overrides.values())
        assert abs(total - 1.0) < 0.01, \
            f"Phase 2 metric weights should sum to 1.0, got {total}"


# =========================================================================
# ScoringEngine Override Tests
# =========================================================================

class TestScoringEngineOverrides:
    """Test ScoringEngine with penalty_reward and signal_classifier overrides."""
    
    @pytest.fixture
    def sample_indicators(self):
        """Minimal indicators for scoring."""
        return {
            'rsi': 55.0, 'mfi': 52.0, 'adx': 28.0,
            'plus_di': 22.0, 'minus_di': 18.0,
            'atr_pct': 2.5, 'volume_ratio': 1.2,
            'clv': 0.3, 'macd_histogram': 0.15,
            'vwap': 25000, 'relative_strength': 1.05,
            'distance_to_resistance': 5.0, 'risk_reward_ratio': 2.5,
            'poc': 24800, 'poc_slope': 0.1, 'vah': 25200, 'val': 24400,
            'z_score_poc': 0.5, 'z_score_vah': -0.3, 'z_score_val': 1.2,
            'extension_direction': 'NEUTRAL',
            'msb_type': 'NONE', 'structure_bias': 'NEUTRAL',
            'current_zone': 'NEUTRAL', 'zone_test_score': 55,
            'sweep_type': 'NONE', 'sweep_confirmed': False,
            'vcp_detected': False, 'vcp_confidence': 0,
            'vcp_pivot_price': 0, 'vcp_tightness_last': 100.0,
            'pocket_pivot_detected': False, 'pocket_pivot_confidence': 0,
            'stage': 2, 'stage_name': 'MARKUP', 'stage_confidence': 75,
            'stage_transition_signal': '', 'stage_confirmed': True,
            'stage_confirmation_days': 10, 'stage_probabilities': None,
            'industry_flow': 5.0, 'industry_flow_5d_trend': 1.0,
            'lvn_zones': [], 'volume_ratio_3d_avg': 1.1,
            'rsi_divergence': 'NONE',
        }
    
    def test_penalty_reward_override(self, sample_indicators):
        """ScoringEngine with penalty_reward overrides should work (Phase 3)."""
        engine = ScoringEngine(config_overrides={
            'penalty_reward': {
                'extension': {
                    'upside': {'max_penalty': 40},
                },
            },
        })
        
        result = engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=sample_indicators,
            close=25000, prev_close=24800,
        )
        
        assert 0 <= result.total_score <= 100
        assert isinstance(result.signal, str)
    
    def test_signal_classifier_override(self, sample_indicators):
        """ScoringEngine with signal_classifier overrides should work (Phase 4)."""
        engine = ScoringEngine(config_overrides={
            'signal_classifier': {
                'temperature': 8.0,
                'weights': {
                    'trend_bull': 0.30,
                    'momentum_bull': 0.25,
                },
            },
        })
        
        result = engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=sample_indicators,
            close=25000, prev_close=24800,
        )
        
        assert 0 <= result.total_score <= 100
        # Signal probabilities should still sum to ~1
        prob_sum = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(prob_sum - 1.0) < 0.01
    
    def test_combined_overrides(self, sample_indicators):
        """ScoringEngine with overrides from multiple layers (Phase 5 style)."""
        engine = ScoringEngine(config_overrides={
            'screener': {
                'default_weights': {
                    'trend': 0.35, 'momentum': 0.30,
                    'volume': 0.20, 'volatility': 0.15,
                },
            },
            'penalty_reward': {
                'extension': {'upside': {'max_penalty': 35}},
            },
            'signal_classifier': {
                'temperature': 10.0,
            },
        })
        
        result = engine.compute_from_snapshot(
            symbol='FPT', date='2024-08-01',
            indicators=sample_indicators,
            close=120000, prev_close=119000,
        )
        
        assert 0 <= result.total_score <= 100
        assert isinstance(result.signal, str)


# =========================================================================
# Derived Weights Roundtrip Tests (Bug fix verification)
# =========================================================================

class TestDerivedWeightsInConfig:
    """
    Verify that derived weights are included when converting
    Optuna best.params → YAML config overrides.
    
    Bug: Optuna best.params only contains suggest_*'d values.
    Derived weights (e.g. volatility = 1 - trend - momentum - volume)
    were silently dropped, causing production weights to not sum to 1.0.
    """
    
    def test_phase_1_derived_weights_added(self):
        """Phase 1: get_all_params_with_derived should add score func derived."""
        sb = SearchSpaceBuilder(phase='phase_1')
        
        # Simulate Optuna best.params (only suggest_*'d values, no derived)
        optuna_params = {
            'score_functions.trend.weights.position': 0.25,
            'score_functions.trend.weights.crossover': 0.20,
            'score_functions.trend.weights.distance': 0.25,
            # strength is MISSING — this is what get_all_params_with_derived fixes
        }
        
        full = sb.get_all_params_with_derived(optuna_params)
        
        # Derived weight should be present
        assert 'score_functions.trend.weights.strength' in full
        assert abs(full['score_functions.trend.weights.strength'] - 0.30) < 0.001
    
    def test_phase_2_derived_weights_added(self):
        """Phase 2: get_all_params_with_derived should add screener derived."""
        sb = SearchSpaceBuilder(phase='phase_2')
        
        optuna_params = {
            'screener.default_weights.trend': 0.35,
            'screener.default_weights.momentum': 0.30,
            'screener.default_weights.volume': 0.20,
            # volatility is MISSING
        }
        
        full = sb.get_all_params_with_derived(optuna_params)
        
        assert 'screener.default_weights.volatility' in full
        assert abs(full['screener.default_weights.volatility'] - 0.15) < 0.001
    
    def test_derived_weights_sum_to_one(self):
        """All constraint groups should sum to 1.0 after adding derived."""
        sb = SearchSpaceBuilder(phase='phase_2')
        
        optuna_params = {
            'screener.default_weights.trend': 0.35,
            'screener.default_weights.momentum': 0.30,
            'screener.default_weights.volume': 0.20,
        }
        
        full = sb.get_all_params_with_derived(optuna_params)
        
        total = (
            full['screener.default_weights.trend'] +
            full['screener.default_weights.momentum'] +
            full['screener.default_weights.volume'] +
            full['screener.default_weights.volatility']
        )
        assert abs(total - 1.0) < 0.001, f"Weights should sum to 1.0, got {total}"
    
    def test_to_config_includes_derived(self):
        """to_config should include derived weights in nested output."""
        sb = SearchSpaceBuilder(phase='phase_2')
        
        optuna_params = {
            'screener.default_weights.trend': 0.35,
            'screener.default_weights.momentum': 0.30,
            'screener.default_weights.volume': 0.20,
        }
        
        full = sb.get_all_params_with_derived(optuna_params)
        config = sb.to_config(full)
        
        weights = config['screener']['default_weights']
        assert 'volatility' in weights, "Derived weight should be in config"
        assert abs(weights['volatility'] - 0.15) < 0.001
    
    def test_phase_6_multi_phase_prior_params(self):
        """Phase 6: derived weights from multi-phase prior_params."""
        sb = SearchSpaceBuilder(phase='phase_6')
        
        # prior_params from phases 1 + 2 + 3 + 4
        prior_params = {
            # Phase 2 params (missing derived volatility)
            'screener.default_weights.trend': 0.35,
            'screener.default_weights.momentum': 0.25,
            'screener.default_weights.volume': 0.25,
            # Phase 3 param
            'penalty_reward.extension.upside.max_penalty': 30.0,
            # Phase 4 param
            'signal_classifier.temperature': 12.0,
        }
        
        full = sb.get_all_params_with_derived(prior_params)
        config = sb.to_config(full)
        
        # Phase 2: derived volatility should be present
        assert 'volatility' in config['screener']['default_weights']
        assert abs(config['screener']['default_weights']['volatility'] - 0.15) < 0.001
        
        # Phase 3: penalty_reward should be preserved
        assert config['penalty_reward']['extension']['upside']['max_penalty'] == 30.0
        
        # Phase 4: signal_classifier should be preserved
        assert config['signal_classifier']['temperature'] == 12.0
    
    def test_no_derived_when_params_incomplete(self):
        """Should NOT add derived if sampled params are incomplete."""
        sb = SearchSpaceBuilder(phase='phase_2')
        
        # Only trend is present — not enough to compute derived
        partial_params = {
            'screener.default_weights.trend': 0.35,
        }
        
        full = sb.get_all_params_with_derived(partial_params)
        
        # Derived should NOT be added (need all 3: trend, momentum, volume)
        assert 'screener.default_weights.volatility' not in full
    
    def test_does_not_mutate_input(self):
        """get_all_params_with_derived should not mutate input dict."""
        sb = SearchSpaceBuilder(phase='phase_2')
        
        original = {
            'screener.default_weights.trend': 0.35,
            'screener.default_weights.momentum': 0.30,
            'screener.default_weights.volume': 0.20,
        }
        original_copy = dict(original)
        
        sb.get_all_params_with_derived(original)
        
        assert original == original_copy, "Input dict should not be mutated"
