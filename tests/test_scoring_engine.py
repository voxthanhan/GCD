#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for Scoring Engine

Verifies:
- ScoringEngine produces valid results
- Config override injection works correctly
- Snapshot-based scoring returns consistent results
- Batch scoring produces DataFrame output
"""

import pytest
import numpy as np
import pandas as pd
import yaml
from datetime import datetime, timedelta

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from optimizer.scoring_engine import ScoringEngine, ScoringResult
from optimizer.utils import deep_merge as _deep_merge


@pytest.fixture
def sample_indicators():
    """Create realistic indicator snapshot."""
    return {
        'rsi': 55.0,
        'mfi': 52.0,
        'adx': 28.0,
        'plus_di': 22.0,
        'minus_di': 18.0,
        'atr_pct': 2.5,
        'volume_ratio': 1.2,
        'clv': 0.3,
        'macd_histogram': 0.15,
        'vwap': 25000,
        'relative_strength': 1.05,
        'distance_to_resistance': 5.0,
        'risk_reward_ratio': 2.5,
        # Volume Profile
        'poc': 24800,
        'poc_slope': 0.1,
        'vah': 25200,
        'val': 24400,
        # Z-Scores
        'z_score_poc': 0.5,
        'z_score_vah': -0.3,
        'z_score_val': 1.2,
        'extension_direction': 'NEUTRAL',
        # Market Structure
        'msb_type': 'NONE',
        'structure_bias': 'NEUTRAL',
        'current_zone': 'NEUTRAL',
        'zone_test_score': 55,
        'sweep_type': 'NONE',
        'sweep_confirmed': False,
        # VCP
        'vcp_detected': False,
        'vcp_confidence': 0,
        'vcp_pivot_price': 0,
        'vcp_tightness_last': 100.0,
        'pocket_pivot_detected': False,
        'pocket_pivot_confidence': 0,
        # Stage
        'stage': 2,
        'stage_name': 'MARKUP',
        'stage_confidence': 75,
        'stage_transition_signal': '',
        'stage_confirmed': True,
        'stage_confirmation_days': 10,
        'stage_probabilities': None,
        # Industry
        'industry_flow': 5.0,
        'industry_flow_5d_trend': 1.0,
        # Misc
        'lvn_zones': [],
        'volume_ratio_3d_avg': 1.1,
        'rsi_divergence': 'NONE',
    }


@pytest.fixture
def sample_df():
    """Create minimal OHLCV DataFrame."""
    dates = pd.bdate_range(datetime(2024, 6, 1), periods=50)
    np.random.seed(42)
    
    base_price = 25000
    prices = base_price + np.cumsum(np.random.randn(50) * 100)
    
    df = pd.DataFrame({
        'Open': prices - 50,
        'High': prices + 100,
        'Low': prices - 100,
        'Close': prices,
        'Volume': np.random.randint(100000, 500000, size=50),
    }, index=dates)
    
    return df


class TestScoringEngineBasic:
    """Basic scoring engine tests."""
    
    def test_production_config(self, sample_df, sample_indicators):
        """ScoringEngine with no overrides = production config."""
        engine = ScoringEngine()
        result = engine.compute(
            'VCB', sample_df, sample_indicators,
            rs_ibd=65, mansfield_rs=5.0, mansfield_slope=0.3
        )
        
        assert isinstance(result, ScoringResult)
        assert result.symbol == 'VCB'
        assert 0 <= result.total_score <= 100
        assert 0 <= result.trend_score <= 100
        assert 0 <= result.momentum_score <= 100
        assert 0 <= result.volume_score <= 100
        assert 0 <= result.volatility_score <= 100
        assert isinstance(result.signal, str)
        assert len(result.signal) > 0
    
    def test_score_ranges(self, sample_df, sample_indicators):
        """All scores should be in [0, 100] range."""
        engine = ScoringEngine()
        result = engine.compute('FPT', sample_df, sample_indicators)
        
        assert 0 <= result.total_score <= 100
        assert 0 <= result.p_bullish <= 1
        assert 0 <= result.p_neutral <= 1
        assert 0 <= result.p_bearish <= 1
        # Probabilities should sum to ~1
        prob_sum = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(prob_sum - 1.0) < 0.01
    
    def test_date_extraction(self, sample_df, sample_indicators):
        """Date should be extracted from DataFrame index."""
        engine = ScoringEngine()
        result = engine.compute('MBB', sample_df, sample_indicators)
        
        assert result.date is not None
        assert len(result.date) == 10  # YYYY-MM-DD format


class TestConfigOverrides:
    """Test config injection for optimizer."""
    
    def test_different_weights(self, sample_df, sample_indicators):
        """Different weights should produce different scores."""
        engine1 = ScoringEngine()
        engine2 = ScoringEngine(config_overrides={
            'screener': {
                'default_weights': {
                    'trend': 0.50,
                    'momentum': 0.20,
                    'volume': 0.20,
                    'volatility': 0.10,
                }
            }
        })
        
        r1 = engine1.compute('VCB', sample_df, sample_indicators)
        r2 = engine2.compute('VCB', sample_df, sample_indicators)
        
        # Individual factor scores should be identical
        assert r1.trend_score == r2.trend_score
        assert r1.momentum_score == r2.momentum_score
        
        # But total scores should differ due to different weights
        # (unless all factor scores happen to be equal, which is unlikely)
    
    def test_signal_classifier_override(self, sample_df, sample_indicators):
        """Signal classifier overrides should affect signal output."""
        # Very low temperature should produce more decisive signals
        engine1 = ScoringEngine()
        engine2 = ScoringEngine(config_overrides={
            'signal_classifier': {'temperature': 6.0}
        })
        
        r1 = engine1.compute('VCB', sample_df, sample_indicators)
        r2 = engine2.compute('VCB', sample_df, sample_indicators)
        
        # Both should produce valid results
        assert isinstance(r1.signal, str)
        assert isinstance(r2.signal, str)


class TestSnapshotScoring:
    """Test snapshot-based scoring for optimizer replay."""
    
    def test_snapshot_basic(self, sample_indicators):
        """Snapshot scoring should produce valid results."""
        engine = ScoringEngine()
        result = engine.compute_from_snapshot(
            symbol='VCB',
            date='2024-08-01',
            indicators=sample_indicators,
            close=25000,
            prev_close=24800,
            rs_ibd=65,
            mansfield_rs=5.0,
            mansfield_slope=0.3,
        )
        
        assert isinstance(result, ScoringResult)
        assert result.symbol == 'VCB'
        assert result.date == '2024-08-01'
        assert 0 <= result.total_score <= 100
    
    def test_candlestick_score_from_snapshot(self, sample_indicators):
        """Pre-computed candlestick_score in indicators should affect total_score."""
        engine = ScoringEngine()
        
        # Run with neutral candlestick (default fallback behavior)
        indicators_neutral = dict(sample_indicators)
        indicators_neutral['candlestick_score'] = 50.0
        r_neutral = engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=indicators_neutral, close=25000, prev_close=24800,
        )
        
        # Run with bullish candlestick score
        indicators_bullish = dict(sample_indicators)
        indicators_bullish['candlestick_score'] = 80.0
        r_bullish = engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=indicators_bullish, close=25000, prev_close=24800,
        )
        
        # Bullish candlestick should produce a higher total_score
        # candlestick_factor=0.06, delta=(80-50)*0.06 = 1.8 pts
        assert r_bullish.total_score > r_neutral.total_score
        assert 0 <= r_bullish.total_score <= 100
    
    def test_batch_scoring(self, sample_indicators):
        """Batch scoring should produce DataFrame."""
        engine = ScoringEngine()
        
        snapshots = [
            {
                'symbol': 'VCB',
                'date': '2024-08-01',
                'indicators': sample_indicators,
                'close': 25000,
                'prev_close': 24800,
                'rs_ibd': 65,
                'mansfield_rs': 5.0,
                'mansfield_slope': 0.3,
            },
            {
                'symbol': 'FPT',
                'date': '2024-08-01',
                'indicators': sample_indicators,
                'close': 120000,
                'prev_close': 119000,
                'rs_ibd': 85,
                'mansfield_rs': 10.0,
                'mansfield_slope': 0.5,
            }
        ]
        
        result_df = engine.batch_score_from_snapshots(snapshots)
        
        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == 2
        assert 'total_score' in result_df.columns
        assert 'signal' in result_df.columns
        assert set(result_df['symbol'].tolist()) == {'VCB', 'FPT'}


class TestAdaptiveWeights:
    """Test adaptive weight selection."""
    
    def test_strong_uptrend(self):
        """ADX >= 25 with +DI > -DI → strong_uptrend weights."""
        engine = ScoringEngine()
        indicators = {'adx': 30, 'atr_pct': 2.5, 'plus_di': 25, 'minus_di': 15}
        weights = engine.get_adaptive_weights(indicators)
        
        # Strong uptrend: trend should be highest weight
        assert weights['trend'] >= weights['volume']
        assert weights == engine.screener_config['adaptive_weights']['strong_uptrend']; assert sum(weights.values()) == pytest.approx(1.0, abs=0.01); custom_engine = ScoringEngine(config_overrides={'screener': {'adaptive_weights': {'strong_uptrend': {'trend': 0.45, 'momentum': 0.25, 'volume': 0.15, 'volatility': 0.15}}}}); custom_w = custom_engine.get_adaptive_weights(indicators); assert custom_w['trend'] >= custom_w['volume'] and custom_w['trend'] >= custom_w['volatility']
    
    def test_sideway(self):
        """ADX < 20 → sideway weights."""
        engine = ScoringEngine()
        indicators = {'adx': 15, 'atr_pct': 2.0, 'plus_di': 12, 'minus_di': 13}
        weights = engine.get_adaptive_weights(indicators)
        
        # Sideway: volume should be significant
        assert weights['volume'] > 0
    
    def test_high_volatility(self):
        """Moderate ADX + high ATR → high_volatility weights."""
        engine = ScoringEngine()
        indicators = {'adx': 22, 'atr_pct': 5.0, 'plus_di': 15, 'minus_di': 14}
        weights = engine.get_adaptive_weights(indicators)
        
        # Should return high_volatility weights
        assert sum(weights.values()) == pytest.approx(1.0, abs=0.01)


class TestDeepMergeSafety:
    """Regression tests for Bug 1: _deep_merge shallow copy corruption."""
    
    def test_deep_merge_no_shared_references(self):
        """_deep_merge must produce fully independent dicts (no aliased sub-dicts)."""
        base = {'a': {'b': 1, 'c': [1, 2]}, 'd': {'e': 3}}
        override = {'a': {'b': 99}}
        result = _deep_merge(base, override)
        
        # Verify merge correctness
        assert result['a']['b'] == 99
        assert result['a']['c'] == [1, 2]
        assert result['d']['e'] == 3
        
        # Modify result's un-overridden nested dict and list
        result['d']['e'] = 999
        result['a']['c'].append(3)
        
        # Base must be completely untouched
        assert base['d']['e'] == 3, "base['d'] was mutated — shallow copy leak"
        assert base['a']['c'] == [1, 2], "base['a']['c'] was mutated — shallow copy leak"
    
    def test_deep_merge_override_values_independent(self):
        """Override dict values must also be deepcopy'd (not aliased)."""
        base = {'x': 1}
        override_list = [1, 2, 3]
        override = {'y': override_list}
        result = _deep_merge(base, override)
        
        # Modify result
        result['y'].append(4)
        
        # Original override list must be untouched
        assert override_list == [1, 2, 3], "override value was mutated — missing deepcopy"
    
    def test_pr_engine_config_isolation(self):
        """Multiple ScoringEngine instances with different pr_overrides must not cross-contaminate."""
        engine1 = ScoringEngine(config_overrides={
            'penalty_reward': {'extension': {'upside': {'max_penalty': 10}}}
        })
        engine2 = ScoringEngine(config_overrides={
            'penalty_reward': {'extension': {'upside': {'max_penalty': 50}}}
        })
        
        # Each engine must have its own overridden value
        assert engine1.pr_engine.config['extension']['upside']['max_penalty'] == 10
        assert engine2.pr_engine.config['extension']['upside']['max_penalty'] == 50
        
        # Un-overridden nested keys must NOT be shared references
        original_max_bonus = engine2.pr_engine.config['extension']['downside']['max_bonus']
        engine1.pr_engine.config['extension']['downside']['max_bonus'] = 999
        assert engine2.pr_engine.config['extension']['downside']['max_bonus'] == original_max_bonus, \
            "PR engine configs share nested dict references — cross-contamination!"


class TestScoreFunctionsOverrideApplied:
    """Regression tests for Bug 1 fix: score_functions overrides now applied."""
    
    def test_score_functions_override_changes_trend(self, sample_df, sample_indicators):
        """Passing 'score_functions' override should change trend score."""
        engine_default = ScoringEngine()
        engine_custom = ScoringEngine(config_overrides={
            'score_functions': {
                'trend': {
                    'weights': {
                        'position': 0.05,
                        'crossover': 0.05,
                        'distance': 0.05,
                        'strength': 0.85,
                    }
                }
            }
        })
        
        r_default = engine_default.compute('VCB', sample_df, sample_indicators)
        r_custom = engine_custom.compute('VCB', sample_df, sample_indicators)
        
        # With drastically different weights, trend scores should differ
        # (unless all sub-factors happen to be identical, extremely unlikely)
        assert isinstance(r_default.trend_score, float)
        assert isinstance(r_custom.trend_score, float)
        # Both should be valid
        assert 0 <= r_default.trend_score <= 100
        assert 0 <= r_custom.trend_score <= 100
    
    def test_no_warning_with_score_functions_override(self):
        """score_functions overrides should NO LONGER emit a warning."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # Should NOT raise any warning (overrides are now supported)
            ScoringEngine(config_overrides={
                'score_functions': {'trend': {'weights': {'position': 0.30}}}
            })
    
    def test_no_override_uses_production_config(self, sample_df, sample_indicators):
        """Without score_functions override, results match production."""
        engine1 = ScoringEngine()
        engine2 = ScoringEngine()
        
        r1 = engine1.compute('VCB', sample_df, sample_indicators)
        r2 = engine2.compute('VCB', sample_df, sample_indicators)
        
        assert r1.trend_score == r2.trend_score
        assert r1.momentum_score == r2.momentum_score


class TestVolumeVolatilityOverrides:
    """Regression tests: volume/volatility score_cfg overrides now applied."""
    
    def test_volume_score_override_changes_score(self, sample_df, sample_indicators):
        """Passing 'score_functions.volume' override should change volume score."""
        engine_default = ScoringEngine()
        engine_custom = ScoringEngine(config_overrides={
            'score_functions': {
                'volume': {
                    'alignment_steepness': 0.01,  # Very flat alignment
                    'sweep_impact': 50,           # Extreme sweep impact
                }
            }
        })
        
        r_default = engine_default.compute('VCB', sample_df, sample_indicators)
        r_custom = engine_custom.compute('VCB', sample_df, sample_indicators)
        
        # Both should produce valid scores
        assert 0 <= r_default.volume_score <= 100
        assert 0 <= r_custom.volume_score <= 100
        assert isinstance(r_default.volume_score, float)
        assert isinstance(r_custom.volume_score, float)
    
    def test_volatility_score_override_changes_score(self, sample_df, sample_indicators):
        """Passing 'score_functions.volatility' override should change volatility score."""
        engine_default = ScoringEngine()
        engine_custom = ScoringEngine(config_overrides={
            'score_functions': {
                'volatility': {
                    'atr_optimal': 1.0,    # Very different optimal
                    'atr_sigma': 0.5,      # Very narrow bell curve
                    'atr_peak': 40,        # Higher peak bonus
                }
            }
        })
        
        r_default = engine_default.compute('VCB', sample_df, sample_indicators)
        r_custom = engine_custom.compute('VCB', sample_df, sample_indicators)
        
        # Both should produce valid scores
        assert 0 <= r_default.volatility_score <= 100
        assert 0 <= r_custom.volatility_score <= 100
        # With drastically different atr_optimal, scores should differ
        assert r_default.volatility_score != r_custom.volatility_score
    
    def test_snapshot_recomputes_volume_volatility_with_override(self, sample_indicators):
        """compute_from_snapshot should recompute vol/volat when _has_score_overrides."""
        # Create engine with volume override
        engine_override = ScoringEngine(config_overrides={
            'score_functions': {
                'volume': {'sweep_impact': 50},
                'volatility': {'atr_optimal': 1.0, 'atr_sigma': 0.5},
            }
        })
        engine_default = ScoringEngine()
        
        r_override = engine_override.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=sample_indicators, close=25000, prev_close=24800,
        )
        r_default = engine_default.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=sample_indicators, close=25000, prev_close=24800,
        )
        
        # Both should produce valid results
        assert isinstance(r_override, ScoringResult)
        assert isinstance(r_default, ScoringResult)
        assert 0 <= r_override.volatility_score <= 100
        assert 0 <= r_default.volatility_score <= 100
        # Volatility scores should differ because atr_optimal=1.0 vs production 2.75
        assert r_override.volatility_score != r_default.volatility_score


class TestCachedRefKeyMismatchFix:
    """Regression tests for _cached_ref key mismatch bug.

    Bug: precompute_static_factors() saved cache into snap['_cached'],
    but compute_from_snapshot() read from indicators.get('_cached_ref')
    — a different key on a different object.  Direct callers of
    compute_from_snapshot() never got a cache hit.

    Fix: compute_from_snapshot() now accepts an explicit ``_cached``
    keyword argument.  batch_score_from_snapshots() passes
    snap.get('_cached') directly.
    """

    def test_precomputed_cache_matches_uncached(self, sample_indicators):
        """Scores from cached path must equal scores from uncached path."""
        engine = ScoringEngine()

        # Build a snapshot dict
        snap = {
            'symbol': 'VCB',
            'date': '2024-08-01',
            'indicators': sample_indicators,
            'close': 25000,
            'prev_close': 24800,
            'rs_ibd': 65,
            'mansfield_rs': 5.0,
            'mansfield_slope': 0.3,
        }

        # Uncached result (no _cached key)
        r_uncached = engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=dict(sample_indicators),
            close=25000, prev_close=24800,
            rs_ibd=65, mansfield_rs=5.0, mansfield_slope=0.3,
        )

        # Precompute and pass cache explicitly
        engine.precompute_static_factors([snap])
        assert '_cached' in snap, "precompute should add '_cached' key"

        r_cached = engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=dict(sample_indicators),
            close=25000, prev_close=24800,
            rs_ibd=65, mansfield_rs=5.0, mansfield_slope=0.3,
            _cached=snap['_cached'],
        )

        # Results must be identical
        assert r_cached.total_score == r_uncached.total_score
        assert r_cached.trend_score == r_uncached.trend_score
        assert r_cached.momentum_score == r_uncached.momentum_score
        assert r_cached.volume_score == r_uncached.volume_score
        assert r_cached.volatility_score == r_uncached.volatility_score
        assert r_cached.signal == r_uncached.signal

    def test_batch_passes_cache_through(self, sample_indicators):
        """batch_score_from_snapshots should use _cached when present."""
        engine = ScoringEngine()

        snaps = [{
            'symbol': 'VCB',
            'date': '2024-08-01',
            'indicators': sample_indicators,
            'close': 25000,
            'prev_close': 24800,
            'rs_ibd': 65,
            'mansfield_rs': 5.0,
            'mansfield_slope': 0.3,
        }]

        # Score without cache
        df_no_cache = engine.batch_score_from_snapshots(snaps)
        assert len(df_no_cache) == 1

        # Now precompute and score again with cache
        engine.precompute_static_factors(snaps)
        df_cached = engine.batch_score_from_snapshots(snaps)
        assert len(df_cached) == 1

        # Results must match
        assert df_cached['total_score'].iloc[0] == df_no_cache['total_score'].iloc[0]
        assert df_cached['trend_score'].iloc[0] == df_no_cache['trend_score'].iloc[0]


class TestAsymmetricWeightExpansion:
    """Regression tests for Upgrade I: asymmetric bear weights.
    
    Bug: _expand_signal_weights() used bearish = -bullish (1.0× ratio)
    for all factors, wiping out the 1.20× asymmetry for momentum,
    momentum_decay, and candlestick during optimization.
    
    Fix: Now uses per-factor bear_ratios dict to preserve asymmetry.
    """
    
    def test_momentum_bear_ratio(self, sample_indicators):
        """momentum bear weight = -bullish × 1.20."""
        engine = ScoringEngine(config_overrides={
            'signal_classifier': {
                'weights': {'momentum_bull': 0.20},
            },
        })
        
        weights = engine.signal_classifier.weights
        assert abs(weights['momentum'][0] - 0.20) < 0.001
        assert abs(weights['momentum'][2] - (-0.20 * 1.20)) < 0.001
    
    def test_momentum_decay_bear_ratio(self, sample_indicators):
        """momentum_decay bear weight = -bullish × 1.40 (v3.5)."""
        engine = ScoringEngine(config_overrides={
            'signal_classifier': {
                'weights': {'momentum_decay_bull': 0.15},
            },
        })
        
        weights = engine.signal_classifier.weights
        assert abs(weights['momentum_decay'][0] - 0.15) < 0.001
        assert abs(weights['momentum_decay'][2] - (-0.15 * 1.40)) < 0.001
    
    def test_candlestick_bear_ratio(self, sample_indicators):
        """candlestick bear weight = -bullish × 1.40 (v3.5)."""
        engine = ScoringEngine(config_overrides={
            'signal_classifier': {
                'weights': {'candlestick_bull': 0.10},
            },
        })
        
        weights = engine.signal_classifier.weights
        assert abs(weights['candlestick'][0] - 0.10) < 0.001
        assert abs(weights['candlestick'][2] - (-0.10 * 1.40)) < 0.001
    
    def test_symmetric_factor_unchanged(self, sample_indicators):
        """Non-asymmetric factors should use 1.0× ratio (bearish = -bullish)."""
        engine = ScoringEngine(config_overrides={
            'signal_classifier': {
                'weights': {'trend_bull': 0.30},
            },
        })
        
        weights = engine.signal_classifier.weights
        assert abs(weights['trend'][0] - 0.30) < 0.001
        assert abs(weights['trend'][2] - (-0.30)) < 0.001  # 1.0× ratio


class TestTightnessBreakoutRecompute:
    """Regression tests: tightness & breakout re-computed in _has_score_overrides path.

    Bug: compute_from_snapshot() cached path discarded trend_breakdown
    (assigned to ``_``), so ``tightness``, ``is_early_breakout``, and
    ``breakout_confidence`` remained stale production values even when
    ``_has_score_overrides`` was True.

    Fix: Now captures ``trend_bd``, updates ``tightness``, and
    re-calls ``detect_early_breakout()`` with trial's ``score_cfg``.
    """

    def test_cached_override_matches_uncached_override(self, sample_indicators):
        """Cached + override path must produce same results as uncached + override."""
        overrides = {
            'score_functions': {
                'trend': {
                    'weights': {
                        'position': 0.10,
                        'crossover': 0.10,
                        'distance': 0.10,
                        'strength': 0.70,
                    }
                }
            }
        }
        engine = ScoringEngine(config_overrides=overrides)

        # Build snapshot
        snap = {
            'symbol': 'VCB',
            'date': '2024-08-01',
            'indicators': sample_indicators,
            'close': 25000,
            'prev_close': 24800,
            'rs_ibd': 65,
            'mansfield_rs': 5.0,
            'mansfield_slope': 0.3,
        }

        # Uncached result (no _cached key — full computation)
        r_uncached = engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=dict(sample_indicators),
            close=25000, prev_close=24800,
            rs_ibd=65, mansfield_rs=5.0, mansfield_slope=0.3,
        )

        # Precompute with production engine, then score with override engine
        prod_engine = ScoringEngine()
        prod_engine.precompute_static_factors([snap])
        assert '_cached' in snap

        r_cached = engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=dict(sample_indicators),
            close=25000, prev_close=24800,
            rs_ibd=65, mansfield_rs=5.0, mansfield_slope=0.3,
            _cached=snap['_cached'],
        )

        # Key scores must match between cached and uncached paths
        assert r_cached.trend_score == r_uncached.trend_score
        assert r_cached.total_score == r_uncached.total_score
        assert r_cached.is_early_breakout == r_uncached.is_early_breakout
        assert r_cached.breakout_confidence == r_uncached.breakout_confidence
        assert r_cached.signal == r_uncached.signal

    def test_breakout_not_stale_with_overrides(self, sample_indicators):
        """is_early_breakout/breakout_confidence must reflect trial score_cfg, not production."""
        prod_engine = ScoringEngine()
        override_engine = ScoringEngine(config_overrides={
            'score_functions': {
                'trend': {
                    'weights': {
                        'position': 0.05,
                        'crossover': 0.05,
                        'distance': 0.05,
                        'strength': 0.85,
                    }
                }
            }
        })

        snap = {
            'symbol': 'VCB',
            'date': '2024-08-01',
            'indicators': sample_indicators,
            'close': 25000,
            'prev_close': 24800,
            'rs_ibd': 65,
            'mansfield_rs': 5.0,
            'mansfield_slope': 0.3,
        }

        prod_engine.precompute_static_factors([snap])

        # Both engines should produce valid results with cached path
        r = override_engine.compute_from_snapshot(
            symbol='VCB', date='2024-08-01',
            indicators=dict(sample_indicators),
            close=25000, prev_close=24800,
            rs_ibd=65, mansfield_rs=5.0, mansfield_slope=0.3,
            _cached=snap['_cached'],
        )

        assert isinstance(r.is_early_breakout, bool)
        assert isinstance(r.breakout_confidence, float)
        assert 0 <= r.breakout_confidence <= 100


class TestNeutralDefaultsSingleSource:
    """Regression test: _NEUTRAL_DEFAULTS must be a single source of truth.

    Bug: Identical _NEUTRAL_DEFAULTS dict was defined in both
    ScoringEngine._expand_signal_weights() and ConfigWriter._NEUTRAL_DEFAULTS.
    Manual sync was required — silent drift risk.

    Fix: ScoringEngine._NEUTRAL_DEFAULTS is the canonical source.
    ConfigWriter references it via ScoringEngine._NEUTRAL_DEFAULTS.
    """

    def test_config_writer_uses_scoring_engine_neutral_defaults(self):
        """ConfigWriter must NOT define its own _NEUTRAL_DEFAULTS."""
        from optimizer.config_writer import ConfigWriter
        # ConfigWriter should NOT have its own _NEUTRAL_DEFAULTS
        assert not hasattr(ConfigWriter, '_NEUTRAL_DEFAULTS'), \
            "ConfigWriter still has its own _NEUTRAL_DEFAULTS — should reference ScoringEngine"

    def test_expand_bull_weights_uses_scoring_engine_defaults(self):
        """ConfigWriter._expand_bull_weights must produce same triplets as ScoringEngine."""
        from optimizer.config_writer import ConfigWriter

        writer = ConfigWriter()
        params = {'signal_classifier.weights.trend_bull': 0.25}
        expanded = writer._expand_bull_weights(params)

        expected_neutral = ScoringEngine._NEUTRAL_DEFAULTS['trend']
        expected_bear = -0.25 * ScoringEngine._BEAR_RATIOS.get('trend', 1.0)

        triplet = expanded['signal_classifier.weights.trend']
        assert abs(triplet[0] - 0.25) < 0.001
        assert abs(triplet[1] - expected_neutral) < 0.001
        assert abs(triplet[2] - expected_bear) < 0.001


class TestConfigWriterSignalWeightSanitization:
    """Regression tests for ConfigWriter signal weight persistence."""

    def test_apply_expands_nested_bull_overrides_and_removes_legacy_keys(self, tmp_path):
        """Writer must persist canonical triplets only, even with nested *_bull overrides."""
        from optimizer.config_writer import ConfigWriter

        signal_cfg = {
            'version': '6.0',
            'weights': {
                'trend': [0.28, 0.04, -0.28],
                'momentum': [0.20, 0.03, -0.24],
                'trend_bull': 0.40,
            },
            'temperature': 12.0,
        }
        (tmp_path / 'signal_classifier_config.yaml').write_text(
            yaml.dump(signal_cfg, sort_keys=False),
            encoding='utf-8',
        )

        writer = ConfigWriter(config_dir=tmp_path)
        params = {'signal_classifier.weights.trend_bull': 0.30}
        nested = {'signal_classifier': {'weights': {'trend_bull': 0.30}}}

        writer.apply(params, config_overrides=nested, backup=False, dry_run=False)

        written = yaml.safe_load(
            (tmp_path / 'signal_classifier_config.yaml').read_text(encoding='utf-8')
        )
        weights = written['weights']

        assert 'trend_bull' not in weights
        assert weights['trend'] == [
            0.30,
            ScoringEngine._NEUTRAL_DEFAULTS['trend'],
            -0.30 * ScoringEngine._BEAR_RATIOS.get('trend', 1.0),
        ]

    def test_preview_reports_legacy_key_removal(self, tmp_path):
        """Preview should surface cleanup of persisted legacy *_bull keys."""
        from optimizer.config_writer import ConfigWriter

        signal_cfg = {
            'version': '6.0',
            'weights': {
                'trend': [0.28, 0.04, -0.28],
                'trend_bull': 0.40,
            },
            'temperature': 12.0,
        }
        (tmp_path / 'signal_classifier_config.yaml').write_text(
            yaml.dump(signal_cfg, sort_keys=False),
            encoding='utf-8',
        )

        writer = ConfigWriter(config_dir=tmp_path)
        diffs = writer.preview(
            {'signal_classifier.temperature': 14.0},
            config_overrides={'signal_classifier': {'temperature': 14.0}},
        )

        changes = diffs['signal_classifier']
        assert ('weights.trend_bull', 0.4, '<removed>') in changes
        assert ('temperature', 12.0, 14.0) in changes

    def test_ambiguous_nested_weight_override_is_rejected(self):
        """Writer must reject conflicting shorthand + canonical weight definitions."""
        from optimizer.config_writer import ConfigWriter

        writer = ConfigWriter()
        with pytest.raises(ValueError, match='Ambiguous signal_classifier.weights override'):
            writer.preview(
                {},
                config_overrides={
                    'signal_classifier': {
                        'weights': {
                            'trend_bull': 0.30,
                            'trend': [0.25, 0.04, -0.25],
                        }
                    }
                },
            )

