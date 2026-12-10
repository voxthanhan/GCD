#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared Scoring Engine

Wraps the existing scoring modules (score_functions, penalty_reward,
signal_classifier) into a single callable pipeline. Used by BOTH 
production screener AND optimizer to ensure zero drift.

Key design principle: NO duplicate logic. This class calls the 
EXACT SAME functions as screener.py's _compute_score().

For production:  ScoringEngine()                 → uses YAML configs
For optimizer:   ScoringEngine(config_overrides)  → uses trial params
"""

import threading
import yaml
import pandas as pd
from pathlib import Path
from copy import deepcopy
from datetime import datetime
from typing import Dict, Optional, Any, List, Tuple
from dataclasses import dataclass, field


# Import existing scoring modules
from core.data.score_functions import (
    compute_trend_score,
    compute_momentum_score,
    compute_volume_score,
    compute_volatility_score,
    compute_momentum_decay_score,
    compute_leadership_score,
    detect_early_breakout,
    detect_pre_breakout,
    compute_entry_zone_score,
    compute_pullback_entry,
    compute_base_quality,
    build_score_config,
)
from core.data.candlestick import compute_candlestick_score
from core.data.penalty_reward import PenaltyRewardEngine, PenaltyRewardContext
from core.data.signal_classifier import SignalClassifier, _load_signal_config


# Config file paths
_SCREENER_CONFIG_PATH = Path(__file__).parent.parent / 'config' / 'screener_config.yaml'


# Canonical deep merge — shared across optimizer modules
from optimizer.utils import deep_merge as _deep_merge


def _load_screener_config(overrides: Optional[Dict] = None) -> dict:
    """Load screener config with optional overrides."""
    defaults = {
        'default_weights': {'trend': 0.30, 'momentum': 0.25, 'volume': 0.25, 'volatility': 0.20},
        'adaptive_weights': {
            'strong_uptrend': {'trend': 0.40, 'momentum': 0.30, 'volume': 0.20, 'volatility': 0.10},
            'strong_downtrend': {'trend': 0.30, 'momentum': 0.25, 'volume': 0.30, 'volatility': 0.15},
            'sideway': {'trend': 0.20, 'momentum': 0.20, 'volume': 0.35, 'volatility': 0.25},
            'high_volatility': {'trend': 0.35, 'momentum': 0.30, 'volume': 0.25, 'volatility': 0.10},
        },
        'regime': {
            'adx_strong_threshold': 25,
            'adx_sideway_threshold': 20,
            'atr_high_vol_threshold': 4.0,
        },
        'post_score': {
            'momentum_decay_factor': 0.20,  # v3.5: unlocked
            'candlestick_factor': 0.16,     # v3.5: unlocked
        },
        'leadership': {
            'industry_flow_threshold': 10.0,
        },
    }
    
    try:
        with open(_SCREENER_CONFIG_PATH, 'r', encoding='utf-8') as f:
            file_config = yaml.safe_load(f) or {}
            import logging
            logging.getLogger(__name__).info(f"Loaded YAML config from: {_SCREENER_CONFIG_PATH}")
        config = _deep_merge(defaults, file_config)
    except FileNotFoundError:
        config = defaults
    
    if overrides:
        config = _deep_merge(config, overrides)
    
    return config


def _load_screener_config_cached() -> dict:
    """Load base screener config once and cache for reuse."""
    return _load_screener_config(overrides=None)


@dataclass
class ScoringResult:
    """Compact scoring result for optimizer (lighter than StockScore)."""
    symbol: str
    date: str
    total_score: float
    trend_score: float
    momentum_score: float
    volume_score: float
    volatility_score: float
    signal: str
    p_bullish: float = 0.0
    p_neutral: float = 0.0
    p_bearish: float = 0.0
    signal_confidence: float = 0.0
    leader_status: str = 'NEUTRAL'
    leadership_score: float = 0.0
    entry_zone_score: float = 0.0
    is_early_breakout: bool = False
    breakout_confidence: float = 0.0
    # v5.0: Calibrated confidence (lightweight — excludes audit_trail for optimizer perf)
    calibrated_confidence: float = 0.0


class ScoringEngine:
    """
    Shared scoring pipeline for production and optimizer.
    
    Wraps the exact same scoring functions used by screener.py.
    Config can be overridden per-trial for optimization.
    
    Class-level caching: base YAML configs are loaded from disk ONCE
    and deepcopy'd per instance. This avoids file I/O overhead when
    creating hundreds of ScoringEngine instances during optimization.
    
    Usage (production):
        engine = ScoringEngine()
        result = engine.compute(symbol, df, indicators, ...)
    
    Usage (optimizer trial):
        overrides = {
            'screener': {'default_weights': {'trend': 0.35, ...}},
            'penalty_reward': {'extension': {'upside': {'max_penalty': 30}}},
            'signal_classifier': {'temperature': 10.0},
        }
        engine = ScoringEngine(config_overrides=overrides)
        result = engine.compute(symbol, df, indicators, ...)
    """
    
    # Class-level config caches — loaded from disk ONCE
    _cache_lock = threading.Lock()
    _base_screener_config: Optional[dict] = None
    _base_signal_config: Optional[dict] = None
    _base_pr_config: Optional[dict] = None
    
    # Upgrade I: asymmetric bear multipliers (bearish magnitude = ratio × bullish).
    # Factors not listed default to 1.0 (symmetric).
    # Shared by both _expand_signal_weights() and ConfigWriter._expand_bull_weights().
    _BEAR_RATIOS = {
        'momentum': 1.20,
        'momentum_decay': 1.40,  # v3.5: unlocked
        'candlestick': 1.40,     # v3.5: unlocked
    }
    
    # Default neutral weights for signal classifier bull→triplet expansion.
    # Single source of truth — used by _expand_signal_weights() here and
    # ConfigWriter._expand_bull_weights() (which references this attribute).
    _NEUTRAL_DEFAULTS = {
        # v8.0: 'total' removed — no longer in weight matrix (double-counting fix)
        'trend': -0.02, 'momentum': -0.02,
        'volume': 0.05, 'volatility': 0.10, 'rs_ibd': 0.00,
        'mansfield_rs': 0.00, 'mansfield_slope': 0.00,
        'momentum_decay': 0.08, 'candlestick': 0.02, 'entry_zone': 0.03,
    }
    
    def __init__(
        self,
        config_overrides: Optional[Dict[str, Dict]] = None,
        cache_aligned_sf: bool = False,
    ):
        """
        Args:
            config_overrides: Dict mapping config_name → override params.
                Keys: 'screener', 'penalty_reward', 'signal_classifier',
                      'score_functions'
                If None, uses production YAML configs (same as EOD screener).
            cache_aligned_sf: If True, the ``score_functions`` overrides in
                *config_overrides* are identical to the config used by
                ``precompute_static_factors()`` — i.e., they were inherited
                from a prior phase rather than being actively tuned by this
                trial.  Setting this suppresses ``_has_score_overrides`` so
                that ``compute_from_snapshot()`` reads cached factor scores
                instead of recomputing them.  Default ``False`` preserves
                backward-compatible behavior.
        """
        self.config_overrides = config_overrides or {}
        
        # Load base configs from disk ONCE, then deepcopy + merge overrides
        with ScoringEngine._cache_lock:
            if ScoringEngine._base_screener_config is None:
                ScoringEngine._base_screener_config = _load_screener_config_cached()
            if ScoringEngine._base_signal_config is None:
                ScoringEngine._base_signal_config = _load_signal_config()
            if ScoringEngine._base_pr_config is None:
                # Load PenaltyRewardEngine base config once (avoids YAML I/O per trial)
                _pr_loader = PenaltyRewardEngine()
                ScoringEngine._base_pr_config = _pr_loader.config
        
        # Apply screener overrides via deepcopy + merge (no file I/O)
        screener_overrides = self.config_overrides.get('screener')
        if screener_overrides:
            self.screener_config = _deep_merge(
                deepcopy(ScoringEngine._base_screener_config),
                screener_overrides
            )
        else:
            self.screener_config = deepcopy(ScoringEngine._base_screener_config)
        self.weights = self.screener_config['default_weights']
        
        # Initialize penalty/reward engine (no file I/O — uses cached base config)
        pr_overrides = self.config_overrides.get('penalty_reward')
        self.pr_engine = PenaltyRewardEngine.__new__(PenaltyRewardEngine)
        if pr_overrides:
            self.pr_engine.config = _deep_merge(
                deepcopy(ScoringEngine._base_pr_config), pr_overrides
            )
        else:
            self.pr_engine.config = deepcopy(ScoringEngine._base_pr_config)
        
        # Initialize signal classifier (deepcopy cached base + merge overrides)
        sig_overrides = self.config_overrides.get('signal_classifier')
        if sig_overrides:
            merged = _deep_merge(
                deepcopy(ScoringEngine._base_signal_config),
                sig_overrides
            )
            
            # Handle special signal classifier weight format
            # Optimizer tunes individual bull weights; we derive the full triplet
            if 'weights' in merged and any(k.endswith('_bull') for k in merged.get('weights', {})):
                self._expand_signal_weights(merged['weights'])
            
            self.signal_classifier = SignalClassifier(config=merged)
        else:
            self.signal_classifier = SignalClassifier()
        
        # Build per-trial score_functions config.
        # When 'score_functions' overrides are present, we merge them into
        # a new config dict that is passed to each scoring function via
        # the score_cfg keyword argument.  When absent, scoring functions
        # fall back to the production singleton (_SCORE_CFG) automatically.
        sf_overrides = self.config_overrides.get('score_functions')
        self._score_cfg = build_score_config(sf_overrides)
        # _has_score_overrides controls whether compute_from_snapshot()
        # recomputes factor scores or reads them from the precompute cache.
        # When cache_aligned_sf is True, the sf_overrides are inherited
        # from a prior phase and match the cache — no recompute needed.
        self._has_score_overrides = sf_overrides is not None and not cache_aligned_sf
    
    def _expand_signal_weights(self, weights: dict):
        """
        Expand shorthand weight format for signal classifier.
        
        Optimizer tunes: 'trend_bull': 0.25
        Expand to:       'trend': [0.25, -0.02, -0.25 * bear_ratio]
        
        Convention: bearish = -bullish * bear_ratio, neutral kept small.
        Upgrade I factors (momentum, momentum_decay, candlestick) use
        1.20× bear ratio for earlier topping detection. All other factors
        use symmetric 1.0× ratio.
        """
        expanded = {}
        to_remove = []
        
        for key, value in weights.items():
            if key.endswith('_bull'):
                factor = key[:-5]  # Remove '_bull' suffix
                neutral = self._NEUTRAL_DEFAULTS.get(factor, 0.0)
                ratio = self._BEAR_RATIOS.get(factor, 1.0)
                expanded[factor] = [value, neutral, -value * ratio]
                to_remove.append(key)
        
        for key in to_remove:
            del weights[key]
        
        weights.update(expanded)
    
    def precompute_static_factors(self, snapshots: list) -> None:
        """Pre-compute deterministic factor scores into snapshot dicts.

        All factor scores are computed using ``self._score_cfg`` — which
        reflects any ``score_functions`` overrides passed to this engine.
        For Phase 1 (no prior), this is the production config.  For
        Phase 2+ the objective passes prior-phase calibrated overrides
        so that cached values match the calibration from earlier phases.

        When a trial has ``_has_score_overrides`` set (i.e., the trial
        is actively tuning score_functions), ``compute_from_snapshot``
        re-computes factor scores using the trial-specific config.
        Otherwise, cached values are read at zero cost.

        Call this once before the optimize loop.  ``batch_score_from_snapshots``
        passes each snapshot's ``'_cached'`` dict to ``compute_from_snapshot``
        via the ``_cached`` keyword argument, skipping all static factor
        computation and running only the dynamic parts (adaptive weights,
        penalty/reward, signal classification).

        Args:
            snapshots: List of snapshot dicts (mutated in-place by adding
                       ``'_cached'`` key).
        """
        for snap in snapshots:
            if '_cached' in snap:
                continue  # Already pre-computed

            indicators = snap['indicators']
            close = snap['close']
            prev_close = snap.get('prev_close', close)
            rs_ibd = snap.get('rs_ibd', 50)
            mansfield_rs = snap.get('mansfield_rs', 0.0)
            mansfield_slope = snap.get('mansfield_slope', 0.0)

            price_change = 0
            if prev_close and prev_close != 0:
                price_change = (close - prev_close) / prev_close * 100

            # --- Static factor scores ---
            # Uses self._score_cfg so that Phase 2+ caches reflect
            # prior-phase calibration instead of production defaults.
            trend_score, trend_bd = compute_trend_score(close, indicators, score_cfg=self._score_cfg)
            momentum_score, _ = compute_momentum_score(indicators, score_cfg=self._score_cfg)
            volume_score, _ = compute_volume_score(close, price_change, indicators, score_cfg=self._score_cfg)
            volatility_score, _ = compute_volatility_score(price_change, indicators, score_cfg=self._score_cfg)
            momentum_decay_score, _ = compute_momentum_decay_score(indicators, score_cfg=self._score_cfg)

            # Candlestick: prefer snapshot-level, then indicators, then default
            # NOTE: do NOT mutate `indicators` dict — it is shared across trials
            candlestick_score = snap.get(
                'candlestick_score',
                indicators.get('candlestick_score', 50.0)
            )

            tightness = trend_bd.get('tightness_score', 0)

            # --- Leadership (production config + default threshold) ---
            industry_flow = indicators.get('industry_flow', 0) or 0
            industry_trend = indicators.get('industry_flow_5d_trend', 0) or 0
            leadership_score, leader_status, _ = compute_leadership_score(
                rs_ibd=rs_ibd,
                mansfield_rs=mansfield_rs,
                mansfield_slope=mansfield_slope,
                momentum_score=momentum_score,
                industry_flow=industry_flow,
                industry_trend=industry_trend,
                industry_flow_threshold=self.screener_config['leadership']['industry_flow_threshold'],
                stage=indicators.get('stage', 0) or 0,
                stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                score_cfg=self._score_cfg,
            )

            # --- Breakout & entry detection ---
            adx = indicators.get('adx', 0) or 0
            volume_ratio = indicators.get('volume_ratio', 1) or 1

            is_early_breakout, breakout_confidence, _ = detect_early_breakout(
                tightness_score=tightness,
                volume_ratio=volume_ratio,
                close=close,
                vah=indicators.get('vah', 0) or 0,
                clv=indicators.get('clv', 0) or 0,
                msb_type=indicators.get('msb_type', 'NONE'),
                price_change=price_change,
                vcp_detected=indicators.get('vcp_detected', False),
                vcp_confidence=indicators.get('vcp_confidence', 0),
                vcp_pivot_price=indicators.get('vcp_pivot_price', 0),
                pocket_pivot_detected=indicators.get('pocket_pivot_detected', False),
                pocket_pivot_confidence=indicators.get('pocket_pivot_confidence', 0),
                val=indicators.get('val', 0) or 0,
                poc=indicators.get('poc', 0) or 0,
                stage=indicators.get('stage', 0) or 0,
                stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                score_cfg=self._score_cfg,
            )

            entry_zone_score, _ = compute_entry_zone_score(close, indicators, score_cfg=self._score_cfg)
            is_pullback_entry, pullback_quality, _, _ = compute_pullback_entry(
                close, indicators, trend_score, score_cfg=self._score_cfg
            )
            base_quality, _ = compute_base_quality(close, indicators, score_cfg=self._score_cfg)

            # --- Pre-assemble PenaltyRewardContext fields ---
            lvn_zones = indicators.get('lvn_zones', []) or []
            in_liquidity_void = any(
                zone[0] <= close <= zone[1] for zone in lvn_zones
            )

            snap['_cached'] = {
                'price_change': price_change,
                'trend_score': trend_score,
                'momentum_score': momentum_score,
                'volume_score': volume_score,
                'volatility_score': volatility_score,
                'momentum_decay_score': momentum_decay_score,
                'candlestick_score': candlestick_score,
                'tightness': tightness,
                'leadership_score': leadership_score,
                'leader_status': leader_status,
                'is_early_breakout': is_early_breakout,
                'breakout_confidence': breakout_confidence,
                'entry_zone_score': entry_zone_score,
                'is_pullback_entry': is_pullback_entry,
                'pullback_quality': pullback_quality,
                'base_quality': base_quality,
                'in_liquidity_void': in_liquidity_void,
            }

    def get_adaptive_weights(self, indicators: Dict) -> Dict[str, float]:
        """
        Get adaptive weights based on market regime.
        Identical logic to screener._get_adaptive_weights().
        """
        adx = indicators.get('adx', 20) or 20
        atr_pct = indicators.get('atr_pct', 2) or 2
        plus_di = indicators.get('plus_di', 0) or 0
        minus_di = indicators.get('minus_di', 0) or 0
        # Guard: DI data must actually exist to determine trend direction
        # If missing/None, we cannot distinguish uptrend vs downtrend
        di_available = indicators.get('plus_di') is not None and indicators.get('minus_di') is not None
        
        cfg_regime = self.screener_config['regime']
        cfg_adaptive = self.screener_config['adaptive_weights']
        
        if adx >= cfg_regime['adx_strong_threshold']:  # Strong Trend
            if not di_available:
                # DI data missing → cannot determine direction, use safe default weights
                return dict(self.weights)
            elif plus_di > minus_di:  # Strong Uptrend
                return dict(cfg_adaptive['strong_uptrend'])
            else:  # Strong Downtrend
                return dict(cfg_adaptive['strong_downtrend'])
        elif adx < cfg_regime['adx_sideway_threshold']:  # Sideway/Ranging
            return dict(cfg_adaptive['sideway'])
        else:  # Moderate Trend
            if atr_pct > cfg_regime['atr_high_vol_threshold']:  # High volatility
                return dict(cfg_adaptive['high_volatility'])
            return dict(self.weights)  # Default weights
    
    def compute(
        self,
        symbol: str,
        df: pd.DataFrame,
        indicators: Dict,
        rs_ibd: int = 50,
        mansfield_rs: float = 0.0,
        mansfield_slope: float = 0.0
    ) -> ScoringResult:
        """
        Compute full scoring pipeline for a single stock.
        
        This is functionally identical to screener._compute_score() 
        but returns a compact ScoringResult instead of StockScore.
        
        Args:
            symbol: Stock symbol
            df: OHLCV DataFrame
            indicators: Pre-computed technical indicators dict
            rs_ibd: IBD-style relative strength ranking (1-99)
            mansfield_rs: Mansfield RS percentage
            mansfield_slope: Mansfield RS slope
            
        Returns:
            ScoringResult with scores, signal, and key metrics
        """
        indicators = dict(indicators or {})
        close = df['Close'].iloc[-1]
        
        # Extract date
        try:
            data_date = pd.Timestamp(df.index[-1]).strftime('%Y-%m-%d')
        except Exception:
            data_date = datetime.now().strftime('%Y-%m-%d')
        
        # Price change
        price_change = 0
        if len(df) >= 2:
            prev_close = df['Close'].iloc[-2]
            if prev_close and prev_close != 0:
                price_change = (close - prev_close) / prev_close * 100

        # Match screener._compute_score(): classifier context rules depend on
        # runtime close and price-change fields even though they are not
        # persisted in replay snapshots.
        indicators['close'] = float(close)
        indicators['price_change_pct'] = float(price_change)
        
        # =================================================================
        # STEP 1: Compute individual factor scores
        # =================================================================
        
        trend_score, trend_breakdown = compute_trend_score(close, indicators, score_cfg=self._score_cfg)
        momentum_score, momentum_breakdown = compute_momentum_score(indicators, score_cfg=self._score_cfg)
        volume_score, volume_breakdown = compute_volume_score(close, price_change, indicators, score_cfg=self._score_cfg)
        volatility_score, volatility_breakdown = compute_volatility_score(price_change, indicators, score_cfg=self._score_cfg)
        momentum_decay_score, _ = compute_momentum_decay_score(indicators, score_cfg=self._score_cfg)
        candlestick_score, _ = compute_candlestick_score(df, indicators)
        
        # =================================================================
        # STEP 2: Adaptive weighted sum
        # =================================================================
        
        adaptive_weights = self.get_adaptive_weights(indicators)
        total_score = (
            trend_score * adaptive_weights['trend'] +
            momentum_score * adaptive_weights['momentum'] +
            volume_score * adaptive_weights['volume'] +
            volatility_score * adaptive_weights['volatility']
        )
        
        # Post-score adjustments
        cfg_post = self.screener_config['post_score']
        decay_adjustment = (momentum_decay_score - 50) * cfg_post['momentum_decay_factor']
        total_score += decay_adjustment
        
        candle_adjustment = (candlestick_score - 50) * cfg_post['candlestick_factor']
        total_score += candle_adjustment
        
        total_score = max(0, min(100, total_score))
        
        # =================================================================
        # STEP 3: Leadership + Breakout detection
        # =================================================================
        
        industry_flow = indicators.get('industry_flow', 0) or 0
        industry_trend = indicators.get('industry_flow_5d_trend', 0) or 0
        tightness = trend_breakdown.get('tightness_score', 0)
        adx = indicators.get('adx', 0) or 0
        volume_ratio = indicators.get('volume_ratio', 1) or 1
        
        leadership_score, leader_status, _ = compute_leadership_score(
            rs_ibd=rs_ibd,
            mansfield_rs=mansfield_rs,
            mansfield_slope=mansfield_slope,
            momentum_score=momentum_score,
            industry_flow=industry_flow,
            industry_trend=industry_trend,
            industry_flow_threshold=self.screener_config['leadership']['industry_flow_threshold'],
            stage=indicators.get('stage', 0) or 0,
            stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
            score_cfg=self._score_cfg,
        )
        
        msb_type = indicators.get('msb_type', 'NONE')
        
        is_early_breakout, breakout_confidence, breakout_breakdown = detect_early_breakout(
            tightness_score=tightness,
            volume_ratio=volume_ratio,
            close=close,
            vah=indicators.get('vah', 0) or 0,
            clv=indicators.get('clv', 0) or 0,
            msb_type=msb_type,
            price_change=price_change,
            vcp_detected=indicators.get('vcp_detected', False),
            vcp_confidence=indicators.get('vcp_confidence', 0),
            vcp_pivot_price=indicators.get('vcp_pivot_price', 0),
            pocket_pivot_detected=indicators.get('pocket_pivot_detected', False),
            pocket_pivot_confidence=indicators.get('pocket_pivot_confidence', 0),
            val=indicators.get('val', 0) or 0,
            poc=indicators.get('poc', 0) or 0,
            stage=indicators.get('stage', 0) or 0,
            stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
            score_cfg=self._score_cfg,
        )
        
        # =================================================================
        # STEP 4: Entry zone detection
        # =================================================================
        
        entry_zone_score, _ = compute_entry_zone_score(close, indicators, score_cfg=self._score_cfg)
        is_pullback_entry, pullback_quality, pullback_type, _ = compute_pullback_entry(
            close, indicators, trend_score, score_cfg=self._score_cfg
        )
        base_quality, _ = compute_base_quality(close, indicators, score_cfg=self._score_cfg)
        
        # =================================================================
        # STEP 5: Penalty / Reward adjustments
        # =================================================================
        
        msb_type = indicators.get('msb_type', 'NONE')
        poc_slope = indicators.get('poc_slope', 0) or 0
        structure_bias = indicators.get('structure_bias', 'NEUTRAL')
        z_poc = indicators.get('z_score_poc', 0) or 0
        extension_dir = indicators.get('extension_direction', 'NEUTRAL')
        current_zone = indicators.get('current_zone', 'NEUTRAL')
        zone_test_score = indicators.get('zone_test_score', 50) or 50
        
        lvn_zones = indicators.get('lvn_zones', []) or []
        in_liquidity_void = any(
            zone[0] <= close <= zone[1] for zone in lvn_zones
        )
        
        ctx = PenaltyRewardContext(
            z_poc=z_poc,
            extension_dir=extension_dir,
            current_zone=current_zone,
            zone_test_score=zone_test_score,
            in_liquidity_void=in_liquidity_void,
            trend_score=trend_score,
            msb_type=msb_type,
            structure_bias=structure_bias,
            volume_ratio=volume_ratio,
            adx=adx,
            poc_slope=poc_slope,
            rs_ibd=rs_ibd,
            mansfield_rs=mansfield_rs,
            mansfield_slope=mansfield_slope,
            industry_flow=industry_flow,
            industry_trend=industry_trend,
            leadership_score=leadership_score,
            leader_status=leader_status,
            is_early_breakout=is_early_breakout,
            breakout_confidence=breakout_confidence,
            entry_zone_score=entry_zone_score,
            is_pullback_entry=is_pullback_entry,
            pullback_quality=pullback_quality,
            volume_ratio_3d_avg=indicators.get('volume_ratio_3d_avg', 1.0) or 1.0,
            atr_pct=indicators.get('atr_pct', 2.0) or 2.0,
            momentum_score=momentum_score,
            rsi=indicators.get('rsi', 50) or 50,
            rsi_divergence=indicators.get('rsi_divergence', 'NONE') or 'NONE',
            tightness_score=tightness,
            base_quality_score=base_quality,
            stage=indicators.get('stage', 0) or 0,
            stage_confirmed=indicators.get('stage_confirmed', False),
            stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
        )
        
        pre_pr_score = total_score
        total_score, _ = self.pr_engine.compute_all_adjustments(ctx, total_score)
        penalty_reward_delta = total_score - pre_pr_score
        
        # =================================================================
        # STEP 6: Signal classification
        # =================================================================
        
        signal_result = self.signal_classifier.classify(
            total_score=pre_pr_score,
            trend_score=trend_score,
            momentum_score=momentum_score,
            volume_score=volume_score,
            volatility_score=volatility_score,
            indicators=indicators,
            stage=indicators.get('stage', 0) or 0,
            stage_confirmed=indicators.get('stage_confirmed', False),
            rs_ibd=rs_ibd,
            mansfield_rs=mansfield_rs,
            mansfield_slope=mansfield_slope,
            momentum_decay_score=momentum_decay_score,
            candlestick_score=candlestick_score,
            entry_zone_score=entry_zone_score,
            penalty_reward_delta=penalty_reward_delta,
            previous_signal=indicators.get('previous_signal', ''),
            signal_age=indicators.get('signal_age', 0) or 0,
            flip_count_5bar=indicators.get('flip_count_5bar', 0) or 0,
        )
        
        return ScoringResult(
            symbol=symbol,
            date=data_date,
            total_score=round(total_score, 2),
            trend_score=round(trend_score, 2),
            momentum_score=round(momentum_score, 2),
            volume_score=round(volume_score, 2),
            volatility_score=round(volatility_score, 2),
            signal=signal_result.signal,
            p_bullish=signal_result.p_bullish,
            p_neutral=signal_result.p_neutral,
            p_bearish=signal_result.p_bearish,
            signal_confidence=signal_result.confidence,
            leader_status=leader_status,
            leadership_score=round(leadership_score, 2),
            entry_zone_score=round(entry_zone_score, 2),
            is_early_breakout=is_early_breakout,
            breakout_confidence=round(breakout_confidence, 2),
            # v5.0: calibrated confidence
            calibrated_confidence=signal_result.calibrated_confidence,
        )
    
    def compute_from_snapshot(
        self,
        symbol: str,
        date: str,
        indicators: Dict,
        close: float,
        prev_close: float,
        df_stub: Optional[pd.DataFrame] = None,
        rs_ibd: int = 50,
        mansfield_rs: float = 0.0,
        mansfield_slope: float = 0.0,
        _cached: Optional[Dict] = None,
    ) -> ScoringResult:
        """
        Compute scoring from pre-saved indicator snapshot (for optimizer replay).
        
        This avoids needing the full OHLCV DataFrame — uses indicators 
        already stored in screener_indicators_history + market_structure_history.
        
        For candlestick scoring, uses a minimal df_stub if available.
        
        Args:
            symbol: Stock symbol
            date: Scan date string
            indicators: Pre-computed indicators dict (from DB snapshot)
            close: Close price
            prev_close: Previous day close
            df_stub: Optional minimal DataFrame for candlestick scoring
            rs_ibd, mansfield_rs, mansfield_slope: RS metrics
            _cached: Optional pre-computed static factor dict from
                     ``precompute_static_factors()``.  Passed automatically
                     by ``batch_score_from_snapshots()``.
            
        Returns:
            ScoringResult
        """
        indicators = dict(indicators or {})

        price_change = 0.0
        if prev_close and prev_close != 0:
            price_change = (close - prev_close) / prev_close * 100

        # Reconstruct runtime-only classifier context so replay matches the
        # screener path even when snapshots were loaded from DB.
        indicators['close'] = float(close)
        indicators['price_change_pct'] = float(price_change)

        # Check for pre-computed static factor cache
        cached = _cached

        if cached:
            # =============================================================
            # CACHE HIT — use pre-computed static factors.
            # Static factors (entry_zone, pullback, base_quality, etc.)
            # depend only on _SCORE_CFG singleton + indicators — identical
            # across trials.
            #
            # Dynamic factors (trend, momentum, volume, volatility,
            # leadership, momentum_decay, breakout) depend on
            # score_functions sub-weights, which change per trial when
            # _has_score_overrides is True.  In that case we re-compute
            # those scores and breakout detection using this trial's
            # score_cfg.
            # =============================================================
            price_change = cached['price_change']
            indicators['price_change_pct'] = float(price_change)
            candlestick_score = cached['candlestick_score']
            entry_zone_score = cached['entry_zone_score']
            is_pullback_entry = cached['is_pullback_entry']
            pullback_quality = cached['pullback_quality']
            base_quality = cached['base_quality']
            in_liquidity_void = cached['in_liquidity_void']

            if self._has_score_overrides:
                # Re-compute dynamic scores with trial's sub-weights
                trend_score, trend_bd = compute_trend_score(
                    close, indicators, score_cfg=self._score_cfg)
                momentum_score, _ = compute_momentum_score(
                    indicators, score_cfg=self._score_cfg)
                volume_score, _ = compute_volume_score(
                    close, price_change, indicators, score_cfg=self._score_cfg)
                volatility_score, _ = compute_volatility_score(
                    price_change, indicators, score_cfg=self._score_cfg)
                momentum_decay_score, _ = compute_momentum_decay_score(
                    indicators, score_cfg=self._score_cfg)

                # Update tightness from trial's trend breakdown
                tightness = trend_bd.get('tightness_score', 0)

                industry_flow = indicators.get('industry_flow', 0) or 0
                industry_trend = indicators.get('industry_flow_5d_trend', 0) or 0
                leadership_score, leader_status, _ = compute_leadership_score(
                    rs_ibd=rs_ibd,
                    mansfield_rs=mansfield_rs,
                    mansfield_slope=mansfield_slope,
                    momentum_score=momentum_score,
                    industry_flow=industry_flow,
                    industry_trend=industry_trend,
                    industry_flow_threshold=self.screener_config[
                        'leadership']['industry_flow_threshold'],
                    stage=indicators.get('stage', 0) or 0,
                    stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                    score_cfg=self._score_cfg,
                )

                # Re-compute breakout detection with trial's score_cfg
                volume_ratio = indicators.get('volume_ratio', 1) or 1
                is_early_breakout, breakout_confidence, _ = detect_early_breakout(
                    tightness_score=tightness,
                    volume_ratio=volume_ratio,
                    close=close,
                    vah=indicators.get('vah', 0) or 0,
                    clv=indicators.get('clv', 0) or 0,
                    msb_type=indicators.get('msb_type', 'NONE'),
                    price_change=price_change,
                    vcp_detected=indicators.get('vcp_detected', False),
                    vcp_confidence=indicators.get('vcp_confidence', 0),
                    vcp_pivot_price=indicators.get('vcp_pivot_price', 0),
                    pocket_pivot_detected=indicators.get('pocket_pivot_detected', False),
                    pocket_pivot_confidence=indicators.get('pocket_pivot_confidence', 0),
                    val=indicators.get('val', 0) or 0,
                    poc=indicators.get('poc', 0) or 0,
                    stage=indicators.get('stage', 0) or 0,
                    stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                    score_cfg=self._score_cfg,
                )

                # Re-compute entry/pullback/base_quality with trial's
                # score_cfg — these use configurable sigmoid/bell-curve
                # params that may differ from cached production values.
                entry_zone_score, _ = compute_entry_zone_score(
                    close, indicators, score_cfg=self._score_cfg)
                is_pullback_entry, pullback_quality, _, _ = compute_pullback_entry(
                    close, indicators, trend_score,
                    score_cfg=self._score_cfg)
                base_quality, _ = compute_base_quality(
                    close, indicators, score_cfg=self._score_cfg)
            else:
                # No score_functions overrides — use all cached values
                trend_score = cached['trend_score']
                momentum_score = cached['momentum_score']
                volume_score = cached['volume_score']
                volatility_score = cached['volatility_score']
                momentum_decay_score = cached['momentum_decay_score']
                tightness = cached['tightness']
                leadership_score = cached['leadership_score']
                leader_status = cached['leader_status']
                is_early_breakout = cached['is_early_breakout']
                breakout_confidence = cached['breakout_confidence']
        else:
            # =============================================================
            # CACHE MISS — compute everything (production / first-run path)
            # =============================================================
            price_change = 0
            if prev_close and prev_close != 0:
                price_change = (close - prev_close) / prev_close * 100

            trend_score, trend_breakdown = compute_trend_score(
                close, indicators, score_cfg=self._score_cfg)
            momentum_score, _ = compute_momentum_score(
                indicators, score_cfg=self._score_cfg)
            volume_score, _ = compute_volume_score(close, price_change, indicators, score_cfg=self._score_cfg)
            volatility_score, _ = compute_volatility_score(price_change, indicators, score_cfg=self._score_cfg)
            momentum_decay_score, _ = compute_momentum_decay_score(
                indicators, score_cfg=self._score_cfg)

            candlestick_score = indicators.get('candlestick_score', None)
            if candlestick_score is None:
                if df_stub is not None and len(df_stub) >= 3:
                    candlestick_score, _ = compute_candlestick_score(df_stub, indicators)
                else:
                    candlestick_score = 50.0

            tightness = trend_breakdown.get('tightness_score', 0)

            industry_flow = indicators.get('industry_flow', 0) or 0
            industry_trend = indicators.get('industry_flow_5d_trend', 0) or 0

            leadership_score, leader_status, _ = compute_leadership_score(
                rs_ibd=rs_ibd,
                mansfield_rs=mansfield_rs,
                mansfield_slope=mansfield_slope,
                momentum_score=momentum_score,
                industry_flow=industry_flow,
                industry_trend=industry_trend,
                industry_flow_threshold=self.screener_config['leadership']['industry_flow_threshold'],
                stage=indicators.get('stage', 0) or 0,
                stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                score_cfg=self._score_cfg,
            )

            adx = indicators.get('adx', 0) or 0
            volume_ratio = indicators.get('volume_ratio', 1) or 1

            is_early_breakout, breakout_confidence, _ = detect_early_breakout(
                tightness_score=tightness,
                volume_ratio=volume_ratio,
                close=close,
                vah=indicators.get('vah', 0) or 0,
                clv=indicators.get('clv', 0) or 0,
                msb_type=indicators.get('msb_type', 'NONE'),
                price_change=price_change,
                vcp_detected=indicators.get('vcp_detected', False),
                vcp_confidence=indicators.get('vcp_confidence', 0),
                vcp_pivot_price=indicators.get('vcp_pivot_price', 0),
                pocket_pivot_detected=indicators.get('pocket_pivot_detected', False),
                pocket_pivot_confidence=indicators.get('pocket_pivot_confidence', 0),
                val=indicators.get('val', 0) or 0,
                poc=indicators.get('poc', 0) or 0,
                stage=indicators.get('stage', 0) or 0,
                stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                score_cfg=self._score_cfg,
            )

            entry_zone_score, _ = compute_entry_zone_score(close, indicators, score_cfg=self._score_cfg)
            is_pullback_entry, pullback_quality, _, _ = compute_pullback_entry(
                close, indicators, trend_score, score_cfg=self._score_cfg
            )
            base_quality, _ = compute_base_quality(close, indicators, score_cfg=self._score_cfg)

            lvn_zones = indicators.get('lvn_zones', []) or []
            in_liquidity_void = any(
                zone[0] <= close <= zone[1] for zone in lvn_zones
            )

        # =================================================================
        # DYNAMIC: Adaptive weighted sum (uses trial's screener_config)
        # =================================================================
        adaptive_weights = self.get_adaptive_weights(indicators)
        total_score = (
            trend_score * adaptive_weights['trend'] +
            momentum_score * adaptive_weights['momentum'] +
            volume_score * adaptive_weights['volume'] +
            volatility_score * adaptive_weights['volatility']
        )
        
        cfg_post = self.screener_config['post_score']
        total_score += (momentum_decay_score - 50) * cfg_post['momentum_decay_factor']
        total_score += (candlestick_score - 50) * cfg_post['candlestick_factor']
        total_score = max(0, min(100, total_score))
        
        # =================================================================
        # DYNAMIC: Penalty / Reward (uses trial's pr_engine config)
        # =================================================================
        msb_type = indicators.get('msb_type', 'NONE')
        poc_slope = indicators.get('poc_slope', 0) or 0
        z_poc = indicators.get('z_score_poc', 0) or 0
        adx = indicators.get('adx', 0) or 0
        volume_ratio = indicators.get('volume_ratio', 1) or 1
        industry_flow = indicators.get('industry_flow', 0) or 0
        industry_trend = indicators.get('industry_flow_5d_trend', 0) or 0
        
        ctx = PenaltyRewardContext(
            z_poc=z_poc,
            extension_dir=indicators.get('extension_direction', 'NEUTRAL'),
            current_zone=indicators.get('current_zone', 'NEUTRAL'),
            zone_test_score=indicators.get('zone_test_score', 50) or 50,
            in_liquidity_void=in_liquidity_void,
            trend_score=trend_score,
            msb_type=msb_type,
            structure_bias=indicators.get('structure_bias', 'NEUTRAL'),
            volume_ratio=volume_ratio,
            adx=adx,
            poc_slope=poc_slope,
            rs_ibd=rs_ibd,
            mansfield_rs=mansfield_rs,
            mansfield_slope=mansfield_slope,
            industry_flow=industry_flow,
            industry_trend=industry_trend,
            leadership_score=leadership_score,
            leader_status=leader_status,
            is_early_breakout=is_early_breakout,
            breakout_confidence=breakout_confidence,
            entry_zone_score=entry_zone_score,
            is_pullback_entry=is_pullback_entry,
            pullback_quality=pullback_quality,
            volume_ratio_3d_avg=indicators.get('volume_ratio_3d_avg', 1.0) or 1.0,
            atr_pct=indicators.get('atr_pct', 2.0) or 2.0,
            momentum_score=momentum_score,
            rsi=indicators.get('rsi', 50) or 50,
            rsi_divergence=indicators.get('rsi_divergence', 'NONE') or 'NONE',
            tightness_score=tightness,
            base_quality_score=base_quality,
            stage=indicators.get('stage', 0) or 0,
            stage_confirmed=indicators.get('stage_confirmed', False),
            stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
        )
        
        pre_pr_score = total_score
        total_score, _ = self.pr_engine.compute_all_adjustments(ctx, total_score)
        penalty_reward_delta = total_score - pre_pr_score
        
        # =================================================================
        # DYNAMIC: Signal classification (uses trial's signal_classifier)
        # =================================================================
        signal_result = self.signal_classifier.classify(
            total_score=pre_pr_score,
            trend_score=trend_score,
            momentum_score=momentum_score,
            volume_score=volume_score,
            volatility_score=volatility_score,
            indicators=indicators,
            stage=indicators.get('stage', 0) or 0,
            stage_confirmed=indicators.get('stage_confirmed', False),
            rs_ibd=rs_ibd,
            mansfield_rs=mansfield_rs,
            mansfield_slope=mansfield_slope,
            momentum_decay_score=momentum_decay_score,
            candlestick_score=candlestick_score,
            entry_zone_score=entry_zone_score,
            penalty_reward_delta=penalty_reward_delta,
            previous_signal=indicators.get('previous_signal', ''),
            signal_age=indicators.get('signal_age', 0) or 0,
            flip_count_5bar=indicators.get('flip_count_5bar', 0) or 0,
        )
        
        return ScoringResult(
            symbol=symbol,
            date=date,
            total_score=round(total_score, 2),
            trend_score=round(trend_score, 2),
            momentum_score=round(momentum_score, 2),
            volume_score=round(volume_score, 2),
            volatility_score=round(volatility_score, 2),
            signal=signal_result.signal,
            p_bullish=signal_result.p_bullish,
            p_neutral=signal_result.p_neutral,
            p_bearish=signal_result.p_bearish,
            signal_confidence=signal_result.confidence,
            leader_status=leader_status,
            leadership_score=round(leadership_score, 2),
            entry_zone_score=round(entry_zone_score, 2),
            is_early_breakout=is_early_breakout,
            breakout_confidence=round(breakout_confidence, 2),
            # v5.0: calibrated confidence
            calibrated_confidence=signal_result.calibrated_confidence,
        )
    
    def batch_score_from_snapshots(
        self,
        snapshots: List[Dict],
    ) -> pd.DataFrame:
        """
        Score a batch of indicator snapshots.
        
        Uses list-based accumulation for efficient DataFrame construction.
        
        Args:
            snapshots: List of dicts, each containing:
                - symbol, date, indicators, close, prev_close,
                  rs_ibd, mansfield_rs, mansfield_slope
        
        Returns:
            DataFrame with scoring results
        """
        # Pre-allocate lists for each column (faster than list of dicts)
        symbols = []
        dates = []
        total_scores = []
        trend_scores = []
        momentum_scores = []
        volume_scores = []
        volatility_scores = []
        signals = []
        p_bullish_list = []
        p_neutral_list = []
        p_bearish_list = []
        signal_confidence_list = []
        leader_status_list = []
        leadership_score_list = []
        entry_zone_score_list = []
        
        for snap in snapshots:
            try:
                # Shallow-copy indicators to avoid mutating shared snapshot
                # dicts — the same snapshots are reused across many trials.
                snap_indicators = dict(snap['indicators'])
                
                # Inject pre-computed candlestick_score
                if 'candlestick_score' in snap and 'candlestick_score' not in snap_indicators:
                    snap_indicators['candlestick_score'] = snap['candlestick_score']
                
                result = self.compute_from_snapshot(
                    symbol=snap['symbol'],
                    date=snap['date'],
                    indicators=snap_indicators,
                    close=snap['close'],
                    prev_close=snap.get('prev_close', snap['close']),
                    rs_ibd=snap.get('rs_ibd', 50),
                    mansfield_rs=snap.get('mansfield_rs', 0.0),
                    mansfield_slope=snap.get('mansfield_slope', 0.0),
                    _cached=snap.get('_cached'),
                )
                symbols.append(result.symbol)
                dates.append(result.date)
                total_scores.append(result.total_score)
                trend_scores.append(result.trend_score)
                momentum_scores.append(result.momentum_score)
                volume_scores.append(result.volume_score)
                volatility_scores.append(result.volatility_score)
                signals.append(result.signal)
                p_bullish_list.append(result.p_bullish)
                p_neutral_list.append(result.p_neutral)
                p_bearish_list.append(result.p_bearish)
                signal_confidence_list.append(result.signal_confidence)
                leader_status_list.append(result.leader_status)
                leadership_score_list.append(result.leadership_score)
                entry_zone_score_list.append(result.entry_zone_score)
            except Exception as e:
                # Skip failed symbols silently in batch mode
                continue
        
        if not symbols:
            return pd.DataFrame()
        
        return pd.DataFrame({
            'symbol': symbols,
            'date': dates,
            'total_score': total_scores,
            'trend_score': trend_scores,
            'momentum_score': momentum_scores,
            'volume_score': volume_scores,
            'volatility_score': volatility_scores,
            'signal': signals,
            'p_bullish': p_bullish_list,
            'p_neutral': p_neutral_list,
            'p_bearish': p_bearish_list,
            'signal_confidence': signal_confidence_list,
            'leader_status': leader_status_list,
            'leadership_score': leadership_score_list,
            'entry_zone_score': entry_zone_score_list,
        })
