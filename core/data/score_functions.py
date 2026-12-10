#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Score Functions Module - Independent scoring functions for Stock Screener

Mỗi hàm tính điểm cho một factor riêng biệt và trả về:
- score: float (0-100)
- breakdown: Dict chi tiết các sub-scores và adjustments
"""

import yaml
from copy import deepcopy
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from core.data.scaling import (
    linear_scale, sigmoid_scale, bell_curve, 
    capped_linear, zone_score, smooth_step,
    slope_adjusted_penalty, volatility_adjusted_threshold,
    calculate_tightness_score, detect_volume_exhaustion,
    percentile_to_score, calculate_breakout_confidence,
    asymmetric_scale  # For smooth asymmetric transitions
)


# =============================================================================
# SCORE FUNCTIONS CONFIG LOADER (singleton, loaded once at module level)
# =============================================================================

_SCORE_CONFIG_PATH = Path(__file__).parent.parent.parent / 'config' / 'score_functions_config.yaml'


def _deep_merge_score(base: dict, override: dict) -> dict:
    """Recursively merge override into base dict (deep copy, no shared refs).

    Every leaf value in the returned dict is an independent copy —
    mutating the result never affects *base* or *override*.
    """
    result: dict = {}
    for key in base:
        if key in override:
            bv, ov = base[key], override[key]
            if isinstance(bv, dict) and isinstance(ov, dict):
                result[key] = _deep_merge_score(bv, ov)
            else:
                result[key] = deepcopy(ov)
        else:
            result[key] = deepcopy(base[key])
    # Keys only in override (not in base)
    for key in override:
        if key not in result:
            result[key] = deepcopy(override[key])
    return result


def _get_default_score_config() -> dict:
    """Return default score functions configuration."""
    return {
        'leadership': {
            'weights': {'rs_ibd': 0.40, 'mansfield': 0.35, 'momentum': 0.15, 'industry': 0.10},
            'mansfield_sigmoid': {'center': 0, 'steepness': 0.1, 'out_min': -15, 'out_max': 15},
            'slope_asymmetric': {'center': 0, 'up_steepness': 0.8, 'down_steepness': 0.5, 'out_min': -10, 'out_max': 20},
            'industry_sigmoid': {'steepness': 0.10, 'out_min': -5, 'out_max': 80},
            'stage_weight': {0: 1.0, 1: 0.90, 2: 1.0, 3: 0.70, 4: 0.50},
            'status_thresholds': {
                'super_leader': {'score': 68, 'rs_ibd': 80, 'mansfield_rs_min': 0},
                'leader': {'score': 55, 'rs_ibd': 65},
                'emerging': {'score': 48, 'slope_min': 0.2},
                'outperformer': {'score': 38},
                'laggard': {'score_max': 25},
            },
        },
        'trend': {
            'weights': {'position': 0.25, 'crossover': 0.20, 'distance': 0.25, 'strength': 0.30},
            'position': {'ma200_steepness': 0.15, 'ma200_range': [-20, 20], 'ma50_steepness': 0.18, 'ma50_range': [-15, 15]},
            'crossover': {'ma_diff_steepness': 0.4, 'ma_diff_range': [-25, 25], 'cross_bonus_max': 15, 'cross_decay_days': 5},
            'distance': {'optimal_pct': 2.5, 'optimal_sigma': 4, 'optimal_peak': 20, 'mean_reversion_steepness': 0.8, 'mean_reversion_max': 15, 'oversold_center_atr': 3, 'oversold_steepness': 0.6, 'oversold_max': 10, 'weak_zone_center': -2.5, 'weak_zone_sigma': 3, 'weak_zone_peak': 5},
            'strength': {'adx_center': 22.5, 'adx_steepness': 0.2, 'di_range': [-35, 35], 'di_out_range': [-25, 25], 'sideway_threshold': 20, 'sideway_penalty_max': 10, 'rs_bonus_steepness': 0.15, 'rs_bonus_range': [-10, 10]},
            'adjustments': {'poc_steepness': 1.5, 'poc_range': [-8, 8], 'msb_bullish': 10, 'msb_bearish': -10, 'structure_bullish': 5, 'structure_bearish': -5, 'tightness_breakout_bonus': 8, 'tightness_bearish_penalty': 5},
        },
        'momentum': {
            'weights': {'oscillator': 0.35, 'macd': 0.35, 'rsi_momentum': 0.15, 'divergence': 0.15},
            'oscillator': {'mfi_center': 50, 'mfi_steepness': 0.06, 'mfi_range': [30, 70], 'neutral_sigma': 12, 'neutral_peak': 10, 'overbought_base': 75, 'oversold_base': 25, 'volatility_sensitivity': 2.5, 'extreme_max_penalty': 20, 'extreme_slope': 0.8},
            'macd': {'histogram_steepness': 0.1, 'histogram_range': [-25, 25], 'accel_steepness': 0.15, 'accel_range': [-10, 10], 'cross_bonus_max': 10, 'cross_decay_bars': 5},
            'rsi_momentum': {'level_steepness': 0.08, 'level_range': [-15, 15], 'sprint_threshold': 70, 'sprint_max_bonus': 8, 'overbought_decel_threshold': -1, 'overbought_max_penalty': 10, 'oversold_threshold': 30, 'oversold_max_bonus': 8},
            'divergence': {'confidence_impact': 30},
        },
        'volume': {
            'vol_strength_range': [-15, 30], 'alignment_steepness': 0.3, 'alignment_range': [-20, 20],
            'churning': {'vol_threshold': 1.8, 'price_threshold': 0.5, 'distribution_rsi': 65, 'distribution_z': 1.5, 'distribution_base_penalty': -15, 'accumulation_rsi': 35, 'accumulation_z': -1.0, 'accumulation_base_bonus': 10},
            'vwap': {'steepness': 0.5, 'range': [-5, 10]},
            'clv': {'vol_threshold': 1.5, 'steepness': 2.5, 'range': [-30, 30]},
            'sweep_impact': 15,
        },
        'volatility': {
            'atr_optimal': 2.75, 'atr_sigma': 1.5, 'atr_peak': 25,
            'high_vol_range': [6, 10], 'high_vol_penalty': 25,
            'low_vol_range': [0, 1], 'low_vol_penalty': 15,
        },
        'entry_zone': {
            'support': {'center': -5, 'steepness': 0.3, 'out_max': 25},
            'resistance': {'center': 3, 'steepness': 0.4, 'out_max': 25},
            'risk_reward': {'center': 2.0, 'steepness': 0.8, 'out_max': 25},
            'extension': {'sigma': 1.5, 'peak': 25},
            'demand_bonus': 10, 'supply_penalty': -15,
        },
        'pullback': {
            'ma20': {'dist_min': -3.0, 'dist_max': 2.0, 'base_quality': 50, 'rsi_optimal': 42.5, 'rsi_sigma': 12, 'rsi_peak': 18, 'dist_peak': 15, 'dist_sigma': 2},
            'ma50': {'dist_min': -4.0, 'dist_max': 2.0, 'trend_score_min': 55, 'base_quality': 45, 'rsi_optimal': 37.5, 'rsi_sigma': 10, 'rsi_peak': 20, 'dist_peak': 15, 'dist_sigma': 2.5, 'structure_bonus': 8},
            'min_trend_score': 50,
        },
        'base_quality': {
            'weights': {'tightness': 0.30, 'duration_peak': 20, 'position_peak': 20, 'volume_max': 20, 'higher_lows_max': 10},
            'duration': {'optimal': 30, 'sigma': 15},
            'position': {'sigma': 3},
            'volume': {'center': -0.8, 'steepness': 2.0},
            'higher_lows': {'center': 1.5, 'steepness': 1.0},
            'spring_bonus_cap': 5.0,
        },
        'early_breakout': {
            'tightness_min': 55, 'volume_ratio_min': 1.4, 'distance_to_vah_pct': 2.0,
            'clv_min': 0.4, 'price_change_min': 1.5, 'confidence_min': 50, 'conditions_min': 3,
            'vcp_confidence_min': 50, 'vcp_bonus_max': 20, 'vcp_pivot_bonus_max': 12, 'vcp_pivot_distance': 3.0,
            'pp_confidence_min': 50, 'pp_bonus_max': 15,
            'trigger_vcp_confidence': 60, 'trigger_pp_confidence': 60,
            'va_compression_range': [3, 15], 'va_compression_bonus': 5,
        },
        'pre_breakout': {
            'watching': {'vcp_confidence_min': 40, 'tightness_min': 60, 'base_confidence': 50},
            'ready': {'vcp_confidence_min': 60, 'tightness_min': 75, 'vcp_tightness_last_max': 5.0, 'volume_dry_up': 0.7, 'distance_to_pivot': 3.0, 'base_confidence': 75, 'confidence_cap': 98},
            'non_vcp': {'tightness_min': 70, 'volume_dry_up_3d': 0.7, 'volume_ratio_max': 0.8, 'base_confidence': 45, 'structure_bonus': 5},
        },
        'momentum_decay': {
            'weights': {'rsi_velocity': 0.30, 'mfi_velocity': 0.25, 'macd_accel': 0.25, 'structure_slope': 0.20},
            'rsi_velocity': {'slope_steepness': 0.8, 'slope_range': [-25, 25], 'accel_steepness': 1.5, 'accel_range': [-8, 8], 'overbought_level': 65, 'oversold_level': 35, 'context_max': 10},
            'mfi_velocity': {'slope_steepness': 0.8, 'slope_range': [-25, 25], 'accel_steepness': 1.5, 'accel_range': [-8, 8]},
            'macd_accel': {'change_steepness': 0.15, 'change_range': [-25, 25], 'fade_max': 10, 'recovery_max': 10},
            'structure_slope': {'poc_steepness': 1.5, 'poc_range': [-20, 20], 'curvature_steepness': 20, 'curvature_range': [-15, 15]},
        },
        'fibonacci': {
            'golden_zone_max_distance': 2.0,   # % max distance to trigger golden zone bonus
            'golden_zone_max_bonus': 10,        # Max entry zone bonus in golden zone
            'deep_retrace_bonus': 3.0,          # Bonus for deep retracement zone
            'extension_penalty': -5.0,          # Penalty when in extension zone
            'confluence_scale': 0.10,           # How much confluence_score contributes
        },
    }


def _load_score_config() -> dict:
    """Load score functions config from YAML with deep-merge fallback."""
    defaults = _get_default_score_config()
    try:
        with open(_SCORE_CONFIG_PATH, 'r', encoding='utf-8') as f:
            user_config = yaml.safe_load(f) or {}
            import logging
            logging.getLogger(__name__).info(f"Loaded YAML config from: {_SCORE_CONFIG_PATH}")
        # Convert stage_weight keys from string to int (YAML loads as str)
        if 'leadership' in user_config and 'stage_weight' in user_config.get('leadership', {}):
            sw = user_config['leadership']['stage_weight']
            user_config['leadership']['stage_weight'] = {int(k): v for k, v in sw.items()}
        return _deep_merge_score(defaults, user_config)
    except FileNotFoundError:
        return defaults
    except Exception as e:
        print(f"Warning: Could not load score_functions_config.yaml: {e}")
        return defaults


_SCORE_CFG = _load_score_config()


def build_score_config(overrides: Optional[dict] = None) -> dict:
    """Build a score config by merging overrides into the production singleton.

    This is the public API for ``ScoringEngine`` (and tests) to obtain a
    per-trial config that can be passed to scoring functions via their
    ``score_cfg`` keyword argument.

    Args:
        overrides: Partial dict to merge on top of ``_SCORE_CFG``.
                   Example: ``{'trend': {'weights': {'position': 0.30}}}``

    Returns:
        A **new** dict (deep-merged copy).  When *overrides* is ``None``
        the production singleton ``_SCORE_CFG`` is returned directly
        (no copy needed because callers never mutate it).
    """
    if not overrides:
        return deepcopy(_SCORE_CFG)
    return _deep_merge_score(_SCORE_CFG, overrides)


# =============================================================================
# LEADERSHIP & EARLY BREAKOUT DETECTION
# =============================================================================

def compute_leadership_score(
    rs_ibd: int,
    mansfield_rs: float,
    mansfield_slope: float,
    momentum_score: float,
    industry_flow: float = 0,
    industry_trend: float = 0,
    industry_flow_threshold: float = 10.0,
    # NEW: Stage context
    stage: int = 0,
    stage_name: str = 'UNKNOWN',
    *,
    score_cfg: Optional[dict] = None,
) -> Tuple[float, str, Dict[str, Any]]:
    """
    Tính điểm leadership dựa trên cross-sectional relative strength.
    
    Combines:
    1. RS IBD Percentile (40%): Cross-section ranking trong universe
    2. Mansfield RS + Slope (35%): Outperformance vs market + acceleration
    3. Momentum Score (15%): Technical momentum strength
    4. Industry Alignment (10%): Dòng tiền ngành đồng pha (penalizes outflow)
    
    Stage context: Soft weight multiplier on final score
    - Stage 2: 1.0x (best for leaders)
    - Stage 1: 0.9x (basing - potential)
    - Stage 3: 0.7x (topping - risk)
    - Stage 4: 0.5x (declining - high risk)
    
    Status classification: Score-driven with conditions as refinement
    - Score >= 68 + RS >= 80 + mansfield_rs > 0 → SUPER_LEADER
    - Score >= 55 + RS >= 65 → LEADER
    - Score >= 48 + slope rising → EMERGING_LEADER
    - Score >= 38 → OUTPERFORMER
    - Score < 25 → LAGGARD
    
    Args:
        rs_ibd: RS IBD percentile rank (1-99)
        mansfield_rs: Mansfield RS (% above/below 52w MA ratio)
        mansfield_slope: Mansfield RS slope (% per week)
        momentum_score: Technical momentum score (0-100)
        industry_flow: Industry money flow Z-score
        industry_trend: Industry flow 5-day trend
        industry_flow_threshold: Threshold for "aligned" industry flow
        stage: Stage number (1-4) from Stage Analysis
        stage_name: Stage name ('BASING', 'ADVANCING', 'TOPPING', 'DECLINING')
        
    Returns:
        (score 0-100, status, breakdown)
        status: 'SUPER_LEADER' | 'LEADER' | 'EMERGING_LEADER' | 'OUTPERFORMER' | 'NEUTRAL' | 'LAGGARD'
    """
    _cfg = score_cfg or _SCORE_CFG
    cfg = _cfg['leadership']
    w = cfg['weights']
    
    # Factor 1: RS IBD Percentile
    rs_component = percentile_to_score(rs_ibd) * w['rs_ibd']
    
    # Factor 2: Mansfield RS + Slope
    ms = cfg['mansfield_sigmoid']
    mansfield_base = sigmoid_scale(mansfield_rs, center=ms['center'], steepness=ms['steepness'],
                                   out_min=ms['out_min'], out_max=ms['out_max'])
    
    sa = cfg['slope_asymmetric']
    slope_bonus = asymmetric_scale(
        mansfield_slope,
        center=sa['center'],
        up_steepness=sa['up_steepness'],
        down_steepness=sa['down_steepness'],
        out_min=sa['out_min'],
        out_max=sa['out_max']
    )
    
    mansfield_component = max(0, min(100, 50 + mansfield_base + slope_bonus)) * w['mansfield']
    
    # Factor 3: Momentum Score
    momentum_component = momentum_score * w['momentum']
    
    # Factor 4: Industry Alignment (10%)
    # Smooth gradient based on flow strength + trend alignment
    # FIX L3: Allows penalty for industry outflow (out_min=-5 instead of 0)
    industry_aligned = (
        industry_flow > industry_flow_threshold and 
        industry_trend > 0
    )
    # Use sigmoid for smooth transition; negative flow → penalty, positive → bonus
    industry_alignment_factor = industry_flow * (1 + 0.1 * max(0, industry_trend))
    isig = cfg['industry_sigmoid']
    industry_component = sigmoid_scale(
        industry_alignment_factor,
        center=industry_flow_threshold * 0.5,
        steepness=isig['steepness'],
        out_min=isig['out_min'],
        out_max=isig['out_max']
    ) * w['industry']
    
    # Total leadership score (before stage weighting)
    leadership_score = rs_component + mansfield_component + momentum_component + industry_component
    
    # Stage-weighted leadership score (from config)
    stage_weight = cfg['stage_weight'].get(stage, 1.0)
    leadership_score *= stage_weight
    
    leadership_score = max(0, min(100, leadership_score))
    
    # FIX L1: Score-driven status classification with conditions as refinement
    # Status is primarily determined by score, with conditions for SUPER_LEADER/EMERGING
    # Score distribution: typical range 20-80, max achievable ~80-85
    status = 'NEUTRAL'
    st = cfg['status_thresholds']
    
    # SUPER_LEADER: High score + Top RS + outperforming
    if (leadership_score >= st['super_leader']['score'] and 
        rs_ibd >= st['super_leader']['rs_ibd'] and 
        mansfield_rs > st['super_leader']['mansfield_rs_min']):
        status = 'SUPER_LEADER'
    # LEADER: Good score + strong RS
    elif leadership_score >= st['leader']['score'] and rs_ibd >= st['leader']['rs_ibd']:
        status = 'LEADER'
    # EMERGING_LEADER: Decent score + RS accelerating
    elif leadership_score >= st['emerging']['score'] and mansfield_slope > st['emerging']['slope_min']:
        status = 'EMERGING_LEADER'
    # OUTPERFORMER: Above neutral score
    elif leadership_score >= st['outperformer']['score']:
        status = 'OUTPERFORMER'
    # LAGGARD: Low score
    elif leadership_score < st['laggard']['score_max']:
        status = 'LAGGARD'
    
    breakdown = {
        'rs_component': round(rs_component, 2),
        'mansfield_component': round(mansfield_component, 2),
        'mansfield_base': round(mansfield_base, 2),
        'slope_bonus': round(slope_bonus, 2),
        'momentum_component': round(momentum_component, 2),
        'industry_component': round(industry_component, 2),
        'industry_aligned': industry_aligned,
        # Stage context
        'stage': stage,
        'stage_name': stage_name,
        'stage_weight': stage_weight,
    }
    
    # NEW: Stage-based warnings (không affect score, chỉ add warnings)
    stage_warning = ''
    if stage == 4:
        stage_warning = f'CAUTION: Stock in Stage 4 (Declining) - leader status may be temporary'
    elif stage == 3:
        stage_warning = f'CAUTION: Stock in Stage 3 (Topping) - monitor for trend change'
    elif stage == 1:
        stage_warning = f'NOTE: Stock in Stage 1 (Basing) - potential early leader'
    # Stage 2: Best for leaders - no warning
    
    breakdown['stage_warning'] = stage_warning
    
    return round(leadership_score, 2), status, breakdown


def detect_early_breakout(
    tightness_score: float,
    volume_ratio: float,
    close: float,
    vah: float,
    clv: float,
    msb_type: str,
    price_change: float = 0,
    # NEW: VCP & Pocket Pivot parameters
    vcp_detected: bool = False,
    vcp_confidence: float = 0,
    vcp_pivot_price: float = 0,
    pocket_pivot_detected: bool = False,
    pocket_pivot_confidence: float = 0,
    # NEW: Volume Profile compression
    val: float = 0,
    poc: float = 0,
    # NEW: Stage context
    stage: int = 0,
    stage_name: str = 'UNKNOWN',
    *,
    score_cfg: Optional[dict] = None,
) -> Tuple[bool, float, Dict[str, Any]]:
    """
    Phát hiện tín hiệu early breakout: tightness → breakout + volume surge.
    
    Điều kiện breakout (code thresholds):
    1. Tightness Phase: tightness_score >= 55 (compression)
    2. Volume Surge: volume_ratio >= 1.4 (institutional interest)
    3. Price Breakout: close within 2% of or above VAH
    4. CLV Confirmation: clv > 0.4 or price_change > 1.5%
    5. Structure: MSB bullish → confidence bonus (applied BEFORE decision)
    6. VCP pattern detected → confidence boost (diminishing returns)
    7. Pocket Pivot detected → confidence boost (diminishing returns)
    8. Stage context → Stage 4 invalidates breakout, Stage 3 adds caution
    
    Breakout requires: (3+ conditions AND confidence >= 50) OR VCP/PP trigger
    VCP/PP trigger: detected + confidence >= 60 + at least 1 basic condition
    
    Args:
        tightness_score: 0-100, from calculate_tightness_score()
        volume_ratio: Current volume / 20-day average
        close: Current close price
        vah: Value Area High (resistance level)
        clv: Close Location Value (-1 to +1)
        msb_type: Market Structure Break type ('BULLISH', 'BEARISH', 'NONE')
        price_change: % price change from previous close
        vcp_detected: True if VCP pattern is detected
        vcp_confidence: VCP confidence score (0-100)
        vcp_pivot_price: VCP pivot price for entry
        pocket_pivot_detected: True if Pocket Pivot is detected
        pocket_pivot_confidence: Pocket Pivot confidence (0-100)
        stage: Stage number (1-4) from Stage Analysis
        stage_name: Stage name ('BASING', 'ADVANCING', 'TOPPING', 'DECLINING')
        
    Returns:
        (is_breakout, confidence 0-100, breakdown)
    """
    # Calculate distance to resistance (VAH)
    distance_to_vah_pct = 0.0
    if vah > 0:
        distance_to_vah_pct = (vah - close) / vah * 100  # Positive = below, negative = above
    
    # Use the helper function for confidence calculation
    msb_bullish = msb_type == 'BULLISH'
    confidence = calculate_breakout_confidence(
        tightness_score=tightness_score,
        volume_ratio=volume_ratio,
        distance_to_resistance_pct=distance_to_vah_pct,
        clv=clv,
        msb_bullish=msb_bullish
    )
    
    # Check individual conditions (from config)
    _cfg = score_cfg or _SCORE_CFG
    eb_cfg = _cfg['early_breakout']
    has_tightness = tightness_score >= eb_cfg['tightness_min']
    has_volume = volume_ratio >= eb_cfg['volume_ratio_min']
    near_breakout = distance_to_vah_pct <= eb_cfg['distance_to_vah_pct']
    has_conviction = clv > eb_cfg['clv_min'] or price_change > eb_cfg['price_change_min']
    
    # VCP bonus with diminishing returns (FIX B2)
    # When confidence is already high, bonus is reduced to avoid inflation
    vcp_raw_bonus = 0.0
    pp_raw_bonus = 0.0
    
    if vcp_detected and vcp_confidence >= eb_cfg['vcp_confidence_min']:
        vcp_raw_bonus = min(eb_cfg['vcp_bonus_max'], vcp_confidence * 0.2)
        
        # Extra bonus if price near VCP pivot price (smooth decay)
        if vcp_pivot_price > 0 and close > 0:
            distance_to_pivot = abs(vcp_pivot_price - close) / close * 100
            pivot_bonus = linear_scale(distance_to_pivot, in_min=0, in_max=eb_cfg['vcp_pivot_distance'], 
                                       out_min=eb_cfg['vcp_pivot_bonus_max'], out_max=0)
            vcp_raw_bonus += pivot_bonus
    
    # Pocket Pivot bonus
    if pocket_pivot_detected and pocket_pivot_confidence >= eb_cfg['pp_confidence_min']:
        pp_raw_bonus = min(eb_cfg['pp_bonus_max'], pocket_pivot_confidence * 0.15)
    
    # Apply diminishing returns: bonus * (1 - confidence/200)
    # At confidence=0: full bonus; at confidence=80: 60% bonus; at confidence=100: 50% bonus
    total_raw_bonus = vcp_raw_bonus + pp_raw_bonus
    if total_raw_bonus > 0:
        diminishing_factor = max(0.3, 1.0 - confidence / 200.0)
        confidence += total_raw_bonus * diminishing_factor
    
    # FIX B3: MSB bonus applied BEFORE is_breakout decision
    # Allows edge cases (confidence ~48) to cross threshold with MSB confirmation
    if msb_bullish:
        confidence = min(100, confidence * 1.08)
    
    # VA Width compression: narrow VA + breakout = higher quality (Coiled Spring)
    va_width_pct = 0.0
    va_compression_bonus = 0.0
    if vah > 0 and val > 0:
        poc_proxy = poc if poc > 0 else (vah + val) / 2
        if poc_proxy > 0:
            va_width_pct = (vah - val) / poc_proxy * 100
            va_r = eb_cfg['va_compression_range']
            va_compression_bonus = linear_scale(va_width_pct, in_min=va_r[0], in_max=va_r[1], 
                                                out_min=eb_cfg['va_compression_bonus'], out_max=0)
            diminishing = max(0.3, 1.0 - confidence / 200.0)
            confidence += va_compression_bonus * diminishing
    
    # Early breakout requires at least 3 of 4 conditions + minimum confidence
    # OR VCP/Pocket Pivot detected with high confidence
    conditions_met = sum([has_tightness, has_volume, near_breakout, has_conviction])
    
    # VCP or Pocket Pivot can trigger early breakout independently
    vcp_trigger = vcp_detected and vcp_confidence >= eb_cfg['trigger_vcp_confidence'] and conditions_met >= 1
    pp_trigger = pocket_pivot_detected and pocket_pivot_confidence >= eb_cfg['trigger_pp_confidence'] and conditions_met >= 1
    
    is_breakout = (conditions_met >= eb_cfg['conditions_min'] and confidence >= eb_cfg['confidence_min']) or vcp_trigger or pp_trigger
    
    # Determine signal type
    signal_type = 'NONE'
    if is_breakout:
        if vcp_trigger:
            signal_type = 'VCP'
        elif pp_trigger:
            signal_type = 'POCKET_PIVOT'
        else:
            signal_type = 'STANDARD'
    
    # NEW: Stage context affects breakout validity (không affect confidence score)
    stage_valid_breakout = True
    stage_message = ''
    
    if stage == 4:
        # Stage 4 = downtrend → breakouts very risky, filter out
        stage_valid_breakout = False
        stage_message = 'INVALID: Stock in Stage 4 (Declining)'
    elif stage == 3:
        # Stage 3 = topping → breakouts less reliable
        stage_message = 'CAUTION: Stock in Stage 3 (Topping)'
    elif stage == 1:
        # Stage 1 = basing → breakout could signal Stage 1→2 transition
        stage_message = 'EARLY: Potential Stage 1→2 transition'
    # stage == 2: breakout is most reliable, no message
    
    # Only flag is_breakout if stage is valid
    if not stage_valid_breakout:
        is_breakout = False
        signal_type = 'NONE'
    
    breakdown = {
        'has_tightness': has_tightness,
        'has_volume': has_volume,
        'near_breakout': near_breakout,
        'has_conviction': has_conviction,
        'conditions_met': conditions_met,
        'distance_to_vah_pct': round(distance_to_vah_pct, 2),
        'tightness_score': round(tightness_score, 2),
        'volume_ratio': round(volume_ratio, 2),
        'clv': round(clv, 2),
        # NEW: VCP & Pocket Pivot info
        'vcp_detected': vcp_detected,
        'vcp_confidence': round(vcp_confidence, 2),
        'pocket_pivot_detected': pocket_pivot_detected,
        'pocket_pivot_confidence': round(pocket_pivot_confidence, 2),
        'signal_type': signal_type,
        # NEW: VA width compression
        'va_width_pct': round(va_width_pct, 2),
        'va_compression_bonus': round(va_compression_bonus, 2),
        # NEW: Stage context
        'stage': stage,
        'stage_name': stage_name,
        'stage_valid': stage_valid_breakout,
        'stage_message': stage_message,
    }
    
    return is_breakout, round(min(100, confidence), 2), breakdown


def detect_pre_breakout(
    tightness_score: float,
    volume_ratio: float,
    volume_ratio_3d_avg: float,
    close: float,
    vcp_detected: bool,
    vcp_confidence: float,
    vcp_pivot_price: float,
    vcp_tightness_last: float,
    msb_type: str,
    structure_bias: str = 'NEUTRAL',
    # NEW: Volume Profile compression
    vah: float = 0,
    val: float = 0,
    poc: float = 0,
    # FIX P1: Stage context
    stage: int = 0,
    stage_name: str = 'UNKNOWN',
    *,
    score_cfg: Optional[dict] = None,
) -> Tuple[str, float, Dict[str, Any]]:
    """
    Phát hiện tín hiệu PRE-breakout - sớm hơn 1-3 phiên trước khi breakout thực sự.
    
    Multi-Stage Alert System:
    - WATCHING: VCP/consolidation detected, tightness tăng, volume bắt đầu giảm
    - READY: Tightness extreme, volume dry-up confirmed, giá gần pivot
    - TRIGGERED: → chuyển về detect_early_breakout()
    
    Stage context (FIX P1): Stage 4 invalidates pre-breakout signals.
    Non-VCP path (U5): Consolidation without VCP can qualify for WATCHING.
    
    Args:
        tightness_score: 0-100, from calculate_tightness_score()
        volume_ratio: Current volume / 20-day average
        volume_ratio_3d_avg: 3-day average volume ratio
        close: Current close price
        vcp_detected: True if VCP pattern is detected
        vcp_confidence: VCP confidence score (0-100)
        vcp_pivot_price: VCP pivot price for entry
        vcp_tightness_last: VCP last contraction tightness (%)
        msb_type: Market Structure Break type ('BULLISH', 'BEARISH', 'NONE')
        structure_bias: 'BULLISH', 'BEARISH', or 'NEUTRAL'
        stage: Stage number (1-4) from Stage Analysis
        stage_name: Stage name ('BASING', 'ADVANCING', 'TOPPING', 'DECLINING')
        
    Returns:
        (stage, confidence 0-100, breakdown)
        stage: 'WATCHING' | 'READY' | 'NONE'
    """
    pre_stage = 'NONE'
    confidence = 0.0
    va_width_pct = 0.0
    va_compression_bonus = 0.0
    
    # FIX P1: Stage 4 (declining) invalidates pre-breakout — exit early
    stage_valid = True
    stage_message = ''
    if stage == 4:
        stage_valid = False
        stage_message = 'INVALID: Stock in Stage 4 (Declining) - pre-breakout filtered'
    elif stage == 3:
        stage_message = 'CAUTION: Stock in Stage 3 (Topping)'
    elif stage == 1:
        stage_message = 'NOTE: Stock in Stage 1 (Basing) - potential early signal'
    
    if not stage_valid:
        breakdown = {
            'watching_conditions': {},
            'watching_met': 0,
            'ready_conditions': {},
            'ready_met': 0,
            'non_vcp_watching_conditions': {},
            'non_vcp_watching_met': 0,
            'tightness_score': round(tightness_score, 2),
            'volume_ratio': round(volume_ratio, 2),
            'volume_ratio_3d_avg': round(volume_ratio_3d_avg, 2),
            'vcp_detected': vcp_detected,
            'vcp_confidence': round(vcp_confidence, 2),
            'vcp_tightness_last': round(vcp_tightness_last, 2),
            'distance_to_pivot_pct': 0.0,
            'msb_type': msb_type,
            'structure_bias': structure_bias,
            'days_estimate': -1,
            'va_width_pct': 0.0,
            'va_compression_bonus': 0.0,
            'stage': stage,
            'stage_name': stage_name,
            'stage_valid': stage_valid,
            'stage_message': stage_message,
        }
        return 'NONE', 0.0, breakdown
    
    # Calculate distance to pivot price
    distance_to_pivot_pct = 0.0
    if vcp_pivot_price > 0 and close > 0:
        distance_to_pivot_pct = abs(vcp_pivot_price - close) / close * 100
    
    # Check if structure is not bearish (basic requirement)
    structure_ok = msb_type != 'BEARISH' and structure_bias != 'BEARISH'
    
    # ===== WATCHING STAGE CONDITIONS (VCP path) =====
    _cfg = score_cfg or _SCORE_CFG
    pb_cfg = _cfg['pre_breakout']
    pb_w = pb_cfg['watching']
    watching_conditions = {
        'vcp_pattern': vcp_detected and vcp_confidence >= pb_w['vcp_confidence_min'],
        'tightness_building': tightness_score >= pb_w['tightness_min'],
        'volume_declining': volume_ratio < 1.0,
        'structure_intact': structure_ok
    }
    
    watching_met = sum(watching_conditions.values())
    
    # FIX U5: Non-VCP WATCHING path
    # Tight consolidation + volume contraction + bullish structure can qualify
    # without VCP — captures cup-and-handle, flat base, etc.
    structure_bullish = structure_bias == 'BULLISH' or msb_type == 'BULLISH'
    pb_nvcp = pb_cfg['non_vcp']
    non_vcp_watching_conditions = {
        'tightness_high': tightness_score >= pb_nvcp['tightness_min'],
        'volume_dry_up': volume_ratio_3d_avg < pb_nvcp['volume_dry_up_3d'],
        'volume_declining': volume_ratio < pb_nvcp['volume_ratio_max'],
        'structure_bullish': structure_bullish,
        'structure_intact': structure_ok,
    }
    non_vcp_watching_met = sum(non_vcp_watching_conditions.values())
    
    # ===== READY STAGE CONDITIONS =====
    # Conditions are mature - breakout imminent (1-3 sessions)
    # FIX: Read all thresholds from config (were hardcoded → optimizer gradient = 0)
    pb_r = pb_cfg['ready']
    ready_conditions = {
        'vcp_strong': vcp_detected and vcp_confidence >= pb_r['vcp_confidence_min'],
        'tightness_extreme': tightness_score >= pb_r['tightness_min'] or (vcp_tightness_last <= pb_r['vcp_tightness_last_max'] and vcp_tightness_last > 0),
        'volume_dry_up': volume_ratio_3d_avg < pb_r['volume_dry_up'],
        'near_pivot': distance_to_pivot_pct <= pb_r['distance_to_pivot'] if vcp_pivot_price > 0 else False,
        'structure_intact': structure_ok
    }
    
    ready_met = sum(ready_conditions.values())
    
    # ===== STAGE DETERMINATION =====
    if ready_met >= 4:
        pre_stage = 'READY'
        confidence = pb_r['base_confidence']
        
        # VCP confidence contribution: smooth 0-8 based on 55-80 range
        vcp_contrib = linear_scale(vcp_confidence, in_min=55, in_max=80, out_min=0, out_max=8)
        confidence += vcp_contrib
        
        # Tightness contribution: smooth 0-7 based on 70-85 range
        tightness_contrib = linear_scale(tightness_score, in_min=70, in_max=85, out_min=0, out_max=7)
        confidence += tightness_contrib
        
        # VCP last tightness contribution (inverted: lower is better)
        if vcp_tightness_last > 0 and vcp_tightness_last <= 6.0:
            vcp_last_contrib = linear_scale(vcp_tightness_last, in_min=0, in_max=6, out_min=4, out_max=0)
            confidence += vcp_last_contrib
        
        # Volume dry-up contribution: smooth 0-4 based on 0.3-0.7 range
        dry_up_contrib = linear_scale(volume_ratio_3d_avg, in_min=0.3, in_max=0.7, out_min=4, out_max=0)
        confidence += dry_up_contrib
        
        confidence = min(pb_r['confidence_cap'], confidence)
        
        # VA Width compression bonus (Coiled Spring detection)
        va_width_pct = 0.0
        va_compression_bonus = 0.0
        if vah > 0 and val > 0 and poc > 0:
            va_width_pct = (vah - val) / poc * 100
            # Narrower VA width = more compression = higher confidence
            # Smooth: 2% width = 8pts bonus, 5% = 4pts, 10%+ = 0pts
            va_compression_bonus = linear_scale(va_width_pct, in_min=2, in_max=10, out_min=8, out_max=0)
            confidence += va_compression_bonus
            confidence = min(pb_r['confidence_cap'], confidence)
            
    elif watching_met >= 3:
        pre_stage = 'WATCHING'
        confidence = pb_w['base_confidence']
        
        # VCP detected bonus: smooth based on vcp_confidence
        if vcp_detected:
            vcp_bonus = linear_scale(vcp_confidence, in_min=30, in_max=70, out_min=0, out_max=15)
            confidence += vcp_bonus
        
        # Tightness bonus: smooth 0-10 based on 55-75 range
        tightness_bonus = linear_scale(tightness_score, in_min=55, in_max=75, out_min=0, out_max=10)
        confidence += tightness_bonus
        
        # Volume contraction bonus: smooth 0-6 based on 0.5-1.0 range (lower is better)
        volume_bonus = linear_scale(volume_ratio, in_min=0.5, in_max=1.0, out_min=6, out_max=0)
        confidence += volume_bonus
    
    # FIX U5: Non-VCP WATCHING path (only if VCP path didn't already qualify)
    elif non_vcp_watching_met >= 4:
        pre_stage = 'WATCHING'
        confidence = pb_nvcp['base_confidence']
        
        # Tightness bonus: smooth 0-12 based on 65-85 range
        tightness_bonus = linear_scale(tightness_score, in_min=65, in_max=85, out_min=0, out_max=12)
        confidence += tightness_bonus
        
        # Volume dry-up bonus: smooth 0-8 based on 0.3-0.8 range
        vol_bonus = linear_scale(volume_ratio_3d_avg, in_min=0.3, in_max=0.8, out_min=8, out_max=0)
        confidence += vol_bonus
        
        # Structure bullish bonus
        if structure_bullish:
            confidence += pb_nvcp['structure_bonus']
    
    # VA Width compression for WATCHING path only (READY path handles its own VA logic above)
    if pre_stage == 'WATCHING' and vah > 0 and val > 0 and poc > 0:
        va_width_pct = (vah - val) / poc * 100
        # Lighter bonus for WATCHING (not yet at breakout)
        va_compression_bonus = linear_scale(va_width_pct, in_min=3, in_max=12, out_min=5, out_max=0)
        confidence += va_compression_bonus
            
    # Ensure confidence is within bounds
    confidence = max(0, min(100, confidence))
    
    # ===== DAYS ESTIMATE =====
    # Rough estimate of days to potential breakout
    days_estimate = -1  # Unknown
    if pre_stage == 'READY':
        days_estimate = 1  # Imminent: 1-2 sessions
    elif pre_stage == 'WATCHING':
        days_estimate = 3  # Building: 2-5 sessions
    
    breakdown = {
        # Conditions
        'watching_conditions': watching_conditions,
        'watching_met': watching_met,
        'non_vcp_watching_conditions': non_vcp_watching_conditions,
        'non_vcp_watching_met': non_vcp_watching_met,
        'ready_conditions': ready_conditions,
        'ready_met': ready_met,
        # Inputs
        'tightness_score': round(tightness_score, 2),
        'volume_ratio': round(volume_ratio, 2),
        'volume_ratio_3d_avg': round(volume_ratio_3d_avg, 2),
        'vcp_detected': vcp_detected,
        'vcp_confidence': round(vcp_confidence, 2),
        'vcp_tightness_last': round(vcp_tightness_last, 2),
        'distance_to_pivot_pct': round(distance_to_pivot_pct, 2),
        'msb_type': msb_type,
        'structure_bias': structure_bias,
        # Output
        'days_estimate': days_estimate,
        # VA width compression
        'va_width_pct': round(va_width_pct, 2),
        'va_compression_bonus': round(va_compression_bonus, 2),
        # Stage context
        'stage': stage,
        'stage_name': stage_name,
        'stage_valid': stage_valid,
        'stage_message': stage_message,
    }
    
    return pre_stage, round(confidence, 2), breakdown


def compute_trend_score(close: float, indicators: Dict[str, Any], *, score_cfg: Optional[dict] = None) -> Tuple[float, Dict[str, Any]]:
    """
    Tính điểm xu hướng (Trend Factor) với smooth scaling.
    
    Bao gồm 4 sub-factors:
    1. Price Position (25%): Vị trí giá so với MA dài hạn
    2. MA Crossover (20%): Cấu trúc SMA20/50
    3. Distance to MA (25%): Khoảng cách từ giá đến SMA20
    4. Trend Strength (30%): ADX + DI direction
    
    Plus adjustments từ Market Structure (POC, MSB/CHoCH)
    
    Args:
        close: Giá đóng cửa hiện tại
        indicators: Dict chứa các chỉ báo kỹ thuật
        
    Returns:
        (score, breakdown) - score 0-100 và chi tiết các sub-scores
    """
    sma_20 = indicators.get('sma_20')
    sma_50 = indicators.get('sma_50')
    sma_200 = indicators.get('sma_200')
    adx = indicators.get('adx', 0) or 0
    plus_di = indicators.get('plus_di', 0) or 0
    minus_di = indicators.get('minus_di', 0) or 0
    
    # Resolve config: per-trial override or production singleton
    _cfg = score_cfg or _SCORE_CFG
    t_cfg = _cfg['trend']
    
    # ===== SUB-FACTOR 1: PRICE POSITION (25%) =====
    # Smooth scaling dựa trên % distance from MA
    t_pos = t_cfg['position']
    position_score = 50.0
    
    if sma_200 and sma_200 > 0:
        pct_from_200 = (close - sma_200) / sma_200 * 100
        position_score += sigmoid_scale(pct_from_200, center=0, steepness=t_pos['ma200_steepness'], 
                                        out_min=t_pos['ma200_range'][0], out_max=t_pos['ma200_range'][1])
    
    if sma_50 and sma_50 > 0:
        pct_from_50 = (close - sma_50) / sma_50 * 100
        position_score += sigmoid_scale(pct_from_50, center=0, steepness=t_pos['ma50_steepness'], 
                                        out_min=t_pos['ma50_range'][0], out_max=t_pos['ma50_range'][1])
    
    position_score = max(0, min(100, position_score))
    
    # ===== SUB-FACTOR 2: MA CROSSOVER (20%) =====
    t_cross = t_cfg['crossover']
    crossover_score = 50.0
    
    if sma_20 and sma_50 and sma_50 > 0:
        # % difference between SMA20 and SMA50
        ma_diff_pct = (sma_20 - sma_50) / sma_50 * 100
        crossover_score += sigmoid_scale(ma_diff_pct, center=0, steepness=t_cross['ma_diff_steepness'],
                                         out_min=t_cross['ma_diff_range'][0], out_max=t_cross['ma_diff_range'][1])
        
        # Bonus cho recent crossover (decay over time)
        if indicators.get('recent_golden_cross'):
            days_ago = indicators.get('cross_days_ago', t_cross['cross_decay_days'])
            crossover_score += linear_scale(days_ago, in_min=0, in_max=t_cross['cross_decay_days'], 
                                            out_min=t_cross['cross_bonus_max'], out_max=0)
        elif indicators.get('recent_death_cross'):
            days_ago = indicators.get('cross_days_ago', t_cross['cross_decay_days'])
            crossover_score -= linear_scale(days_ago, in_min=0, in_max=t_cross['cross_decay_days'], 
                                            out_min=t_cross['cross_bonus_max'], out_max=0)
    
    crossover_score = max(0, min(100, crossover_score))
    
    # ===== SUB-FACTOR 3: DISTANCE TO MA (25%) =====
    # Implements Mean Reversion Risk Score with ATR-normalized distance
    t_dist = t_cfg['distance']
    distance_score = 50.0
    mean_reversion_risk = 0.0
    dynamic_threshold_atr = 3.0  # Default in ATR units
    distance_atr = 0.0
    
    if sma_20 and sma_20 > 0:
        distance_pct = (close - sma_20) / sma_20 * 100
        
        # ATR-normalized distance for cross-sectionally fair mean reversion
        atr = indicators.get('atr', 0) or 0
        if atr > 0:
            distance_atr = (close - sma_20) / atr
        else:
            # Fallback: assume ATR ~ 3% of price (middle of typical range)
            distance_atr = distance_pct / 3.0
        
        # Bell curve: optimal at +2.5% (healthy uptrend) — keep % for local pattern
        optimal_bonus = bell_curve(distance_pct, optimal=t_dist['optimal_pct'],
                                   sigma=t_dist['optimal_sigma'], peak_score=t_dist['optimal_peak'])
        distance_score += optimal_bonus
        
        # === MEAN REVERSION RISK SCORE (ATR-normalized, cross-sectionally fair) ===
        # Dynamic threshold in ATR units: strong MA slope allows more extension
        ema_20_slope_pct = indicators.get('ema_20_slope_pct', 0) or 0
        # If MA20 rising 0.5%/day, allow up to 4 ATR; if flat, only 2.5 ATR
        dynamic_threshold_atr = 2.5 + min(1.5, max(0, ema_20_slope_pct * 3))  # 2.5-4.0 ATR
        
        # 1. Mean reversion penalty: smooth fade-in around ATR threshold
        mean_reversion_risk = sigmoid_scale(
            distance_atr, center=dynamic_threshold_atr, steepness=t_dist['mean_reversion_steepness'],
            out_min=0, out_max=t_dist['mean_reversion_max']
        )
        distance_score -= mean_reversion_risk
        
        # 2. Oversold bonus: ATR-normalized
        oversold_bonus = sigmoid_scale(
            -distance_atr, center=t_dist['oversold_center_atr'], steepness=t_dist['oversold_steepness'],
            out_min=0, out_max=t_dist['oversold_max']
        )
        distance_score += oversold_bonus
        
        # 3. Weak zone penalty: bell curve centered at -2.5% (local pattern, keep %)
        weak_penalty = bell_curve(distance_pct, optimal=t_dist['weak_zone_center'],
                                  sigma=t_dist['weak_zone_sigma'], peak_score=t_dist['weak_zone_peak'])
        distance_score -= weak_penalty
    
    # MA curvature bonus
    ema_20_slope = indicators.get('ema_20_slope', 0) or 0
    ema_20_curvature = indicators.get('ema_20_curvature', 0) or 0
    if ema_20_curvature > 0 and ema_20_slope > 0:
        # Smooth bonus based on curvature magnitude
        curvature_bonus = sigmoid_scale(ema_20_curvature, center=0, steepness=20,
                                        out_min=0, out_max=10)
        distance_score += curvature_bonus
    
    distance_score = max(0, min(100, distance_score))
    
    # ===== SUB-FACTOR 4: TREND STRENGTH via ADX (30%) =====
    t_str = t_cfg['strength']
    strength_score = 50.0
    
    # ADX strength factor: sigmoid
    adx_factor = sigmoid_scale(adx, center=t_str['adx_center'], steepness=t_str['adx_steepness'], out_min=0, out_max=1)
    
    # DI difference scoring: smooth instead of binary
    di_diff = plus_di - minus_di
    di_out = t_str.get('di_out_range', t_str['di_range'])
    di_score = linear_scale(di_diff, in_min=t_str['di_range'][0], in_max=t_str['di_range'][1],
                            out_min=di_out[0], out_max=di_out[1])
    
    # Apply ADX factor (only count DI when ADX shows trend)
    strength_score += di_score * adx_factor
    
    # Sideway penalty when ADX < threshold
    if adx < t_str['sideway_threshold']:
        strength_score -= linear_scale(adx, in_min=t_str['sideway_threshold'] - 10, in_max=t_str['sideway_threshold'],
                                       out_min=t_str['sideway_penalty_max'], out_max=0)
    
    # Relative Strength bonus (independent)
    rs = indicators.get('relative_strength', 0) or 0
    rs_bonus = sigmoid_scale(rs, center=0, steepness=t_str['rs_bonus_steepness'],
                             out_min=t_str['rs_bonus_range'][0], out_max=t_str['rs_bonus_range'][1])
    strength_score += rs_bonus
    
    strength_score = max(0, min(100, strength_score))
    
    # ===== TỔNG HỢP TREND FACTOR =====
    tw = t_cfg['weights']
    trend_score = (
        position_score * tw['position'] +
        crossover_score * tw['crossover'] +
        distance_score * tw['distance'] +
        strength_score * tw['strength']
    )
    
    # ===== MARKET STRUCTURE ADJUSTMENTS =====
    poc_adjustment = 0.0
    msb_adjustment = 0.0
    structure_adjustment = 0.0
    
    # POC Slope adjustment
    poc_slope = indicators.get('poc_slope', 0) or 0
    # Smooth adjustment: -1 -> +1 slope maps to -8 -> +8
    poc_adjustment = sigmoid_scale(poc_slope, center=0, steepness=1.5,
                                   out_min=-8, out_max=8)
    trend_score += poc_adjustment
    
    # MSB/CHoCH adjustment
    msb_detected = indicators.get('msb_detected', False)
    msb_type = indicators.get('msb_type', 'NONE')
    
    t_adj = t_cfg['adjustments']
    if msb_detected:
        if msb_type == 'BULLISH':
            msb_adjustment = t_adj['msb_bullish']
        elif msb_type == 'BEARISH':
            msb_adjustment = t_adj['msb_bearish']
    trend_score += msb_adjustment
    
    # Structure bias adjustment
    structure_bias = indicators.get('structure_bias', 'NEUTRAL')
    if structure_bias == 'BULLISH':
        structure_adjustment = t_adj['structure_bullish']
    elif structure_bias == 'BEARISH':
        structure_adjustment = t_adj['structure_bearish']
    trend_score += structure_adjustment
    
    # === IMPROVEMENT 3: TIGHTNESS SCORE (Consolidation Detection) ===
    # High tightness = compressed price action, often precedes breakout
    bb_width_pct = indicators.get('bb_width_pct', 8) or 8
    atr_ratio_20 = indicators.get('atr_ratio_20', 1) or 1
    
    # Calculate MA convergence (how close are MA20 and MA50)
    ma_convergence_pct = 0
    if sma_20 and sma_50 and sma_50 > 0:
        ma_convergence_pct = abs(sma_20 - sma_50) / sma_50 * 100
    
    tightness = calculate_tightness_score(bb_width_pct, atr_ratio_20, ma_convergence_pct)
    tightness_adjustment = 0.0
    
    # High tightness + bullish structure = breakout potential
    if tightness > 60:
        if structure_bias == 'BULLISH' or (msb_detected and msb_type == 'BULLISH'):
            tightness_adjustment = linear_scale(tightness, in_min=60, in_max=90,
                                                out_min=0, out_max=8)
        elif structure_bias == 'BEARISH':
            tightness_adjustment = -linear_scale(tightness, in_min=60, in_max=90,
                                                  out_min=0, out_max=5)
    trend_score += tightness_adjustment
    
    trend_score = max(0, min(100, trend_score))
    
    breakdown = {
        'position_score': round(position_score, 2),
        'crossover_score': round(crossover_score, 2),
        'distance_score': round(distance_score, 2),
        'strength_score': round(strength_score, 2),
        'poc_adjustment': round(poc_adjustment, 2),
        'msb_adjustment': round(msb_adjustment, 2),
        'structure_adjustment': round(structure_adjustment, 2),
        'tightness_score': round(tightness, 2),
        'tightness_adjustment': round(tightness_adjustment, 2),
        # ATR-normalized distance metrics
        'distance_atr': round(distance_atr, 2),
        'dynamic_threshold_atr': round(dynamic_threshold_atr, 2),
        'mean_reversion_risk': round(mean_reversion_risk, 2),
    }
    
    return round(trend_score, 2), breakdown


def compute_momentum_score(indicators: Dict[str, Any], *, score_cfg: Optional[dict] = None) -> Tuple[float, Dict[str, Any]]:
    """
    Tính điểm động lượng (Momentum Factor) với smooth scaling.
    
    Bao gồm 4 sub-factors:
    1. Oscillator via MFI (35%): Money Flow Index với volume confirmation
    2. Trend Momentum via MACD (35%): MACD histogram direction (pure MACD, no RSI)
    3. RSI Momentum (15%): RSI level + slope for leader stock detection
    4. Divergence Signal (15%): RSI divergence detection
    
    Note: RSI được tách riêng khỏi MACD sub-factor để tránh double-counting.
    MFI (sub-factor 1) đã capture volume-weighted momentum tương tự RSI,
    nên RSI chỉ nên có 1 kênh ảnh hưởng riêng biệt.
    
    Args:
        indicators: Dict chứa các chỉ báo kỹ thuật
        
    Returns:
        (score, breakdown) - score 0-100 và chi tiết các sub-scores
    """
    mfi = indicators.get('mfi', 50) or 50
    macd_hist = indicators.get('macd_histogram', 0) or 0
    macd_hist_prev = indicators.get('macd_histogram_prev', 0) or 0
    
    # Resolve config: per-trial override or production singleton
    _cfg = score_cfg or _SCORE_CFG
    m_cfg = _cfg['momentum']
    
    # ===== SUB-FACTOR 1: OSCILLATOR via MFI (40%) =====
    # Multi-zone smooth scoring thay vì if-else discrete
    m_osc = m_cfg['oscillator']
    
    # Get volatility for threshold adjustment
    atr_pct = indicators.get('atr_pct', 2) or 2
    
    # Base: sigmoid centered at MFI center
    base_score = sigmoid_scale(mfi, center=m_osc['mfi_center'], steepness=m_osc['mfi_steepness'],
                               out_min=m_osc['mfi_range'][0], out_max=m_osc['mfi_range'][1])
    
    # Neutral zone bonus: bell curve peak at center
    neutral_bonus = bell_curve(mfi, optimal=m_osc['mfi_center'], sigma=m_osc['neutral_sigma'],
                               peak_score=m_osc['neutral_peak'])
    
    # === IMPROVEMENT 1: VOLATILITY-ADJUSTED THRESHOLDS ===
    overbought_threshold = volatility_adjusted_threshold(m_osc['overbought_base'], atr_pct,
                                                         sensitivity=m_osc['volatility_sensitivity'])
    oversold_threshold = volatility_adjusted_threshold(m_osc['oversold_base'], atr_pct,
                                                       sensitivity=-m_osc['volatility_sensitivity'])
    
    # Extreme penalty (overbought/oversold risk) - SLOPE-BASED + VOLATILITY-ADJUSTED
    mfi_slope = indicators.get('mfi_slope', 0) or 0
    mfi_accel = indicators.get('mfi_accel', 0) or 0  # Slope of slope
    extreme_penalty = 0
    early_warning = 0
    
    if mfi > overbought_threshold:
        # Calculate raw penalty
        raw_penalty = capped_linear(mfi, threshold=overbought_threshold, max_change=m_osc['extreme_max_penalty'], 
                                    direction='above', slope=m_osc['extreme_slope'])
        # Adjust by slope: if MFI still rising, reduce penalty
        extreme_penalty = -slope_adjusted_penalty(raw_penalty, mfi_slope)
        
        # === IMPROVEMENT 2: ACCELERATION (Slope of Slope) ===
        # If MFI is high but acceleration is negative = slowing momentum = early warning
        if mfi_accel < -0.5:
            early_warning = min(5, abs(mfi_accel) * 2)
            extreme_penalty -= early_warning
            
    elif mfi < oversold_threshold:
        raw_penalty = capped_linear(mfi, threshold=oversold_threshold, max_change=m_osc['extreme_max_penalty'],
                                    direction='below', slope=m_osc['extreme_slope'])
        extreme_penalty = slope_adjusted_penalty(raw_penalty, mfi_slope)
        
        # Acceleration: if MFI low but acceleration is positive = slowing decline = potential bounce
        if mfi_accel > 0.5:
            early_warning = min(5, mfi_accel * 2)
            extreme_penalty += early_warning  # Reduce penalty (add positive)
    
    oscillator_score = base_score + neutral_bonus + extreme_penalty
    oscillator_score = max(0, min(100, oscillator_score))
    
    # ===== SUB-FACTOR 2: TREND MOMENTUM via MACD (35%) =====
    m_macd = m_cfg['macd']
    macd_score = 50.0
    
    # MACD histogram sign: smooth sigmoid
    macd_normalized = macd_hist * 100  # Scale up for sigmoid
    macd_score += sigmoid_scale(macd_normalized, center=0, steepness=m_macd['histogram_steepness'],
                                out_min=m_macd['histogram_range'][0], out_max=m_macd['histogram_range'][1])
    
    # Acceleration/deceleration
    macd_accel = macd_hist - macd_hist_prev
    accel_bonus = sigmoid_scale(macd_accel * 100, center=0, steepness=m_macd['accel_steepness'],
                                out_min=m_macd['accel_range'][0], out_max=m_macd['accel_range'][1])
    macd_score += accel_bonus
    
    # MACD Cross bonus with time decay
    macd_cross = indicators.get('macd_cross')
    macd_cross_bars = indicators.get('macd_cross_bars_ago', 0) or 0
    if macd_cross == 'BULLISH_CROSS':
        cross_bonus = linear_scale(macd_cross_bars, in_min=0, in_max=m_macd['cross_decay_bars'],
                                   out_min=m_macd['cross_bonus_max'], out_max=0)
        macd_score += cross_bonus
    elif macd_cross == 'BEARISH_CROSS':
        cross_penalty = linear_scale(macd_cross_bars, in_min=0, in_max=m_macd['cross_decay_bars'],
                                     out_min=m_macd['cross_bonus_max'], out_max=0)
        macd_score -= cross_penalty
    
    macd_score = max(0, min(100, macd_score))
    
    # ===== SUB-FACTOR 3: RSI MOMENTUM (15%) =====
    m_rsi = m_cfg['rsi_momentum']
    rsi = indicators.get('rsi', 50) or 50
    rsi_slope = indicators.get('rsi_slope', 0) or 0
    rsi_momentum_score = 50.0
    momentum_preservation = 0.0
    overbought_warning = 0.0
    
    # Base RSI level scoring: sigmoid centered at 50
    rsi_level_contrib = sigmoid_scale(rsi, center=50, steepness=m_rsi['level_steepness'],
                                       out_min=m_rsi['level_range'][0], out_max=m_rsi['level_range'][1])
    rsi_momentum_score += rsi_level_contrib
    
    # Super-momentum detection: RSI high but still accelerating
    if rsi > m_rsi['sprint_threshold'] and rsi_slope > 0:
        momentum_preservation = min(m_rsi['sprint_max_bonus'], rsi_slope * 4)
        rsi_momentum_score += momentum_preservation
    elif rsi > m_rsi['sprint_threshold'] and rsi_slope < m_rsi['overbought_decel_threshold']:
        # RSI high AND decelerating = real overbought warning
        overbought_warning = min(m_rsi['overbought_max_penalty'], abs(rsi_slope) * 3)
        rsi_momentum_score -= overbought_warning
    
    # Oversold recovery bonus: RSI low but slope positive = bouncing
    if rsi < m_rsi['oversold_threshold'] and rsi_slope > 0:
        recovery_bonus = min(m_rsi['oversold_max_bonus'], rsi_slope * 3)
        rsi_momentum_score += recovery_bonus
    
    rsi_momentum_score = max(0, min(100, rsi_momentum_score))
    
    # ===== SUB-FACTOR 4: DIVERGENCE SIGNAL (10%) =====
    m_div = m_cfg['divergence']
    rsi_divergence = indicators.get('rsi_divergence')
    divergence_confidence = indicators.get('divergence_confidence', 0.8) or 0.8
    divergence_score = 50.0
    
    if rsi_divergence == 'BULLISH_DIVERGENCE':
        divergence_score = 50 + m_div['confidence_impact'] * divergence_confidence
    elif rsi_divergence == 'BEARISH_DIVERGENCE':
        divergence_score = 50 - m_div['confidence_impact'] * divergence_confidence
    
    # ===== TỔNG HỢP MOMENTUM FACTOR =====
    mw = m_cfg['weights']
    momentum_score = (
        oscillator_score * mw['oscillator'] +
        macd_score * mw['macd'] +
        rsi_momentum_score * mw['rsi_momentum'] +
        divergence_score * mw['divergence']
    )
    
    breakdown = {
        'oscillator_score': round(oscillator_score, 2),
        'macd_score': round(macd_score, 2),
        'rsi_momentum_score': round(rsi_momentum_score, 2),
        'divergence_score': round(divergence_score, 2),
        'macd_histogram': round(macd_hist, 4),
        'mfi': round(mfi, 2),
        'mfi_slope': round(mfi_slope, 2),
        'rsi': round(rsi, 2),
        'rsi_slope': round(rsi_slope, 2),
        'momentum_preservation': round(momentum_preservation, 2),
        'overbought_warning': round(-overbought_warning, 2) if overbought_warning > 0 else 0,
    }
    
    return round(momentum_score, 2), breakdown


def compute_volume_score(close: float, price_change: float, 
                         indicators: Dict[str, Any], *, score_cfg: Optional[dict] = None) -> Tuple[float, Dict[str, Any]]:
    """
    Tính điểm khối lượng (Volume Factor) với smooth scaling.
    
    Phân tích Volume-Price Relationship theo Wyckoff:
    - Volume confirmation (high vol + price move = good)
    - Churning detection (high vol + no price move = warning)
    - VWAP position
    - CLV breakout detection
    - Market Structure zones (Supply/Demand, VAH/VAL, FVG, Sweeps)
    
    Args:
        close: Giá đóng cửa hiện tại
        price_change: % thay đổi giá so với phiên trước
        indicators: Dict chứa các chỉ báo kỹ thuật
        score_cfg: Optional per-trial config override (for optimizer)
        
    Returns:
        (score, breakdown) - score 0-100 và chi tiết các adjustments
    """
    volume_ratio = indicators.get('volume_ratio', 1) or 1
    rsi = indicators.get('rsi', 50) or 50
    clv = indicators.get('clv', 0) or 0
    
    # Resolve config: per-trial override or production singleton
    _cfg = score_cfg or _SCORE_CFG
    
    # ===== BASE VOLUME SCORE =====
    v_cfg = _cfg['volume']
    
    # Volume strength
    vol_strength = linear_scale(volume_ratio, in_min=0.5, in_max=2.5, 
                                out_min=v_cfg['vol_strength_range'][0], out_max=v_cfg['vol_strength_range'][1])
    
    # Price-volume alignment score
    alignment_factor = price_change * (volume_ratio - 1)
    alignment_score = sigmoid_scale(alignment_factor, center=0, steepness=v_cfg['alignment_steepness'],
                                    out_min=v_cfg['alignment_range'][0], out_max=v_cfg['alignment_range'][1])
    
    # Churning detection: high volume + low price change
    # === CONTEXTUALIZED CHURNING (v2.0) ===
    churning_penalty = 0
    churning_context = 'NONE'
    v_churn = v_cfg['churning']
    if volume_ratio > v_churn['vol_threshold'] and abs(price_change) < v_churn['price_threshold']:
        # Get price position context for more accurate detection
        z_poc = indicators.get('z_score_poc', 0) or 0
        current_zone = indicators.get('current_zone', 'NEUTRAL')
        
        # Distribution warning: churning at extended upside or in supply zone
        if rsi > v_churn['distribution_rsi'] or z_poc > v_churn['distribution_z'] or current_zone == 'SUPPLY':
            severity = 1.0
            if rsi > v_churn['distribution_rsi'] and z_poc > v_churn['distribution_z']:
                severity = 1.5
            if current_zone == 'SUPPLY':
                severity *= 1.2
            churning_penalty = v_churn['distribution_base_penalty'] * severity
            churning_context = 'DISTRIBUTION'
        
        # Accumulation signal: churning at oversold or in demand zone
        elif rsi < v_churn['accumulation_rsi'] or z_poc < v_churn['accumulation_z'] or current_zone == 'DEMAND':
            bonus_mult = 1.0
            if rsi < v_churn['accumulation_rsi'] and z_poc < v_churn['accumulation_z']:
                bonus_mult = 1.3
            if current_zone == 'DEMAND':
                bonus_mult *= 1.2
            churning_penalty = v_churn['accumulation_base_bonus'] * bonus_mult
            churning_context = 'ACCUMULATION'
    
    base_score = 50 + vol_strength + alignment_score + churning_penalty
    base_score = max(0, min(100, base_score))
    
    # ===== VWAP ADJUSTMENT =====
    vwap_adjustment = 0
    vwap = indicators.get('vwap')
    v_vwap = v_cfg['vwap']
    if vwap and close and vwap > 0:
        pct_from_vwap = (close - vwap) / vwap * 100
        vwap_adjustment = sigmoid_scale(pct_from_vwap, center=0, steepness=v_vwap['steepness'],
                                        out_min=v_vwap['range'][0], out_max=v_vwap['range'][1])
    
    # ===== CLV BREAKOUT DETECTION =====
    clv_adjustment = 0
    v_clv = v_cfg['clv']
    if volume_ratio > v_clv['vol_threshold']:
        vol_factor = min(1.5, (volume_ratio - 1) / 1.5)
        clv_adjustment = sigmoid_scale(clv, center=0, steepness=v_clv['steepness'],
                                       out_min=v_clv['range'][0], out_max=v_clv['range'][1]) * vol_factor
    
    volume_score = base_score + vwap_adjustment + clv_adjustment
    volume_score = max(0, min(100, volume_score))
    
    # ===== WYCKOFF EFFORT VS RESULT (from SmartMoneyAnalyzer) =====
    # Consumes pre-computed effort signal: extreme CLV + high volume conviction
    # Complements clv_adjustment (smooth scaling) with Wyckoff breakout/breakdown signal
    effort_vs_result = indicators.get('effort_vs_result', 0)
    effort_adjustment = effort_vs_result * 10  # Scale [-1,+1] → [-10, +10]
    
    # ===== MARKET STRUCTURE ADJUSTMENTS =====
    zone_adjustment = 0
    vah_val_adjustment = 0
    fvg_adjustment = 0
    sweep_adjustment = 0
    
    # Supply/Demand Zone with smooth transition
    current_zone = indicators.get('current_zone', 'NEUTRAL')
    zone_test_score = indicators.get('zone_test_score', 50) or 50
    
    if current_zone == 'DEMAND':
        # Smooth from 50->100 zone_test_score => 0->10 adjustment
        zone_adjustment = smooth_step(zone_test_score, edge0=50, edge1=100, out_min=0, out_max=10)
    elif current_zone == 'SUPPLY':
        # Volume-scaled penalty with sigmoid for smooth transition
        vol_factor = sigmoid_scale(volume_ratio, center=1.3, steepness=2.0, out_min=0, out_max=1)
        zone_adjustment = -10 * vol_factor
    
    # VAH/VAL breakout with smooth volume scaling
    vah = indicators.get('vah', 0) or 0
    val = indicators.get('val', 0) or 0
    
    if vah > 0 and val > 0:
        if close > vah:
            # Smooth vol factor for breakout above VAH
            vol_factor = sigmoid_scale(volume_ratio, center=1.3, steepness=2.0, out_min=0, out_max=1)
            vah_val_adjustment = 10 * vol_factor
        elif close < val:
            # Smooth vol factor for breakdown below VAL
            vol_factor = sigmoid_scale(volume_ratio, center=1.3, steepness=2.0, out_min=0, out_max=1)
            vah_val_adjustment = -10 * vol_factor
        elif val <= close <= vah:
            # Inside value area: smooth penalty based on position
            position_in_va = (close - val) / (vah - val) if vah > val else 0.5
            # Center penalty: max at 0.5, tapering at edges
            vah_val_adjustment = -3 * bell_curve(position_in_va, optimal=0.5, sigma=0.3, peak_score=1)
    
    # FVG overlap bonus
    fvg_bonus = indicators.get('fvg_zone_overlap_bonus', 0) or 0
    if fvg_bonus > 0:
        fvg_adjustment = fvg_bonus * 0.5
    
    # Liquidity sweep with confirmation strength
    sweep_detected = indicators.get('sweep_detected', False)
    sweep_type = indicators.get('sweep_type', 'NONE')
    sweep_confirmed = indicators.get('sweep_confirmed', False)
    sweep_confirmation_strength = indicators.get('sweep_confirmation_strength', 0.7) or 0.7
    
    if sweep_detected and sweep_confirmed:
        if sweep_type == 'STOP_HUNT_LOW':
            sweep_adjustment = v_cfg['sweep_impact'] * sweep_confirmation_strength
        elif sweep_type == 'STOP_HUNT_HIGH':
            sweep_adjustment = -v_cfg['sweep_impact'] * sweep_confirmation_strength
    
    volume_score += effort_adjustment + zone_adjustment + vah_val_adjustment + fvg_adjustment + sweep_adjustment
    
    # === IMPROVEMENT 4: VOLUME EXHAUSTION DETECTION ===
    # Detect volume climax followed by declining volume at extremes
    volume_ratio_prev = indicators.get('volume_ratio_prev', 1) or 1
    exhaustion_adjustment = detect_volume_exhaustion(
        volume_ratio, volume_ratio_prev, rsi, price_change
    )
    volume_score += exhaustion_adjustment
    
    volume_score = max(0, min(100, volume_score))
    
    breakdown = {
        'base_score': round(base_score, 2),
        'vwap_adjustment': round(vwap_adjustment, 2),
        'clv_adjustment': round(clv_adjustment, 2),
        'effort_adjustment': round(effort_adjustment, 2),
        'zone_adjustment': round(zone_adjustment, 2),
        'vah_val_adjustment': round(vah_val_adjustment, 2),
        'fvg_adjustment': round(fvg_adjustment, 2),
        'sweep_adjustment': round(sweep_adjustment, 2),
        'exhaustion_adjustment': round(exhaustion_adjustment, 2),
        'volume_ratio': round(volume_ratio, 2),
        'clv': round(clv, 2),
    }
    
    return round(volume_score, 2), breakdown


def compute_volatility_score(price_change: float, 
                             indicators: Dict[str, Any], *, score_cfg: Optional[dict] = None) -> Tuple[float, Dict[str, Any]]:
    """
    Tính điểm biến động (Volatility Factor) với smooth scaling.
    
    Đánh giá:
    - ATR% trong vùng tối ưu (1.5-4%) = opportunity
    - ATR% quá cao (>6%) = risky
    - ATR% quá thấp (<1%) = no opportunity
    - Spread analysis cho breakout confirmation
    
    Args:
        price_change: % thay đổi giá so với phiên trước
        indicators: Dict chứa các chỉ báo kỹ thuật
        score_cfg: Optional per-trial config override (for optimizer)
        
    Returns:
        (score, breakdown) - score 0-100 và chi tiết các adjustments
    """
    atr_pct = indicators.get('atr_pct', 2) or 2
    spread_ratio = indicators.get('spread_ratio', 1) or 1
    volume_ratio = indicators.get('volume_ratio', 1) or 1
    
    # Resolve config: per-trial override or production singleton
    _cfg = score_cfg or _SCORE_CFG
    
    # ===== ATR% SCORING =====
    # Bell curve centered at optimal zone (2.75% = midpoint of 1.5-4%)
    vcfg = _cfg['volatility']
    atr_optimal = bell_curve(atr_pct, optimal=vcfg['atr_optimal'], sigma=vcfg['atr_sigma'], 
                             peak_score=vcfg['atr_peak'])
    
    # Extreme penalties
    extreme_adjustment = 0
    hv = vcfg['high_vol_range']
    lv = vcfg['low_vol_range']
    if atr_pct > hv[0]:
        extreme_adjustment = -linear_scale(atr_pct, in_min=hv[0], in_max=hv[1], 
                                           out_min=0, out_max=vcfg['high_vol_penalty'])
    elif atr_pct < lv[1]:
        extreme_adjustment = -linear_scale(atr_pct, in_min=lv[0], in_max=lv[1],
                                           out_min=vcfg['low_vol_penalty'], out_max=0)
    
    atr_score = 50 + atr_optimal + extreme_adjustment
    atr_score = max(0, min(100, atr_score))
    
    # ===== SPREAD ANALYSIS with smooth transitions =====
    spread_adjustment = 0
    
    # Absorption warning: high vol + narrow spread (smooth combination)
    vol_factor_abs = sigmoid_scale(volume_ratio, center=1.3, steepness=2.0, out_min=0, out_max=1)
    spread_narrow_factor = sigmoid_scale(-spread_ratio, center=-0.6, steepness=3.0, out_min=0, out_max=1)
    absorption_penalty = -10 * vol_factor_abs * spread_narrow_factor
    
    # Breakout confirmation: wide spread + high vol + price move
    vol_factor_brk = sigmoid_scale(volume_ratio, center=1.3, steepness=1.5, out_min=0, out_max=1)
    spread_wide_factor = sigmoid_scale(spread_ratio, center=1.3, steepness=1.5, out_min=0, out_max=1)
    # Directional factor: smooth from -1 (bearish) to +1 (bullish) based on price_change
    direction_factor = sigmoid_scale(price_change, center=0, steepness=0.5, out_min=-1, out_max=1)
    breakout_adjustment = 10 * vol_factor_brk * spread_wide_factor * direction_factor
    
    spread_adjustment = absorption_penalty + breakout_adjustment
    
    volatility_score = atr_score + spread_adjustment
    volatility_score = max(0, min(100, volatility_score))
    
    breakdown = {
        'atr_score': round(atr_score, 2),
        'atr_optimal_bonus': round(atr_optimal, 2),
        'extreme_adjustment': round(extreme_adjustment, 2),
        'spread_adjustment': round(spread_adjustment, 2),
        'atr_pct': round(atr_pct, 2),
        'spread_ratio': round(spread_ratio, 2),
    }
    
    return round(volatility_score, 2), breakdown


# =============================================================================
# SAFE ENTRY POINT DETECTION
# =============================================================================

def compute_entry_zone_score(
    close: float,
    indicators: Dict[str, Any],
    *,
    score_cfg: Optional[dict] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Tính điểm Entry Zone dựa trên vị trí giá trong price structure.
    
    Mục tiêu: Đánh giá độ an toàn của điểm vào lệnh.
    - Gần support + xa resistance + R/R tốt = entry tốt
    - Gần resistance + extended = entry rủi ro
    
    Args:
        close: Giá đóng cửa hiện tại
        indicators: Dict chứa các chỉ báo kỹ thuật
        
    Returns:
        (score 0-100, breakdown)
    """
    # Extract needed indicators
    distance_to_support = indicators.get('distance_to_support', 5) or 5
    distance_to_resistance = indicators.get('distance_to_resistance', 5) or 5
    risk_reward = indicators.get('risk_reward_ratio', 1) or 1
    z_poc = indicators.get('z_score_poc', 0) or 0
    current_zone = indicators.get('current_zone', 'NEUTRAL')
    
    # ===== CALCULATE ENTRY ZONE SCORE =====
    _cfg = score_cfg or _SCORE_CFG
    ez_cfg = _cfg['entry_zone']
    
    # Factor 1: Distance to Support (25%)
    ez_sup = ez_cfg['support']
    support_component = sigmoid_scale(
        -distance_to_support,
        center=ez_sup['center'],
        steepness=ez_sup['steepness'],
        out_min=0,
        out_max=ez_sup['out_max']
    )
    
    # Factor 2: Distance to Resistance (25%)
    ez_res = ez_cfg['resistance']
    resistance_component = sigmoid_scale(
        distance_to_resistance,
        center=ez_res['center'],
        steepness=ez_res['steepness'],
        out_min=0,
        out_max=ez_res['out_max']
    )
    
    # Factor 3: Risk/Reward Ratio (25%)
    ez_rr = ez_cfg['risk_reward']
    rr_component = sigmoid_scale(
        risk_reward,
        center=ez_rr['center'],
        steepness=ez_rr['steepness'],
        out_min=0,
        out_max=ez_rr['out_max']
    )
    
    # Factor 4: Price Extension (25%)
    ez_ext = ez_cfg['extension']
    extension_component = bell_curve(
        z_poc,
        optimal=0,
        sigma=ez_ext['sigma'],
        peak_score=ez_ext['peak']
    )
    
    entry_score = support_component + resistance_component + rr_component + extension_component
    
    # Zone bonus/penalty (scaled by zone strength)
    # zone_strength: computed from actual zone attributes in market_structure.py
    # Default 0.5 (conservative) when no zone is matched (zone_strength=0.0 means NEUTRAL)
    zone_strength = indicators.get('zone_strength', 0.5) or 0.5
    if current_zone == 'DEMAND':
        entry_score += ez_cfg['demand_bonus'] * zone_strength
    elif current_zone == 'SUPPLY':
        entry_score -= abs(ez_cfg['supply_penalty']) * zone_strength
    
    # Factor 5: Fibonacci Confluence (bonus/penalty based on fib zone)
    fib_zone = indicators.get('fib_zone', 'NEUTRAL')
    fib_confluence = indicators.get('fib_confluence_score', 0) or 0
    fib_distance_pct = abs(indicators.get('fib_distance_to_nearest_pct', 999) or 999)
    
    fib_cfg = _cfg.get('fibonacci', {})
    fib_adjustment = 0.0
    if fib_zone == 'GOLDEN_ZONE' and fib_distance_pct <= fib_cfg.get('golden_zone_max_distance', 2.0):
        # Golden Zone (38.2%-61.8% retracement) near a fib level → ideal buy zone
        fib_adjustment = min(
            fib_cfg.get('golden_zone_max_bonus', 10),
            fib_confluence * fib_cfg.get('confluence_scale', 0.10)
        )
    elif fib_zone == 'DEEP_RETRACE':
        # Deep retracement (61.8%-78.6%) — still valid but riskier
        fib_adjustment = fib_cfg.get('deep_retrace_bonus', 3.0)
    elif fib_zone == 'EXTENSION':
        # Price in extension zone — overextended, FOMO risk
        fib_adjustment = fib_cfg.get('extension_penalty', -5.0)
    elif fib_zone == 'BREAKDOWN':
        # Price beyond swing range AGAINST trend — structural failure
        fib_adjustment = fib_cfg.get('breakdown_penalty', -10.0)
    
    entry_score += fib_adjustment
    
    entry_score = max(0, min(100, entry_score))
    
    breakdown = {
        'distance_to_support': round(distance_to_support, 2),
        'distance_to_resistance': round(distance_to_resistance, 2),
        'risk_reward_ratio': round(risk_reward, 2),
        'z_score_poc': round(z_poc, 3),
        'current_zone': current_zone,
        'support_component': round(support_component, 2),
        'resistance_component': round(resistance_component, 2),
        'rr_component': round(rr_component, 2),
        'extension_component': round(extension_component, 2),
        'fib_zone': fib_zone,
        'fib_adjustment': round(fib_adjustment, 2),
    }
    
    return round(entry_score, 2), breakdown


def compute_pullback_entry(
    close: float,
    indicators: Dict[str, Any],
    trend_score: float,
    *,
    score_cfg: Optional[dict] = None,
) -> Tuple[bool, float, str, Dict[str, Any]]:
    """
    Phát hiện và đánh giá pullback entry trong uptrend.
    
    Pullback có kiểm soát = cơ hội mua trong uptrend:
    - Giá về gần MA20/50
    - Volume co lại (không panic selling)
    - RSI về vùng trung tính
    - Trend vẫn bullish
    - Chưa break market structure
    
    Args:
        close: Giá đóng cửa hiện tại
        indicators: Dict chứa các chỉ báo kỹ thuật
        trend_score: Trend score từ compute_trend_score()
        
    Returns:
        (is_pullback, quality 0-100, pullback_type, breakdown)
        pullback_type: 'MA20_PULLBACK', 'MA50_PULLBACK', or 'NONE'
    """
    # Extract needed indicators
    sma_20 = indicators.get('sma_20')
    sma_50 = indicators.get('sma_50')
    volume_ratio = indicators.get('volume_ratio', 1) or 1
    rsi = indicators.get('rsi', 50) or 50
    structure_bias = indicators.get('structure_bias', 'NEUTRAL')
    msb_type = indicators.get('msb_type', 'NONE')
    
    is_pullback = False
    pullback_quality = 0.0
    pullback_type = 'NONE'
    
    # Validate inputs
    if sma_20 is None or sma_50 is None or sma_20 <= 0 or sma_50 <= 0:
        breakdown = {
            'sma_20': None, 'sma_50': None,
            'volume_ratio': round(volume_ratio, 2),
            'rsi': round(rsi, 2),
            'structure_bias': structure_bias,
            'msb_type': msb_type,
            'trend_score': round(trend_score, 2),
            'dist_to_ma20_pct': 0.0,
            'dist_to_ma50_pct': 0.0,
        }
        return False, 0.0, 'NONE', breakdown
    
    # Calculate distances
    dist_to_ma20_pct = (close - sma_20) / sma_20 * 100
    dist_to_ma50_pct = (close - sma_50) / sma_50 * 100
    
    # Basic trend requirement
    _cfg = score_cfg or _SCORE_CFG
    pb_cfg = _cfg['pullback']
    is_uptrend = trend_score >= pb_cfg['min_trend_score'] or structure_bias == 'BULLISH'
    
    # Must not have bearish structure break
    has_bearish_break = msb_type == 'BEARISH'
    
    if is_uptrend and not has_bearish_break:
        # Detect MA20 Pullback: price near/slightly below MA20, above MA50
        pb20 = pb_cfg['ma20']
        if pb20['dist_min'] <= dist_to_ma20_pct <= pb20['dist_max'] and dist_to_ma50_pct > 0:
            is_pullback = True
            pullback_type = 'MA20_PULLBACK'
            
            quality_score = pb20['base_quality']
            
            # Volume contraction scoring via smooth zone_score (lower is better)
            volume_zones = [0.4, 0.7, 1.0, 1.3, 2.0]
            volume_scores = [25, 18, 8, 0, -18]
            volume_bonus = zone_score(volume_ratio, volume_zones, volume_scores)
            quality_score += volume_bonus
            
            # RSI optimal zone via bell curve
            rsi_bonus = bell_curve(rsi, optimal=pb20['rsi_optimal'], sigma=pb20['rsi_sigma'],
                                   peak_score=pb20['rsi_peak'])
            quality_score += rsi_bonus
            
            # Distance to MA20 - closer is better
            quality_score += bell_curve(dist_to_ma20_pct, optimal=0, sigma=pb20['dist_sigma'],
                                        peak_score=pb20['dist_peak'])
            
            pullback_quality = max(0, min(100, quality_score))
        
        # Detect MA50 Pullback: price near/slightly below MA50 (deeper pullback)
        elif pb_cfg['ma50']['dist_min'] <= dist_to_ma50_pct <= pb_cfg['ma50']['dist_max'] and trend_score >= pb_cfg['ma50']['trend_score_min']:
            is_pullback = True
            pullback_type = 'MA50_PULLBACK'
            pb50 = pb_cfg['ma50']
            
            quality_score = pb50['base_quality']
            
            # Volume contraction scoring via smooth zone_score (lower is better)
            volume_zones_50 = [0.3, 0.6, 0.9, 1.2, 1.8]
            volume_scores_50 = [28, 20, 10, 0, -20]
            volume_bonus = zone_score(volume_ratio, volume_zones_50, volume_scores_50)
            quality_score += volume_bonus
            
            # RSI optimal zone via bell curve
            rsi_bonus = bell_curve(rsi, optimal=pb50['rsi_optimal'], sigma=pb50['rsi_sigma'],
                                   peak_score=pb50['rsi_peak'])
            quality_score += rsi_bonus
            
            # Distance to MA50
            quality_score += bell_curve(dist_to_ma50_pct, optimal=0, sigma=pb50['dist_sigma'],
                                        peak_score=pb50['dist_peak'])
            
            # Bullish structure bonus (scaled by confidence if available)
            structure_confidence = indicators.get('structure_bias_confidence', 0.7) or 0.7
            if structure_bias == 'BULLISH':
                quality_score += pb50['structure_bonus'] * structure_confidence
            
            pullback_quality = max(0, min(100, quality_score))
    
    breakdown = {
        'sma_20': round(sma_20, 2) if sma_20 else None,
        'sma_50': round(sma_50, 2) if sma_50 else None,
        'volume_ratio': round(volume_ratio, 2),
        'rsi': round(rsi, 2),
        'structure_bias': structure_bias,
        'msb_type': msb_type,
        'trend_score': round(trend_score, 2),
        'dist_to_ma20_pct': round(dist_to_ma20_pct, 2),
        'dist_to_ma50_pct': round(dist_to_ma50_pct, 2),
    }
    
    return is_pullback, round(pullback_quality, 2), pullback_type, breakdown


def compute_base_quality(
    close: float,
    indicators: Dict[str, Any],
    base_duration_days: int = 20,
    *,
    score_cfg: Optional[dict] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Tính điểm chất lượng nền consolidation.
    
    Đánh giá nền tích lũy theo tiêu chí VCP:
    - Tight price action (low BB width, low ATR)
    - Proper duration (20-40 days optimal)
    - Price near MAs
    - Volume contraction
    - Higher lows pattern
    
    Args:
        indicators: Dict chứa các chỉ báo kỹ thuật
        base_duration_days: Số ngày trong nền (cần tính từ bên ngoài)
        
    Returns:
        (score 0-100, breakdown)
    """
    # Get tightness score components
    bb_width_pct = indicators.get('bb_width_pct', 8) or 8
    atr_ratio_20 = indicators.get('atr_ratio_20', 1) or 1
    
    # Calculate MA convergence
    sma_20 = indicators.get('sma_20')
    sma_50 = indicators.get('sma_50')
    ma_convergence_pct = 0
    if sma_20 and sma_50 and sma_50 > 0:
        ma_convergence_pct = abs(sma_20 - sma_50) / sma_50 * 100
    
    # Calculate tightness
    tightness_score = calculate_tightness_score(bb_width_pct, atr_ratio_20, ma_convergence_pct)
    
    # Price vs MA distance
    # close is now a function parameter (not from indicators dict)
    price_vs_ma_distance = 0
    if sma_20 and sma_20 > 0 and close:
        price_vs_ma_distance = abs(close - sma_20) / sma_20 * 100
    
    # Volume contraction (use volume_ratio as proxy)
    volume_ratio = indicators.get('volume_ratio', 1) or 1
    
    # Structure bias
    structure_bias = indicators.get('structure_bias', 'NEUTRAL')
    
    # ===== CALCULATE BASE QUALITY SCORE =====
    _cfg = score_cfg or _SCORE_CFG
    bq = _cfg['base_quality']
    bqw = bq['weights']
    # Factor 1: Tightness
    tightness_component = tightness_score * bqw['tightness']
    
    # Factor 2: Base Duration
    dur = bq['duration']
    duration_component = bell_curve(
        base_duration_days,
        optimal=dur['optimal'],
        sigma=dur['sigma'],
        peak_score=bqw['duration_peak']
    )
    
    # Factor 3: Price Position (20%)
    # Close to MA = price consolidated
    position_component = bell_curve(
        price_vs_ma_distance,
        optimal=0,
        sigma=bq['position']['sigma'],
        peak_score=bqw['position_peak']
    )
    
    # Factor 4: Volume Contraction
    bqv = bq['volume']
    volume_component = sigmoid_scale(
        -volume_ratio,
        center=bqv['center'],
        steepness=bqv['steepness'],
        out_min=0,
        out_max=bqw['volume_max']
    )
    
    # Factor 5: Higher Lows Pattern (10%) + Shakeout/Spring Detection
    # Higher lows = key VCP characteristic. Shakeout tolerance prevents
    # false negatives from Wyckoff Springs that briefly violate the pattern.
    swing_lows = indicators.get('swing_lows', []) or []
    higher_lows_count = 0
    shakeout_count = 0
    spring_bonus = 0.0
    
    # Shakeout/Spring detection from market structure
    sweep_detected = indicators.get('sweep_detected', False)
    sweep_type = indicators.get('sweep_type', 'NONE')
    sweep_confirmed = indicators.get('sweep_confirmed', False)
    
    if len(swing_lows) >= 2:
        # Sort by index to ensure chronological order
        sorted_lows = sorted(swing_lows, key=lambda x: x.get('index', 0))
        
        # Only consider recent swing lows (within base_duration_days lookback)
        # Assume the last index is around the current bar position
        if sorted_lows:
            last_idx = sorted_lows[-1].get('index', 0)
            # Filter swing lows within the consolidation period
            recent_lows = [
                sl for sl in sorted_lows 
                if last_idx - sl.get('index', 0) <= base_duration_days
            ]
            
            # Count higher lows with Shakeout tolerance
            if len(recent_lows) >= 2:
                for i in range(1, len(recent_lows)):
                    if recent_lows[i].get('price', 0) > recent_lows[i-1].get('price', 0):
                        higher_lows_count += 1
                    else:
                        # Lower Low detected — check if it's a Shakeout/Spring
                        is_shakeout = (
                            sweep_detected and sweep_confirmed
                            and sweep_type == 'STOP_HUNT_LOW'
                        )
                        if is_shakeout:
                            # Wyckoff Spring: keep chain intact + add bonus
                            # A confirmed shakeout within a VCP base is a
                            # strength signal — institutions swept liquidity
                            shakeout_count += 1
                            spring_bonus += 5.0
                        else:
                            # Genuine Lower Low — soft reset (keep partial chain)
                            # Instead of resetting to 0, only decrement by 1
                            higher_lows_count = max(0, higher_lows_count - 1)
    
    # Score: smooth sigmoid curve for higher_lows_count (0->10 points)
    # Sigmoid gives: 0 HL ≈ 0pts, 1 HL ≈ 3pts, 2 HL ≈ 6pts, 3+ HL → 10pts
    hl = bq['higher_lows']
    higher_lows_component = sigmoid_scale(
        higher_lows_count,
        center=hl['center'],
        steepness=hl['steepness'],
        out_min=0,
        out_max=bqw['higher_lows_max']
    )
    
    spring_bonus = min(bq['spring_bonus_cap'], spring_bonus)
    higher_lows_component += spring_bonus
    
    base_score = (tightness_component + duration_component + position_component + 
                  volume_component + higher_lows_component)
    
    # Structure bias bonus/penalty (scaled by confidence)
    structure_confidence = indicators.get('structure_bias_confidence', 0.7) or 0.7
    if structure_bias == 'BULLISH':
        base_score *= 1.0 + 0.1 * structure_confidence  # 1.0 to 1.1
    elif structure_bias == 'BEARISH':
        base_score *= 1.0 - 0.15 * structure_confidence  # 0.85 to 1.0
    
    base_score = max(0, min(100, base_score))
    
    breakdown = {
        'tightness_score': round(tightness_score, 2),
        'tightness_component': round(tightness_component, 2),
        'duration_component': round(duration_component, 2),
        'position_component': round(position_component, 2),
        'volume_component': round(volume_component, 2),
        'higher_lows_count': higher_lows_count,
        'higher_lows_component': round(higher_lows_component, 2),
        'shakeout_count': shakeout_count,
        'spring_bonus': round(spring_bonus, 2),
        'base_duration_days': base_duration_days,
        'price_vs_ma_distance': round(price_vs_ma_distance, 2),
        'volume_ratio': round(volume_ratio, 2),
        'bb_width_pct': round(bb_width_pct, 2),
        'structure_bias': structure_bias,
    }
    
    return round(base_score, 2), breakdown


def compute_momentum_decay_score(indicators: Dict[str, Any], *, score_cfg: Optional[dict] = None) -> Tuple[float, Dict[str, Any]]:
    """
    Đo mức độ suy yếu/tăng cường momentum (momentum trajectory).
    
    Khác với compute_momentum_score() đo absolute momentum level (MFI=75 → bullish),
    hàm này đo direction of change (MFI giảm từ 80 xuống 75 → weakening).
    
    4 sub-factors (tất cả dùng existing indicators):
    1. RSI Velocity (30%): RSI slope + acceleration trong context RSI level
    2. MFI Velocity (25%): MFI slope + acceleration (volume-weighted momentum)
    3. MACD Acceleration (25%): MACD histogram đang mở rộng hay thu hẹp
    4. Structure Slope (20%): POC slope + EMA20 curvature (structure bending)
    
    Output: score 0-100
      80-100: Momentum đang tăng mạnh (acceleration)
      60-80:  Momentum ổn định/tăng nhẹ
      40-60:  Momentum trung tính
      20-40:  Momentum đang suy yếu (deceleration)
      0-20:   Momentum suy yếu nghiêm trọng (distribution warning)
    
    Args:
        indicators: Dict chứa các chỉ báo kỹ thuật
        
    Returns:
        (score, breakdown) - score 0-100 và chi tiết các sub-scores
    """
    # ===== Extract indicators (all already available) =====
    rsi = indicators.get('rsi', 50) or 50
    rsi_slope = indicators.get('rsi_slope', 0) or 0
    rsi_accel = indicators.get('rsi_accel', 0) or 0
    
    mfi_slope = indicators.get('mfi_slope', 0) or 0
    mfi_accel = indicators.get('mfi_accel', 0) or 0
    
    macd_hist = indicators.get('macd_histogram', 0) or 0
    macd_hist_prev = indicators.get('macd_histogram_prev', 0) or 0
    
    poc_slope = indicators.get('poc_slope', 0) or 0
    ema_20_curvature = indicators.get('ema_20_curvature', 0) or 0
    
    # ===== SUB-FACTOR 1: RSI VELOCITY (30%) =====
    # Resolve config: per-trial override or production singleton
    _cfg = score_cfg or _SCORE_CFG
    md_cfg = _cfg['momentum_decay']
    md_rsi = md_cfg['rsi_velocity']
    rsi_velocity_score = 50.0
    
    # Base: sigmoid on RSI slope
    rsi_slope_contrib = sigmoid_scale(rsi_slope, center=0, steepness=md_rsi['slope_steepness'],
                                       out_min=md_rsi['slope_range'][0], out_max=md_rsi['slope_range'][1])
    rsi_velocity_score += rsi_slope_contrib
    
    # Context multiplier: declining RSI when already overbought is worse
    if rsi > md_rsi['overbought_level'] and rsi_slope < 0:
        context_penalty = min(md_rsi['context_max'], abs(rsi_slope) * (rsi - md_rsi['overbought_level']) / 10)
        rsi_velocity_score -= context_penalty
    elif rsi < md_rsi['oversold_level'] and rsi_slope > 0:
        context_bonus = min(md_rsi['context_max'], rsi_slope * (md_rsi['oversold_level'] - rsi) / 10)
        rsi_velocity_score += context_bonus
    
    # Acceleration bonus
    accel_contrib = sigmoid_scale(rsi_accel, center=0, steepness=md_rsi['accel_steepness'],
                                   out_min=md_rsi['accel_range'][0], out_max=md_rsi['accel_range'][1])
    rsi_velocity_score += accel_contrib
    
    rsi_velocity_score = max(0, min(100, rsi_velocity_score))
    
    # ===== SUB-FACTOR 2: MFI VELOCITY (25%) =====
    md_mfi = md_cfg['mfi_velocity']
    mfi_velocity_score = 50.0
    
    # Base: sigmoid on MFI slope
    mfi_slope_contrib = sigmoid_scale(mfi_slope, center=0, steepness=md_mfi['slope_steepness'],
                                       out_min=md_mfi['slope_range'][0], out_max=md_mfi['slope_range'][1])
    mfi_velocity_score += mfi_slope_contrib
    
    # Acceleration: MFI slope of slope
    mfi_accel_contrib = sigmoid_scale(mfi_accel, center=0, steepness=md_mfi['accel_steepness'],
                                       out_min=md_mfi['accel_range'][0], out_max=md_mfi['accel_range'][1])
    mfi_velocity_score += mfi_accel_contrib
    
    mfi_velocity_score = max(0, min(100, mfi_velocity_score))
    
    # ===== SUB-FACTOR 3: MACD ACCELERATION (25%) =====
    md_macd = md_cfg['macd_accel']
    macd_accel_score = 50.0
    
    macd_change = macd_hist - macd_hist_prev
    
    # Direction of histogram change
    macd_change_contrib = sigmoid_scale(macd_change * 100, center=0, steepness=md_macd['change_steepness'],
                                         out_min=md_macd['change_range'][0], out_max=md_macd['change_range'][1])
    macd_accel_score += macd_change_contrib
    
    # Histogram sign context
    if macd_hist > 0 and macd_change < 0:
        fade_penalty = min(md_macd['fade_max'], abs(macd_change) * 200)
        macd_accel_score -= fade_penalty
    elif macd_hist < 0 and macd_change > 0:
        recovery_bonus = min(md_macd['recovery_max'], macd_change * 200)
        macd_accel_score += recovery_bonus
    
    macd_accel_score = max(0, min(100, macd_accel_score))
    
    # ===== SUB-FACTOR 4: STRUCTURE SLOPE (20%) =====
    md_str = md_cfg['structure_slope']
    structure_slope_score = 50.0
    
    # POC slope: positive = price center of gravity rising
    poc_contrib = sigmoid_scale(poc_slope, center=0, steepness=md_str['poc_steepness'],
                                 out_min=md_str['poc_range'][0], out_max=md_str['poc_range'][1])
    structure_slope_score += poc_contrib
    
    # EMA20 curvature: positive = MA accelerating upward
    curve_contrib = sigmoid_scale(ema_20_curvature, center=0, steepness=md_str['curvature_steepness'],
                                    out_min=md_str['curvature_range'][0], out_max=md_str['curvature_range'][1])
    structure_slope_score += curve_contrib
    
    structure_slope_score = max(0, min(100, structure_slope_score))
    
    # ===== WEIGHTED COMBINATION =====
    dw = md_cfg['weights']
    decay_score = (
        rsi_velocity_score * dw['rsi_velocity'] +
        mfi_velocity_score * dw['mfi_velocity'] +
        macd_accel_score * dw['macd_accel'] +
        structure_slope_score * dw['structure_slope']
    )
    
    decay_score = max(0, min(100, decay_score))
    
    breakdown = {
        'rsi_velocity_score': round(rsi_velocity_score, 2),
        'mfi_velocity_score': round(mfi_velocity_score, 2),
        'macd_accel_score': round(macd_accel_score, 2),
        'structure_slope_score': round(structure_slope_score, 2),
        # Input values for debugging
        'rsi_slope': round(rsi_slope, 4),
        'rsi_accel': round(rsi_accel, 4),
        'mfi_slope': round(mfi_slope, 4),
        'macd_change': round(macd_change, 6),
        'poc_slope': round(poc_slope, 4),
        'ema_20_curvature': round(ema_20_curvature, 6),
    }
    
    return round(decay_score, 2), breakdown
