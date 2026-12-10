#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penalty/Reward Engine Module

Centralized penalty/reward logic for stock screener.
All adjustments are configurable via penalty_reward_config.yaml.
"""

import copy
import os
import yaml
import threading
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path

from core.data.scaling import sigmoid_scale, linear_scale


@dataclass
class PenaltyRewardContext:
    """
    Context containing all data needed for penalty/reward calculations.
    
    This dataclass serves as a clean interface between the screener
    and the penalty/reward engine, avoiding passing around large dicts.
    """
    # Price Extension
    z_poc: float = 0.0
    extension_dir: str = 'NEUTRAL'  # 'UPSIDE', 'DOWNSIDE', 'NEUTRAL'
    current_zone: str = 'NEUTRAL'   # 'DEMAND', 'SUPPLY', 'NEUTRAL'
    zone_test_score: float = 50.0
    in_liquidity_void: bool = False
    
    # Trend Detection
    trend_score: float = 50.0
    msb_type: str = 'NONE'          # 'BULLISH', 'BEARISH', 'NONE'
    structure_bias: str = 'NEUTRAL' # 'BULLISH', 'BEARISH', 'NEUTRAL'
    volume_ratio: float = 1.0
    adx: float = 20.0
    poc_slope: float = 0.0
    
    # Relative Strength
    rs_ibd: int = 50
    mansfield_rs: float = 0.0
    mansfield_slope: float = 0.0
    
    # Industry
    industry_flow: float = 0.0
    industry_trend: float = 0.0
    
    # Leadership (from score_functions)
    leadership_score: float = 50.0
    leader_status: str = 'NEUTRAL'  # 'SUPER_LEADER', 'LEADER', 'EMERGING_LEADER', etc.
    is_early_breakout: bool = False
    breakout_confidence: float = 0.0
    
    # Entry Quality (from score_functions)
    entry_zone_score: float = 50.0
    is_pullback_entry: bool = False
    pullback_quality: float = 0.0
    volume_ratio_3d_avg: float = 1.0  # 3-day avg volume ratio (for dry-up detection)
    
    # === Smart Logic v2.0 Fields ===
    # Volatility context
    atr_pct: float = 2.0  # For volatility-adjusted thresholds
    
    # Momentum context  
    momentum_score: float = 50.0  # Pre-computed momentum score
    rsi: float = 50.0  # RSI value for overbought/oversold context
    rsi_divergence: str = 'NONE'  # 'BULLISH_DIVERGENCE', 'BEARISH_DIVERGENCE', 'NONE'
    
    # Base pattern context
    tightness_score: float = 50.0  # For breakout potential
    base_quality_score: float = 50.0  # VCP-style base quality
    
    # Stage context (Stan Weinstein)
    stage: int = 0  # Current stage (1-4, 0=unknown)
    stage_confirmed: bool = False  # Whether stage is confirmed via hysteresis
    stage_name: str = 'UNKNOWN'  # Stage display name


class PenaltyRewardEngine:
    """
    Engine for computing all penalty/reward adjustments.
    
    Replaces ~300 lines of inline logic in screener._compute_score()
    with a clean, testable, configurable engine.
    
    Usage:
        engine = PenaltyRewardEngine()
        ctx = PenaltyRewardContext(z_poc=2.0, ...)
        final_score, breakdown = engine.compute_all_adjustments(ctx, base_score=65.0)
    """
    
    _DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / 'config' / 'penalty_reward_config.yaml'
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the engine with configuration.
        
        Args:
            config_path: Path to YAML config file. If None, uses default.
        """
        self.config = self._load_config(config_path)
    
    def _load_config(self, config_path: Optional[str] = None) -> Dict:
        """Load configuration from YAML file with deep-merge over defaults.
        
        YAML values override defaults; any key missing from YAML
        automatically falls back to the default value. This prevents
        KeyError when the YAML is incomplete or when new defaults are
        added without updating the YAML.
        """
        defaults = self._get_default_config()
        path = Path(config_path) if config_path else self._DEFAULT_CONFIG_PATH
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                yaml_config = yaml.safe_load(f) or {}
                import logging
                logging.getLogger(__name__).info(f"Loaded YAML config from: {path}")
                return self._deep_merge(defaults, yaml_config)
        except FileNotFoundError:
            # Return sensible defaults if config not found
            return defaults
        except Exception as e:
            # Log warning and use defaults
            print(f"Warning: Could not load penalty_reward_config.yaml: {e}")
            return defaults
    
    @staticmethod
    def _deep_merge(base: Dict, override: Dict) -> Dict:
        """Recursively merge override into base. Override wins on conflicts.
        
        - Dict + Dict: recursive merge
        - Any other type conflict: override wins
        - Keys only in base: preserved (fallback defaults)
        - Keys only in override: added (new YAML-only settings)
        """
        result = copy.deepcopy(base)
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = PenaltyRewardEngine._deep_merge(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
        return result
    
    def _get_default_config(self) -> Dict:
        """Return default configuration if YAML not available."""
        return {
            'extension': {
                'upside': {
                    'z_threshold': 1.5,
                    'z_center': 2.5,
                    'steepness': 1.0,
                    'max_penalty': 25,
                    'lvn_max_penalty': 12,
                    'lvn_steepness': 0.6,
                    'poc_slope_multiplier': 1.2,
                    'structure_bearish_multiplier': 1.2,
                    'poc_slope_threshold': -0.5,
                },
                'downside': {
                    'z_threshold': -1.5,
                    'z_center': 2.5,
                    'steepness': 0.8,
                    'max_bonus': 12,
                    'bullish_multiplier': 1.5,
                },
                'full_penalty_z_threshold': 2.5,
            },
            'rs_penalty_reduction': {
                'super_leader': {'penalty_factor': 0.2},
                'leader': {'penalty_factor': 0.5},
                'outperformer': {'penalty_factor': 0.75},
                'default_factor': 1.0,
                'laggard_factor': 1.2,
            },
            'strong_trend': {
                'uptrend': {'trend_score_min': 70, 'msb_type': 'BULLISH', 'volume_ratio_min': 1.5, 'adx_min': 25},
                'downtrend': {'trend_score_max': 35, 'msb_type': 'BEARISH', 'volume_ratio_min': 1.3, 'adx_min': 25},
            },
            'confluence_veto': {
                'z_poc_min': 2.0,
                'poc_slope_max': -0.5,
                'msb_type_required': 'BULLISH',
                'base_penalty': 8,
            },
            'industry': {
                'flow_threshold': 5,
                'aligned': {'steepness': 0.05, 'multiplier_min': 0.85, 'multiplier_max': 1.15},
                'diverged': {'steepness': 0.03, 'multiplier_min': 0.92, 'multiplier_max': 1.08},
                'veto': {'flow_max': -20, 'poc_slope_max': -0.5, 'penalty': 10, 'severity_base': 0.5, 'severity_range': 40},
            },
            'leadership': {
                'eligible_statuses': ['SUPER_LEADER', 'LEADER', 'EMERGING_LEADER'],
                'leadership_bonus': {'score_threshold': 50, 'max_multiplier': 0.20},
                'breakout_bonus': {'laggard_excluded': True, 'confidence_threshold': 50, 'max_multiplier': 0.10},
            },
            'entry': {
                'good_zone': {'threshold': 70, 'max_bonus': 8},
                'poor_zone': {'threshold': 35, 'max_penalty': 10},
                'combined_cap': 12,
                'pullback': {
                    'enabled': True, 
                    'quality_threshold': 60, 
                    'min_bonus': 3, 
                    'max_bonus': 10,
                    'dry_up_threshold': 0.75,
                    'dry_up_multiplier': 1.25,
                    'dry_up_volume_floor': 0.4,
                    'pullback_momentum': {
                        'score_min': 50,
                        'score_max': 70,
                        'max_multiplier': 1.12,
                    },
                },
            },
            'demand_zone_skip': {
                'enabled': True,
                'zone_type': 'DEMAND',
                'zone_test_score_min': 70,
            },
            'smart_logic': {
                'volatility_extension': {
                    'enabled': True,
                    'atr_baseline': 2.0,
                    'sensitivity': 0.15,
                    'max_adjustment': 0.5,
                    'min_adjustment': -0.3,
                },
                'momentum_preservation': {
                    'enabled': True,
                    'threshold': 65,
                    'factor': 0.7,
                },
                'tightness_breakout': {
                    'center': 70,
                    'steepness': 0.15,
                    'max_reduction': 0.5,
                },
                'downside_divergence': {
                    'bullish_multiplier': 1.3,
                },
                'leader_industry_protection': {
                    'enabled': True,
                    'super_leader_factor': 0.3,
                    'leader_factor': 0.5,
                    'emerging_factor': 0.7,
                },
                'momentum_entry_confirmation': {
                    'enabled': True,
                    'strong_momentum_threshold': 70,
                    'momentum_multiplier': 1.15,
                    'divergence_bonus_multiplier': 1.3,
                    'divergence_rescue_factor': 0.5,
                },
            },
        }
    
    def compute_all_adjustments(
        self, 
        ctx: PenaltyRewardContext, 
        base_score: float
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute all penalty/reward adjustments.
        
        Args:
            ctx: PenaltyRewardContext with all needed data
            base_score: The base score from weighted factor scores
            
        Returns:
            (final_score, breakdown) where breakdown contains all adjustment details
        """
        breakdown = {}
        score = base_score
        
        # Detect strong trends (used to skip penalties)
        is_strong_uptrend = self._is_strong_uptrend(ctx)
        is_strong_downtrend = self._is_strong_downtrend(ctx)
        breakdown['is_strong_uptrend'] = is_strong_uptrend
        breakdown['is_strong_downtrend'] = is_strong_downtrend
        
        # 1. RS-based penalty factor (computed first, applied to penalties)
        rs_factor, rs_status = self._compute_rs_penalty_factor(ctx)
        breakdown['rs_penalty_factor'] = rs_factor
        breakdown['rs_status'] = rs_status
        
        # 2. Extension Adjustment (Anti-FOMO / Oversold)
        ext_adj, ext_detail = self._compute_extension_adjustment(
            ctx, is_strong_uptrend, is_strong_downtrend, rs_factor
        )
        breakdown['extension'] = ext_detail
        score += ext_adj
        score = max(0, min(100, score))
        
        # 3. Confluence Veto
        veto_adj = self._compute_confluence_veto(ctx, is_strong_uptrend, rs_factor)
        breakdown['confluence_veto'] = veto_adj
        score = max(0, score + veto_adj)
        
        # 4. Industry Multiplier
        ind_mult, ind_detail = self._compute_industry_multiplier(ctx)
        breakdown['industry_multiplier'] = ind_detail
        if ind_mult != 1.0:
            score *= ind_mult
        
        # 5. Industry Veto
        ind_veto, ind_veto_detail = self._compute_industry_veto(ctx)
        breakdown['industry_veto'] = ind_veto_detail
        score = max(0, score + ind_veto)
        score = max(0, min(100, score))
        
        # 6. Leadership Multiplier (applied to base_score to avoid order dependency)
        lead_mult, lead_detail = self._compute_leadership_multiplier(ctx)
        breakdown['leadership_multiplier'] = lead_detail
        if lead_mult != 1.0:
            # Additive bonus = base_score * (mult - 1.0), independent of current penalties
            leadership_bonus_pts = base_score * (lead_mult - 1.0)
            score += leadership_bonus_pts
            lead_detail['bonus_points'] = round(leadership_bonus_pts, 4)
        score = max(0, min(100, score))
        
        # 7. Entry Quality Adjustment
        entry_adj, entry_detail = self._compute_entry_adjustment(ctx)
        breakdown['entry_adjustment'] = entry_detail
        score += entry_adj
        score = max(0, min(100, score))
        
        # Summary
        breakdown['total_adjustment'] = round(score - base_score, 4)
        
        return round(score, 2), breakdown
    
    def _is_strong_uptrend(self, ctx: PenaltyRewardContext) -> bool:
        """Check if stock is in strong uptrend (skip extension penalty)."""
        cfg = self.config['strong_trend']['uptrend']
        return (
            ctx.trend_score >= cfg['trend_score_min'] and
            ctx.msb_type == cfg['msb_type'] and
            ctx.volume_ratio > cfg['volume_ratio_min'] and
            ctx.adx >= cfg['adx_min']
        )
    
    def _is_strong_downtrend(self, ctx: PenaltyRewardContext) -> bool:
        """Check if stock is in strong downtrend (skip oversold bonus)."""
        cfg = self.config['strong_trend']['downtrend']
        return (
            ctx.trend_score <= cfg['trend_score_max'] and
            ctx.msb_type == cfg['msb_type'] and
            ctx.volume_ratio > cfg['volume_ratio_min'] and
            ctx.adx >= cfg['adx_min']
        )
    
    def _compute_rs_penalty_factor(
        self, ctx: PenaltyRewardContext
    ) -> Tuple[float, str]:
        """
        Compute RS-based penalty reduction factor.
        
        REFACTORED v2.0: Uses pre-computed leader_status from compute_leadership_score()
        instead of recalculating. This eliminates duplicate logic and ensures consistency.
        
        Returns:
            (factor, status) where factor is 0.2-1.0 and status is leader type
        """
        cfg = self.config['rs_penalty_reduction']
        
        # Use pre-computed leader_status from context
        status = ctx.leader_status
        
        if status == 'SUPER_LEADER':
            return cfg['super_leader']['penalty_factor'], status
        elif status == 'LEADER':
            return cfg['leader']['penalty_factor'], status
        elif status in ('EMERGING_LEADER', 'OUTPERFORMER'):
            return cfg['outperformer']['penalty_factor'], status
        elif status == 'LAGGARD':
            # Laggards get extra penalty (1.2x)
            return cfg.get('laggard_factor', 1.2), status
        
        # Default: full penalty for NEUTRAL
        return cfg['default_factor'], 'NEUTRAL'
    
    def _compute_extension_adjustment(
        self,
        ctx: PenaltyRewardContext,
        is_strong_uptrend: bool,
        is_strong_downtrend: bool,
        rs_factor: float
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute extension adjustment (Anti-FOMO penalty or Oversold bonus).
        
        SMART LOGIC v2.0 ENHANCEMENTS:
        - Volatility-adjusted Z threshold: High volatility stocks can extend more
        - Momentum preservation: Strong momentum reduces penalty
        - Tightness bonus: Tight patterns near breakout get reduced penalty
        
        Returns:
            (adjustment, detail_dict)
        """
        cfg_ext = self.config['extension']
        cfg_skip = self.config.get('demand_zone_skip', {})
        cfg_smart = self.config.get('smart_logic', {})
        
        detail = {
            'z_poc': ctx.z_poc,
            'extension_dir': ctx.extension_dir,
            'raw_adjustment': 0.0,
            'final_adjustment': 0.0,
            'skip_reason': None,
            'volatility_adjustment': 0.0,
            'momentum_factor': 1.0,
            'tightness_factor': 1.0,
        }
        
        # Check skip conditions
        skip_penalty = False
        if cfg_skip.get('enabled', True):
            if (ctx.current_zone == cfg_skip.get('zone_type', 'DEMAND') and
                ctx.zone_test_score >= cfg_skip.get('zone_test_score_min', 70)):
                skip_penalty = True
                detail['skip_reason'] = 'demand_zone_high_test'
        
        adjustment = 0.0
        
        # UPSIDE EXTENSION (Z > 0) - Penalty
        if (ctx.z_poc > 0 and 
            ctx.extension_dir == 'UPSIDE' and 
            not skip_penalty):
            
            if not is_strong_uptrend:
                cfg_up = cfg_ext['upside']
                
                # === SMART LOGIC v2.0: Volatility-adjusted threshold ===
                cfg_vol = cfg_smart.get('volatility_extension', {})
                if cfg_vol.get('enabled', True):
                    atr_baseline = cfg_vol.get('atr_baseline', 2.0)
                    sensitivity = cfg_vol.get('sensitivity', 0.15)
                    # High volatility stocks can extend more without penalty
                    vol_max = cfg_vol.get('max_adjustment', 0.5)
                    vol_min = cfg_vol.get('min_adjustment', -0.3)
                    volatility_adjustment = min(vol_max, max(vol_min, (ctx.atr_pct - atr_baseline) * sensitivity))
                    effective_z_threshold = cfg_up['z_threshold'] + volatility_adjustment
                    detail['volatility_adjustment'] = round(volatility_adjustment, 4)
                else:
                    effective_z_threshold = cfg_up['z_threshold']
                
                if ctx.z_poc >= effective_z_threshold:
                    # === SMART LOGIC v2.0: Momentum preservation ===
                    cfg_mom = cfg_smart.get('momentum_preservation', {})
                    momentum_factor = 1.0
                    if cfg_mom.get('enabled', True):
                        mom_threshold = cfg_mom.get('threshold', 65)
                        if ctx.momentum_score >= mom_threshold - 10 and ctx.rsi_divergence != 'BEARISH_DIVERGENCE':
                            # Smooth: momentum 55-75 => factor 1.0-0.7
                            mom_factor_base = cfg_mom.get('factor', 0.7)
                            momentum_factor = linear_scale(
                                ctx.momentum_score,
                                in_min=mom_threshold - 10,
                                in_max=mom_threshold + 10,
                                out_min=1.0,
                                out_max=mom_factor_base
                            )
                            detail['momentum_factor'] = round(momentum_factor, 4)
                    
                    # === SMART LOGIC v2.0: Tightness bonus (breakout patterns) ===
                    # Smooth sigmoid: tightness 60-80 => factor 1.0-0.5
                    cfg_tight = cfg_smart.get('tightness_breakout', {})
                    tightness_factor = sigmoid_scale(
                        ctx.tightness_score,
                        center=cfg_tight.get('center', 70),
                        steepness=cfg_tight.get('steepness', 0.15),
                        out_min=1.0,
                        out_max=cfg_tight.get('max_reduction', 0.5)
                    )
                    detail['tightness_factor'] = round(tightness_factor, 4)
                    
                    # Choose parameters based on LVN
                    if ctx.in_liquidity_void:
                        adjustment = -sigmoid_scale(
                            ctx.z_poc,
                            center=cfg_up['z_center'],
                            steepness=cfg_up['lvn_steepness'],
                            out_min=0,
                            out_max=cfg_up['lvn_max_penalty']
                        )
                        detail['lvn_applied'] = True
                    else:
                        adjustment = -sigmoid_scale(
                            ctx.z_poc,
                            center=cfg_up['z_center'],
                            steepness=cfg_up['steepness'],
                            out_min=0,
                            out_max=cfg_up['max_penalty']
                        )
                    
                    # Apply smart logic factors
                    adjustment *= momentum_factor * tightness_factor
                    
                    # Extra penalty for falling POC or bearish structure
                    poc_slope_thresh = cfg_up.get('poc_slope_threshold', -0.5)
                    if ctx.poc_slope < poc_slope_thresh:
                        adjustment *= cfg_up['poc_slope_multiplier']
                    if ctx.structure_bias == 'BEARISH':
                        adjustment *= cfg_up['structure_bearish_multiplier']
            else:
                detail['skip_reason'] = 'strong_uptrend'
        
        # DOWNSIDE EXTENSION (Z < 0) - Bonus
        elif ctx.z_poc < 0 and ctx.extension_dir == 'DOWNSIDE':
            if not is_strong_downtrend:
                cfg_down = cfg_ext['downside']
                
                if ctx.z_poc <= cfg_down['z_threshold']:
                    adjustment = sigmoid_scale(
                        -ctx.z_poc,  # Note: negate for positive input
                        center=cfg_down['z_center'],
                        steepness=cfg_down['steepness'],
                        out_min=0,
                        out_max=cfg_down['max_bonus']
                    )
                    
                    # Extra bonus for bullish signals
                    if ctx.structure_bias == 'BULLISH' or ctx.msb_type == 'BULLISH':
                        adjustment *= cfg_down['bullish_multiplier']
                    
                    # === SMART LOGIC v2.0: Bullish divergence extra bonus ===
                    if ctx.rsi_divergence == 'BULLISH_DIVERGENCE':
                        cfg_div = cfg_smart.get('downside_divergence', {})
                        adjustment *= cfg_div.get('bullish_multiplier', 1.3)
                        detail['divergence_bonus'] = True
            else:
                detail['skip_reason'] = 'strong_downtrend'
        
        detail['raw_adjustment'] = round(adjustment, 4)
        
        # Apply RS-based reduction to penalties only
        full_penalty_threshold = cfg_ext.get('full_penalty_z_threshold', 2.5)
        if adjustment < 0:
            if ctx.z_poc > full_penalty_threshold:
                # Very extended: full penalty regardless of RS
                detail['rs_reduction_applied'] = False
            else:
                # Apply RS reduction
                adjustment *= rs_factor
                detail['rs_reduction_applied'] = True
        
        detail['final_adjustment'] = round(adjustment, 4)
        
        return adjustment, detail

    
    def _compute_confluence_veto(
        self,
        ctx: PenaltyRewardContext,
        is_strong_uptrend: bool,
        rs_factor: float
    ) -> float:
        """
        Compute confluence veto penalty.
        
        Triggers when: High Z + falling POC + no bullish MSB
        """
        cfg = self.config['confluence_veto']
        
        if is_strong_uptrend:
            return 0.0
        
        msb_required = cfg.get('msb_type_required', 'BULLISH')
        if (ctx.z_poc > cfg['z_poc_min'] and
            ctx.poc_slope < cfg['poc_slope_max'] and
            ctx.msb_type != msb_required):
            return -cfg['base_penalty'] * rs_factor
        
        return 0.0
    
    def _compute_industry_multiplier(
        self, ctx: PenaltyRewardContext
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute industry flow multiplier.
        
        Returns:
            (multiplier, detail_dict)
        """
        cfg = self.config['industry']
        
        detail = {
            'industry_flow': ctx.industry_flow,
            'industry_trend': ctx.industry_trend,
            'multiplier': 1.0,
            'type': 'none',
        }
        
        if abs(ctx.industry_flow) <= cfg['flow_threshold']:
            return 1.0, detail
        
        # Three-way branch: aligned / diverged / no_trend
        if ctx.industry_trend != 0 and (ctx.industry_flow * ctx.industry_trend > 0):
            # Aligned: flow and trend same direction → stronger effect
            cfg_align = cfg['aligned']
            multiplier = sigmoid_scale(
                ctx.industry_flow,
                center=0,
                steepness=cfg_align['steepness'],
                out_min=cfg_align['multiplier_min'],
                out_max=cfg_align['multiplier_max']
            )
            detail['type'] = 'aligned'
        elif ctx.industry_trend != 0 and (ctx.industry_flow * ctx.industry_trend < 0):
            # Diverged: flow opposes trend → dampen toward neutral
            # Negate flow so positive flow gets dampened (not boosted)
            cfg_div = cfg['diverged']
            multiplier = sigmoid_scale(
                -ctx.industry_flow,
                center=0,
                steepness=cfg_div['steepness'],
                out_min=cfg_div['multiplier_min'],
                out_max=cfg_div['multiplier_max']
            )
            detail['type'] = 'diverged'
        else:
            # No trend data (industry_trend == 0): muted effect
            cfg_div = cfg['diverged']
            multiplier = sigmoid_scale(
                ctx.industry_flow,
                center=0,
                steepness=cfg_div['steepness'],
                out_min=cfg_div['multiplier_min'],
                out_max=cfg_div['multiplier_max']
            )
            detail['type'] = 'no_trend'
        
        detail['multiplier'] = round(multiplier, 4)
        return multiplier, detail
    
    def _compute_industry_veto(self, ctx: PenaltyRewardContext) -> Tuple[float, Dict[str, Any]]:
        """
        Compute extra industry veto penalty.
        
        SMART LOGIC v2.0 ENHANCEMENTS:
        - Leader protection: Leaders resist industry weakness
        - Smooth scaling based on flow severity
        
        Triggers when: Strong negative industry flow + falling POC
        
        Returns:
            (adjustment, detail_dict)
        """
        cfg = self.config['industry']['veto']
        cfg_smart = self.config.get('smart_logic', {}).get('leader_industry_protection', {})
        
        detail = {
            'industry_flow': ctx.industry_flow,
            'poc_slope': ctx.poc_slope,
            'leader_status': ctx.leader_status,
            'triggered': False,
            'raw_penalty': 0.0,
            'protection_factor': 1.0,
            'severity_factor': 1.0,
            'final_penalty': 0.0,
        }
        
        if not (ctx.industry_flow < cfg['flow_max'] and ctx.poc_slope < cfg['poc_slope_max']):
            return 0.0, detail
        
        detail['triggered'] = True
        base_penalty = cfg['penalty']
        detail['raw_penalty'] = base_penalty
        
        # === SMART LOGIC v2.0: Leader protection ===
        protection_factor = 1.0
        if cfg_smart.get('enabled', True):
            if ctx.leader_status == 'SUPER_LEADER':
                protection_factor = cfg_smart.get('super_leader_factor', 0.3)
            elif ctx.leader_status == 'LEADER':
                protection_factor = cfg_smart.get('leader_factor', 0.5)
            elif ctx.leader_status == 'EMERGING_LEADER':
                protection_factor = cfg_smart.get('emerging_factor', 0.7)
        detail['protection_factor'] = protection_factor
        
        # === SMART LOGIC v2.0: Smooth scaling based on severity ===
        # More negative flow = higher severity (scale 0-1)
        flow_deviation = abs(ctx.industry_flow - cfg['flow_max'])
        severity_base = cfg.get('severity_base', 0.5)
        severity_range = cfg.get('severity_range', 40)
        severity_factor = min(1.0, severity_base + flow_deviation / severity_range)
        detail['severity_factor'] = round(severity_factor, 4)
        
        final_penalty = -base_penalty * protection_factor * severity_factor
        detail['final_penalty'] = round(final_penalty, 4)
        
        return final_penalty, detail

    
    def _compute_leadership_multiplier(
        self, ctx: PenaltyRewardContext
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute leadership bonus multiplier.
        
        Returns:
            (multiplier, detail_dict) where multiplier is 1.0 to 1.3
        """
        cfg = self.config['leadership']
        
        detail = {
            'leader_status': ctx.leader_status,
            'leadership_score': ctx.leadership_score,
            'is_early_breakout': ctx.is_early_breakout,
            'breakout_confidence': ctx.breakout_confidence,
            'leadership_bonus': 0.0,
            'breakout_bonus': 0.0,
            'total_multiplier': 1.0,
        }
        
        multiplier = 1.0
        
        # Leadership bonus
        eligible = cfg['eligible_statuses']
        if ctx.leader_status in eligible:
            cfg_lead = cfg['leadership_bonus']
            if ctx.leadership_score > cfg_lead['score_threshold']:
                # Scale: threshold to 100 -> 0 to max_multiplier
                bonus = (
                    (ctx.leadership_score - cfg_lead['score_threshold']) / 
                    (100 - cfg_lead['score_threshold'])
                ) * cfg_lead['max_multiplier']
                bonus = max(0, bonus)
                detail['leadership_bonus'] = round(bonus, 4)
                multiplier += bonus
        
        # Breakout bonus
        cfg_brk = cfg['breakout_bonus']
        if ctx.is_early_breakout:
            if not (cfg_brk['laggard_excluded'] and ctx.leader_status == 'LAGGARD'):
                if ctx.breakout_confidence > cfg_brk['confidence_threshold']:
                    # Scale: threshold to 100 -> 0 to max_multiplier
                    bonus = (
                        (ctx.breakout_confidence - cfg_brk['confidence_threshold']) /
                        (100 - cfg_brk['confidence_threshold'])
                    ) * cfg_brk['max_multiplier']
                    bonus = max(0, bonus)
                    detail['breakout_bonus'] = round(bonus, 4)
                    multiplier += bonus
        
        detail['total_multiplier'] = round(multiplier, 4)
        return multiplier, detail
    
    def _compute_entry_adjustment(
        self, ctx: PenaltyRewardContext
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute entry quality adjustment.
        
        SMART LOGIC v2.0 ENHANCEMENTS:
        - Momentum confirmation: Strong momentum increases entry bonus
        - RSI divergence bonus: Bullish divergence at good entry = extra bonus
        - Divergence rescue: Bullish divergence can save poor entry zones
        
        Returns:
            (adjustment, detail_dict)
        """
        cfg = self.config['entry']
        cfg_smart = self.config.get('smart_logic', {}).get('momentum_entry_confirmation', {})
        
        detail = {
            'entry_zone_score': ctx.entry_zone_score,
            'is_pullback_entry': ctx.is_pullback_entry,
            'pullback_quality': ctx.pullback_quality,
            'zone_adjustment': 0.0,
            'pullback_adjustment': 0.0,
            'momentum_multiplier': 1.0,
            'divergence_effect': 'none',
            'total_adjustment': 0.0,
        }
        
        adjustment = 0.0
        
        # Good entry zone bonus
        cfg_good = cfg['good_zone']
        if ctx.entry_zone_score >= cfg_good['threshold']:
            bonus = linear_scale(
                ctx.entry_zone_score,
                in_min=cfg_good['threshold'],
                in_max=100,
                out_min=0,
                out_max=cfg_good['max_bonus']
            )
            
            # === SMART LOGIC v2.0: Momentum confirmation ===
            if cfg_smart.get('enabled', True):
                strong_mom_threshold = cfg_smart.get('strong_momentum_threshold', 70)
                
                if ctx.momentum_score >= strong_mom_threshold:
                    # Strong momentum = bigger bonus
                    mom_multiplier = cfg_smart.get('momentum_multiplier', 1.15)
                    bonus *= mom_multiplier
                    detail['momentum_multiplier'] = mom_multiplier
                
                # RSI divergence extra bonus
                if ctx.rsi_divergence == 'BULLISH_DIVERGENCE':
                    div_multiplier = cfg_smart.get('divergence_bonus_multiplier', 1.3)
                    bonus *= div_multiplier
                    detail['divergence_effect'] = 'bullish_bonus'
            
            detail['zone_adjustment'] = round(bonus, 4)
            adjustment += bonus
        
        # Poor entry zone penalty
        elif ctx.entry_zone_score <= cfg['poor_zone']['threshold']:
            cfg_poor = cfg['poor_zone']
            penalty = linear_scale(
                cfg_poor['threshold'] - ctx.entry_zone_score,
                in_min=0,
                in_max=cfg_poor['threshold'],
                out_min=0,
                out_max=cfg_poor['max_penalty']
            )
            
            # === SMART LOGIC v2.0: Divergence rescue ===
            # Bullish divergence can reduce penalty for poor entry zones
            if cfg_smart.get('enabled', True):
                if ctx.rsi_divergence == 'BULLISH_DIVERGENCE':
                    penalty *= cfg_smart.get('divergence_rescue_factor', 0.5)
                    detail['divergence_effect'] = 'divergence_rescue'
            
            detail['zone_adjustment'] = round(-penalty, 4)
            adjustment -= penalty
        
        # Pullback entry bonus
        cfg_pb = cfg['pullback']
        if cfg_pb.get('enabled', True):
            if ctx.is_pullback_entry and ctx.pullback_quality >= cfg_pb['quality_threshold']:
                bonus = linear_scale(
                    ctx.pullback_quality,
                    in_min=cfg_pb['quality_threshold'],
                    in_max=100,
                    out_min=cfg_pb['min_bonus'],
                    out_max=cfg_pb['max_bonus']
                )
                
                # Pullback + momentum confirmation: smooth bonus scaling
                # momentum 50-70 => multiplier 1.0-1.12
                cfg_pb_mom = cfg_pb.get('pullback_momentum', {})
                mom_multiplier = linear_scale(
                    ctx.momentum_score,
                    in_min=cfg_pb_mom.get('score_min', 50),
                    in_max=cfg_pb_mom.get('score_max', 70),
                    out_min=1.0,
                    out_max=cfg_pb_mom.get('max_multiplier', 1.12)
                )
                bonus *= mom_multiplier
                detail['momentum_multiplier'] = round(mom_multiplier, 4)
                
                # === DRY-UP BONUS (v2.0) - Smooth scaling ===
                # Volume contraction = healthy pullback, no panic selling
                dry_up_threshold = cfg_pb.get('dry_up_threshold', 0.75)
                # Smooth: vol_ratio 0.4-0.75 => multiplier 1.35-1.0
                if ctx.volume_ratio_3d_avg < dry_up_threshold:
                    dry_up_mult_max = cfg_pb.get('dry_up_multiplier', 1.25)
                    dry_up_mult = linear_scale(
                        ctx.volume_ratio_3d_avg,
                        in_min=cfg_pb.get('dry_up_volume_floor', 0.4),
                        in_max=dry_up_threshold,
                        out_min=dry_up_mult_max + 0.1,  # Extra bonus for very low volume
                        out_max=1.0
                    )
                    bonus *= dry_up_mult
                    detail['dry_up_applied'] = True
                    detail['dry_up_multiplier'] = round(dry_up_mult, 4)
                    detail['volume_ratio_3d_avg'] = round(ctx.volume_ratio_3d_avg, 2)
                
                detail['pullback_adjustment'] = round(bonus, 4)
                adjustment += bonus
        
        # Guard: cap combined entry adjustment to prevent stacking overflow
        cfg_cap = cfg.get('combined_cap', None)
        if cfg_cap is not None:
            if adjustment > cfg_cap:
                detail['capped'] = True
                detail['uncapped_total'] = round(adjustment, 4)
                adjustment = cfg_cap
            elif adjustment < -cfg_cap:
                detail['floored'] = True
                detail['uncapped_total'] = round(adjustment, 4)
                adjustment = -cfg_cap
        
        detail['total_adjustment'] = round(adjustment, 4)
        return adjustment, detail


# Singleton instance (thread-safe)
_engine: Optional[PenaltyRewardEngine] = None
_engine_lock = threading.Lock()


def get_penalty_reward_engine() -> PenaltyRewardEngine:
    """Get singleton instance of PenaltyRewardEngine (thread-safe)."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:  # Double-checked locking
                _engine = PenaltyRewardEngine()
    return _engine
