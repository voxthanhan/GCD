#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Signal Classifier - Partial Softmax Signal Generation (v5.5)

Chuyển đổi factor scores (0-100) thành phân phối xác suất 3 lớp:
P(BULLISH), P(NEUTRAL), P(BEARISH) qua softmax normalization.

v2.0 Upgrades:
A. PR Delta Propagation — penalty/reward delta fed into logits
B. Adaptive Temperature — regime-aware softmax temperature
C. Stage Multiplicative Scaling — scale logits, not just shift
D. Extended Context Rules — divergence, volume climax, stage transition
E. Signal Hysteresis — whipsaw prevention via previous signal inertia
F. Neutral Class Rebalancing — improved neutral weight sensitivity

v3.0 Upgrades:
G. Multi-Timeframe Weighting — fast/slow factor divergence detection
H. Confidence-Calibrated Thresholds — factor agreement gating
I. Asymmetric Bear Weights — implemented for momentum & candlestick
J. Score Outlier Dampening — prevent single-factor dominance
K. Enhanced Hysteresis — cooldown + whipsaw detection
L. Score Validity Guard — NaN/None/out-of-range sanitization
M. Granular Adaptive Temperature — smooth interpolation
N. Stage 2 Sub-Classification — early/late Stage 2 detection
P. Reversal-Aware Hysteresis — adaptive inertia reduction on reversal

v3.5 Upgrades:
Q. Reversal-Aware Temperature — fix Temperature Paradox in reversal zones
R. Unlocked Momentum/Candlestick — amplified weights + 1.40× bear ratio

v4.0 Upgrades:
S. Cluster-Based Weight Allocation — 6-cluster hierarchical weighting with
   intra-cluster correlation discount and bear ratio standardization

v5.0 Upgrades (Institutional Signal Engine):
T. Pipeline Architecture — SignalContext-based pipeline with _stage_*() methods
U. Audit Trail — AuditEntry tracking for institutional explainability
V. Calibrated Confidence — multi-dimensional confidence score

v5.5 Upgrades (Signal Quality & Pipeline Completion):
W. Logit Magnitude Guard — cap total logit swing to prevent softmax saturation
X. Pipeline Stage Refactor — composable _stage_*() methods with orchestrator
Y. D7: RS Momentum Confluence — RS level+slope confirmation/warning
Z. D8: Volume Dry-Up Warning — low volume in Stage 2 distribution risk

v9.0 Upgrades (Structural Anchor):
BB. Base_Bias — total_score → sigmoid-gated bias (dead zone + dynamic damping)
    Replaces deprecated v7.x total_score weight with a consensus-strength
    signal that avoids double-counting while bridging the scoring/signal gap.

Quy trình:
1. Score validation & sanitization (Upgrade L)
2. Score → Centered value: (score - 50)
3. Outlier dampening (Upgrade J)
4. Multi-timeframe divergence boost (Upgrade G)
5. Weighted logit combination cho mỗi class
6. PR delta adjustment (Upgrade A)
7. Stage adjustments — shift + scale (Upgrade C) + Stage 2 sub (Upgrade N)
8. Context adjustments — original + extended (Upgrade D)
9. Reversal-aware hysteresis (Upgrade K + P)
10. Reversal-aware adaptive temperature → Softmax normalization (Upgrade M + Q)
11. Factor agreement check (Upgrade H)
12. Probabilities → Signal string + confidence
"""

import copy
import logging
import math
import yaml
from collections import Counter
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, List

from core.data.signal_context import AuditEntry, SignalContext


_logger = logging.getLogger(__name__)


# =============================================================================
# SIGNAL CLASSIFIER CONFIG LOADER (singleton, loaded once at module level)
# =============================================================================

_SIGNAL_CONFIG_PATH = Path(__file__).parent.parent.parent / 'config' / 'signal_classifier_config.yaml'


def _deep_merge_signal(base: dict, override: dict) -> dict:
    """Recursively merge override into base dict (deep copy to protect base)."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge_signal(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# =============================================================================
# UPGRADE K: HYSTERESIS FEATURE COMPUTATION (pure functions, no DB dependency)
# =============================================================================

def _signal_direction(signal: str) -> str:
    """Map Vietnamese signal string to direction category."""
    if not signal:
        return 'NEUT'
    if any(kw in signal for kw in ('MUA MẠNH', 'MUA', 'THEO DÕI MUA')):
        return 'BULL'
    elif any(kw in signal for kw in ('BÁN MẠNH', 'BÁN', 'THEO DÕI BÁN')):
        return 'BEAR'
    return 'NEUT'


def compute_hysteresis_features(recent_signals: List[str]) -> Tuple[int, int]:
    """
    Compute signal_age and flip_count_5bar from recent signal history.
    
    Pure computation function — no DB dependency.
    
    Args:
        recent_signals: List of signal strings, newest-first
        
    Returns:
        (signal_age, flip_count_5bar)
        - signal_age: consecutive bars with same direction as current (0 if unknown)
        - flip_count_5bar: direction changes in last 5 bars
    """
    if len(recent_signals) < 2:
        return (0, 0)
    
    directions = [_signal_direction(s) for s in recent_signals]
    
    # signal_age: count consecutive same-direction from index 0 (current)
    current_dir = directions[0]
    signal_age = 0
    for d in directions[1:]:
        if d == current_dir:
            signal_age += 1
        else:
            break
    
    # flip_count_5bar: count direction changes in last 5 bars
    flip_count = 0
    for i in range(1, min(len(directions), 6)):
        if directions[i] != directions[i - 1]:
            flip_count += 1
    
    return (signal_age, flip_count)


def _get_default_signal_config() -> dict:
    """Return default signal classifier configuration."""
    return {
        'temperature': 12.0,
        # Upgrade F: Rebalanced neutral weights — neutral class has small
        # independent contribution so P(NEUTRAL) responds to real uncertainty.
        # v4.0 Upgrade S: Cluster-based weight allocation
        'weights': {
            # v8.0: Removed 'total' — it was a composite of sub-scores,
            # causing double-counting. Its 6% budget redistributed:
            # trend +3%, momentum +2%, volume +1%.
            'trend':           [0.28,  0.04, -0.28],     # Cluster 1: Trend (25%)
            'momentum':        [0.20,  0.03, -0.240],    # Cluster 2: Momentum (16%, 1.20× bear)
            'momentum_decay':  [0.10,  0.06, -0.140],    # Cluster 2: Momentum (8%, 1.40× bear)
            'candlestick':     [0.04,  0.02, -0.056],    # Cluster 2: Momentum (3%, 1.40× bear)
            'rs_ibd':          [0.12,  0.00, -0.12],     # Cluster 3: RS (11%)
            'mansfield_rs':    [0.07,  0.00, -0.07],     # Cluster 3: RS (6%)
            'mansfield_slope': [0.04,  0.00, -0.04],     # Cluster 3: RS (3%)
            'volume':          [0.11,  0.05, -0.11],     # Cluster 4: Volume (11%)
            'volatility':      [0.04,  0.00, -0.04],     # Cluster 5: Risk (4%)
            'entry_zone':      [0.06,  0.02, -0.06],     # Cluster 6: Entry (5%)
        },
        'normalization': {
            'mansfield_rs_scale': 15.0,
            'mansfield_slope_scale': 0.8,
        },
        # Upgrade C: Stage adjustments with multiplicative scaling
        'stage_adjustments': {
            1: {'bullish': 0.15, 'neutral': 0.0, 'bearish': -0.10,
                'bull_scale': 1.0, 'bear_scale': 1.0},
            2: {'bullish': 0.0, 'neutral': 0.0, 'bearish': 0.0,
                'bull_scale': 1.0, 'bear_scale': 1.0},
            3: {'bullish': -0.30, 'neutral': 0.20, 'bearish': 0.10,
                'bull_scale': 0.85, 'bear_scale': 1.1},
            4: {'bullish': -0.50, 'neutral': 0.10, 'bearish': 0.30,
                'bull_scale': 0.70, 'bear_scale': 1.2},
            # v11.0: Gravity Loophole fix config
            'gravity_loophole': {
                'enabled': True,
                'fallback_stage': 3,
                'min_confirmation_days': 3,
                'temp_ratio_scale': 0.5,
            },
        },
        'context': {
            'super_momentum': {
                'rsi_min': 70, 'adx_min': 25,
                'bullish_push': 0.15, 'bearish_reduce': -0.10,
                # v6.0: Stage Guard + RSI Tier
                'rsi_extreme': 80, 'extreme_scale': 0.5,
                'entry_zone_min': 50, 'blocked_stages': [3, 4],
            },
            'oversold_divergence': {
                'rsi_max': 25, 'bullish_push': 0.10,
                'bearish_reduce': -0.05,
                'blocked_stages': [3, 4],
            },
            # Upgrade D: Extended context rules
            'trend_momentum_divergence': {
                'trend_min': 65,
                'decay_max': 35,
                'bullish_reduce': -0.10,
                'neutral_push': 0.08,
            },
            'volume_climax_warning': {
                'volume_score_min': 70,
                'candle_score_max': 35,
                'bearish_push': 0.08,
            },
            'stage_transition': {
                '2_to_3': {'bullish_reduce': -0.12, 'neutral_push': 0.10},
                '1_to_2': {'bullish_push': 0.08, 'bearish_reduce': -0.05},
            },
            # v3.0 Upgrade D4: Price Extension FOMO Warning
            'price_extension_warning': {
                'z_threshold': 2.0,
                'bullish_reduce': -0.12,
                'neutral_push': 0.08,
            },
            # v3.0 Upgrade D5: Structure-Volume Confluence
            'structure_volume_confluence': {
                'bullish_push': 0.10,
                'bearish_reduce': -0.05,
            },
            # v3.3 Upgrade D6: Extreme Candle Warning (ECO context rule)
            'extreme_candle_warning': {
                'spread_ratio_min': 3.0,
                'price_change_threshold': 5.0,
                'bearish_bull_reduce': -0.15,
                'bearish_bear_push': 0.10,
                'bullish_bull_push': 0.10,
                'bullish_bear_reduce': -0.08,
            },
            # v5.5 Upgrade Y: RS Momentum Confluence
            'rs_momentum_confluence': {
                'enabled': True,   # Matches YAML v6.0
                'rs_high': 60.0,
                'rs_low': 40.0,
                'slope_high': 60.0,
                'slope_low': 40.0,
                'confluence_bull_push': 0.06,
                'confluence_bear_push': 0.06,
                'divergence_neut_push': 0.05,
                'divergence_bull_reduce': -0.05,
                'recovery_bull_push': 0.04,
                'recovery_bear_reduce': -0.03,
            },
            # v5.5 Upgrade Z: Volume Dry-Up Warning
            'volume_dryup_warning': {
                'enabled': True,   # Matches YAML v6.0
                'volume_threshold': 35.0,
                'neut_push': 0.06,
                'bull_reduce': -0.04,
                'unconfirmed_scale': 0.6,
            },
            # v6.0 Upgrade D9: RSI Extreme + Entry Zone Composite
            'rsi_extreme_entry_zone': {
                'enabled': True,   # Matches YAML v6.0
                'rsi_extreme': 80, 'entry_zone_max': 35,
                'bull_reduce': -0.18, 'neut_push': 0.10,
            },
            # v6.0 Upgrade D10: Distribution Stall Pattern
            'distribution_stall': {
                'enabled': True,   # Matches YAML v6.0
                'trend_min': 65, 'decay_stall_min': 35,
                'decay_stall_max': 50, 'volume_weak_max': 40,
                'bull_reduce': -0.08, 'neut_push': 0.06,
            },
        },
        'signal_thresholds': {
            'strong': {'p_min': 0.70, 'gap_min': 0.25},
            'moderate': {'p_min': 0.55, 'gap_min': 0.10},
            'weak': {'p_min': 0.42},
        },
        # Upgrade A: PR delta propagation sensitivity
        'pr_delta': {
            'sensitivity': 0.12,       # How much PR delta affects logits
            'bull_share': 0.6,         # 60% of effect goes to bullish logit
            'bear_share': 0.6,         # 60% reduces bearish logit (sign flipped)
            'neut_share': 0.1,         # Small effect on neutral
        },
        # Upgrade B/M/Q: Adaptive temperature config (v3.5: reversal-aware)
        'adaptive_temperature': {
            'enabled': True,
            'min_temp': 4.0,
            'max_temp': 16.0,
            # v3.0 Upgrade M: smooth interpolation replaces step thresholds
            'high_variance_threshold': 200,  # Score variance > this → min temp adj
            'high_variance_adj': -2.0,
            'low_variance_threshold': 50,    # Score variance < this → max temp adj
            'low_variance_adj': 3.0,
            'trending_stage_adj': -1.0,      # Extra sharpness for Stage 2/4
            # v3.5 Upgrade Q: Reversal-Aware Temperature
            'reversal_zone': {
                'enabled': True,
                'divergence_threshold': 15.0,  # Fast-slow gap to trigger
                'temp_override_adj': 3.0,      # Temp increase in reversal zone
                'fast_factors': ['momentum', 'momentum_decay', 'candlestick'],
                'slow_factors': ['trend', 'mansfield_rs'],
            },
        },
        # Upgrade E/K/P: Signal hysteresis config (v3.0: enhanced + reversal-aware)
        'hysteresis': {
            'enabled': True,
            'strength': 0.08,  # Logit inertia toward previous signal direction
            # v3.0 Upgrade K: Enhanced hysteresis
            'age_factor_rate': 0.1,      # Inertia grows 0.1 per bar of signal age
            'age_factor_max': 2.0,       # Max age multiplier
            'whipsaw_penalty': 0.3,      # Extra inertia per recent flip
            'whipsaw_factor_max': 2.0,   # Upper cap for whipsaw multiplier
            'effective_strength_max': 0.30,  # Hard cap on total hysteresis shift
            # v3.4 Upgrade P / v3.6 Fix: Reversal-aware hysteresis
            'reversal_aware': {
                'enabled': True,
                'onset_threshold': 0.02,      # v3.6: lowered 0.05→0.02 for faster ramp
                'saturation_threshold': 0.15, # v3.6: lowered 0.25→0.15 for faster saturation
                'min_scale': 0.05,            # v3.6: lowered 0.10→0.05, allows 95% suppression
                'whipsaw_decay_rate': 0.5,    # v3.6: reversal pressure decays whipsaw factor
            },
        },
        # v3.0 Upgrade J: Score Outlier Dampening
        'outlier_dampening': {
            'enabled': True,
            'deviation_threshold': 25.0, # Only dampen scores > 25 pts from mean
            'dampening_factor': 0.3,     # Squash 30% of excess deviation
        },
        # v3.0 Upgrade H: Confidence-Calibrated Thresholds
        'factor_agreement': {
            'enabled': True,
            'low_agreement_threshold': 0.45,  # Below this → downgrade strength
            'directional_dead_zone': 5.0,     # Score within 50±5 = non-directional
        },
        # v3.0 Upgrade G: Multi-Timeframe Weighting
        'multi_timeframe': {
            'enabled': True,
            'divergence_threshold': 12.0,  # Fast-slow gap needed to activate
            'divergence_boost': 0.15,      # Weight boost for fast factors
            'fast_factors': ['momentum', 'momentum_decay', 'candlestick'],
            'slow_factors': ['trend', 'mansfield_rs'],
        },
        # v3.0 Upgrade N: Stage 2 Sub-Classification
        'stage2_sub': {
            'enabled': True,
            'accel_threshold': 65,   # momentum_decay > this → accelerating
            'decel_threshold': 35,   # momentum_decay < this → decelerating
            'accel_bull_push': 0.05,
            'decel_bull_reduce': -0.08,
            'decel_neut_push': 0.05,
        },
        # v3.2 Upgrade O: Volatility Damping Factor (non-linear)
        'volatility_damping': {
            'enabled': True,
            'vol_threshold': 40.0,   # volatility_score below this triggers damping
            'knee_point': 15.0,      # sigmoid center (score units below threshold)
            'steepness': 0.15,       # sigmoid steepness
            'bull_damping': 0.20,    # max bullish logit reduction
            'neutral_push': 0.15,    # max neutral logit boost
            'bear_push': 0.10,       # max bearish logit boost
        },
        # v5.0 Upgrade V: Calibrated Confidence (multi-dimensional)
        'calibrated_confidence': {
            'enabled': True,
            'weights': {
                'prob_gap': 0.40,
                'factor_agreement': 0.30,
                'score_variance': 0.15,
                'hysteresis_stability': 0.15,
            },
            'score_variance_scale': 400.0,
        },
        # v5.5 Upgrade W: Logit Magnitude Guard
        'logit_guard': {
            'enabled': True,   # Matches YAML; max_spread=5.0 is safe
            'max_spread': 5.0,
        },
        # v6.0 Upgrade AA: Progressive Signal-Age Fatigue
        'signal_age_fatigue': {
            'enabled': True,   # Matches YAML v6.0
            'age_threshold': 5,
            'fatigue_rate': 0.02,
            'max_fatigue': 0.15,
        },
        # v7.0: Positional Awareness (reads from ctx.indicators)
        'positional_awareness': {
            'enabled': True,
            'demand_near_support': {
                'max_distance_pct': 2.0,
                'bull_push': 0.06,
            },
            'supply_near_resistance': {
                'max_distance_pct': 2.0,
                'bear_push': 0.06,
                'bull_reduce': -0.08,
            },
            'ceiling_trap': {
                'max_distance_pct': 1.5,
                'z_poc_min': 1.5,
                'bull_reduce': -0.10,
                'neut_push': 0.06,
            },
            'vcp_breakout': {
                'pivot_distance_pct': 3.0,
                'bull_push_scale': 0.08,
            },
            'pocket_pivot': {
                'bull_push': 0.04,
            },
            'sweep_confluence': {
                'bull_push_scale': 0.06,
            },
        },
        # v7.0: Risk-Reward Gate (reads from ctx.indicators)
        'risk_reward_gate': {
            'enabled': True,
            'favorable': {
                'rr_min': 3.0,
                'bull_boost': 0.06,
            },
            'unfavorable': {
                'rr_max': 0.8,
                'bull_reduce': -0.08,
                'neut_push': 0.05,
            },
            'extreme_unfavorable': {
                'rr_max': 0.5,
                'hard_gate': True,
            },
        },
        # v9.0: Structural Anchor — total_score as Base_Bias
        # Converts total_score into a sigmoid-gated bias that only activates
        # when the composite score deviates strongly from neutral (50).
        # Dead zone prevents noise amplification near neutral.
        'base_bias': {
            'enabled': True,
            'dead_zone': 15.0,        # |deviation from 50| < this → bias ≈ 0
            'steepness': 0.20,        # Sigmoid transition sharpness
            'bias_strength': 0.08,    # Max bias magnitude per logit
            'damping_ratio': 0.50,    # Opposite-direction damping (0=none, 1=full)
            'neut_share': 0.10,       # Neutral logit opposing share
        },
        # v10.0: Fibonacci Context — structural price-level awareness
        # Adjusts logits based on current price position relative to
        # Fibonacci retracement/extension levels from market_structure.
        'fibonacci_context': {
            'enabled': True,
            'golden_zone': {
                'stages': [1, 2],           # Only apply in accumulation/advancing
                'max_bull_push': 0.08,      # Max bullish logit boost
                'confluence_scale': 0.08,   # bull_push = min(max, confluence/100 * scale)
                'bear_damping': 0.50,       # Opposite-direction damping ratio
            },
            'deep_retrace': {
                'stages': [3, 4],           # Warning in topping/declining stages
                'bear_push': 0.06,          # Bearish logit boost
                'bull_damping': 0.50,       # Opposite-direction damping ratio
            },
            'extension': {
                'bull_reduce': -0.06,       # Reduce bullish conviction
                'neut_push': 0.04,          # Push neutral (uncertainty)
            },
        },
    }


def _load_signal_config() -> dict:
    """Load signal classifier config from YAML with deep-merge fallback."""
    defaults = _get_default_signal_config()
    try:
        with open(_SIGNAL_CONFIG_PATH, 'r', encoding='utf-8') as f:
            user_config = yaml.safe_load(f) or {}
            _logger.info(f"Loaded YAML config from: {_SIGNAL_CONFIG_PATH}")
        # Convert stage_adjustments keys from string to int (YAML loads as str)
        # v11.0: Skip non-numeric keys like 'gravity_loophole'
        if 'stage_adjustments' in user_config:
            sa = user_config['stage_adjustments']
            converted = {}
            for k, v in sa.items():
                try:
                    converted[int(k)] = v
                except (ValueError, TypeError):
                    converted[k] = v  # Keep string keys (e.g., 'gravity_loophole')
            user_config['stage_adjustments'] = converted
        return _deep_merge_signal(defaults, user_config)
    except FileNotFoundError:
        return defaults
    except Exception as e:
        print(f"Warning: Could not load signal_classifier_config.yaml: {e}")
        return defaults


_SIGNAL_CFG = _load_signal_config()


@dataclass
class SignalResult:
    """Output của signal classifier (v5.0: extended with audit trail)"""
    signal: str                # "MUA MẠNH", "MUA", "THEO DÕI MUA", "TRUNG LẬP", ...
    p_bullish: float           # 0.0 - 1.0
    p_neutral: float           # 0.0 - 1.0
    p_bearish: float           # 0.0 - 1.0
    confidence: float          # max(p) - second_max(p), 0.0 - 1.0
    signal_strength: str       # "STRONG", "MODERATE", "WEAK"
    stage_adjusted: bool = False  # Whether stage adjustment was applied
    # v5.0 Upgrade U: Audit Trail — institutional explainability
    audit_trail: List[AuditEntry] = field(default_factory=list)
    top_contributors: List[str] = field(default_factory=list)  # Top 3 factors
    logit_breakdown: Dict[str, float] = field(default_factory=dict)
    # v5.0 Upgrade V: Calibrated confidence
    raw_confidence: float = 0.0          # Original gap metric
    calibrated_confidence: float = 0.0   # Multi-dimensional score


class SignalClassifier:
    """
    Partial Softmax Signal Classifier (v5.0 — Institutional Signal Engine)
    
    Chuyển đổi factor scores (0-100) thành xác suất 3 lớp qua:
    1. Score centering: (score - 50) / temperature → normalized input
    2. Weighted logit combination cho mỗi class
    3. PR delta propagation (v2.0 Upgrade A)
    4. Stage-based logit adjustments — shift + scale (v2.0 Upgrade C)
    5. Context adjustments — original + extended (v2.0 Upgrade D)
    6. Hysteresis inertia (v2.0 Upgrade E)
    7. Adaptive temperature softmax (v2.0 Upgrade B)
    8. Signal string derivation từ probabilities + confidence
    
    v5.0: Uses SignalContext pipeline with audit trail and calibrated confidence.
    
    Configuration loaded from signal_classifier_config.yaml.
    """
    
    def __init__(self, weights: Optional[Dict] = None, temperature: Optional[float] = None,
                 config: Optional[Dict] = None):
        """
        Initialize classifier with optional custom weights and temperature.
        
        Args:
            weights: Custom logit weights per factor. If None, uses config.
            temperature: Custom temperature. If None, uses config.
            config: Full config dict. If None, uses module-level _SIGNAL_CFG.
        """
        cfg = config or _SIGNAL_CFG
        self.config = cfg
        self.weights = weights or cfg['weights']
        self.temperature = temperature if temperature is not None else cfg['temperature']
        # Track if temperature was explicitly overridden (disable adaptive temp)
        self._explicit_temperature = temperature is not None
        # Guard: temperature=0 causes division by zero in _scores_to_logits
        if self.temperature == 0.0:
            raise ValueError(
                "temperature=0.0 causes division by zero in _scores_to_logits. "
                "Use a small positive value (e.g., 0.1) for sharp distributions."
            )
        self.mansfield_rs_scale = cfg['normalization']['mansfield_rs_scale']
        self.mansfield_slope_scale = cfg['normalization']['mansfield_slope_scale']
        self.stage_adjustments = cfg['stage_adjustments']
        # v11.0: Gravity Loophole config (extracted from stage_adjustments)
        self.gravity_loophole_cfg = self.stage_adjustments.get('gravity_loophole', {})
        self.context_cfg = cfg['context']
        self.signal_thresholds = cfg['signal_thresholds']
        # Upgrade A: PR delta config
        self.pr_delta_cfg = cfg.get('pr_delta', {})
        # Upgrade B/M: Adaptive temperature config
        self.adaptive_temp_cfg = cfg.get('adaptive_temperature', {})
        # Upgrade E/K: Hysteresis config
        self.hysteresis_cfg = cfg.get('hysteresis', {})
        # v3.0 Upgrade J: Outlier dampening config
        self.outlier_cfg = cfg.get('outlier_dampening', {})
        # v3.0 Upgrade H: Factor agreement config
        self.agreement_cfg = cfg.get('factor_agreement', {})
        # v3.0 Upgrade G: Multi-timeframe config
        self.multi_tf_cfg = cfg.get('multi_timeframe', {})
        # v3.0 Upgrade N: Stage 2 sub-classification config
        self.stage2_sub_cfg = cfg.get('stage2_sub', {})
        # v3.2 Upgrade O: Volatility damping config
        self.vol_damping_cfg = cfg.get('volatility_damping', {})
        # v5.0 Upgrade V: Calibrated confidence config
        self.calibrated_conf_cfg = cfg.get('calibrated_confidence', {})
        # v5.5 Upgrade W: Logit guard config
        self.logit_guard_cfg = cfg.get('logit_guard', {})
        # v6.0 Upgrade AA: Signal-age fatigue config
        self.signal_age_fatigue_cfg = cfg.get('signal_age_fatigue', {})
        # v7.0: Positional Awareness & Risk-Reward Gate config
        self.positional_cfg = cfg.get('positional_awareness', {})
        self.rr_gate_cfg = cfg.get('risk_reward_gate', {})
        # v10.0: Fibonacci Context config
        self.fibonacci_ctx_cfg = cfg.get('fibonacci_context', {})
        # v9.0: Structural Anchor — Base_Bias config
        self.base_bias_cfg = cfg.get('base_bias', {})
    
    # v5.5 Pipeline Stage Registry (Upgrade X)
    # Each stage name maps to a method that takes (ctx: SignalContext) → None
    _PIPELINE_STAGES = [
        '_stage_compute_temperature',       # Adaptive temp (Upgrade B/M/Q)
        '_stage_multi_timeframe_boost',      # Weight boost (Upgrade G)
        '_stage_scores_to_logits',           # Core logit computation
        '_stage_pr_delta',                   # PR delta propagation (Upgrade A)
        '_stage_base_bias',                  # Structural Anchor bias (v9.0)
        '_stage_stage_adjustment',           # Stage shift + scale (Upgrade C/N)
        '_stage_context_rules',              # Context adjustments (Upgrade D)
        '_stage_fibonacci_context',          # Fibonacci level context (v10.0)
        '_stage_volatility_damping',         # Vol damping (Upgrade O)
        '_stage_positional_awareness',       # Positional context (v7.0)
        '_stage_risk_reward_gate',           # R/R gating (v7.0)
        '_stage_signal_age_fatigue',         # Signal-age fatigue (Upgrade AA) — after context/positional to prevent partial negation
        '_stage_hysteresis',                 # Signal inertia (Upgrade E/K/P)
        '_stage_logit_guard',                # Logit magnitude guard (Upgrade W)
        '_stage_softmax',                    # Softmax normalization
        '_stage_derive_signal',              # Signal string + strength + confidence
        '_stage_calibrated_confidence',      # Multi-dim confidence (Upgrade V)
        '_stage_audit_summary',              # Top contributors + logit breakdown
    ]
    
    def classify(
        self,
        trend_score: float,
        momentum_score: float,
        volume_score: float,
        volatility_score: float,
        indicators: Optional[Dict] = None,
        stage: int = 0,
        stage_confirmed: bool = False,
        rs_ibd: int = 50,
        mansfield_rs: float = 0.0,
        mansfield_slope: float = 0.0,
        momentum_decay_score: float = 50.0,
        candlestick_score: float = 50.0,
        entry_zone_score: float = 50.0,
        # === v2.0 NEW PARAMETERS ===
        penalty_reward_delta: float = 0.0,  # Upgrade A: PR delta fed into logits
        previous_signal: str = '',          # Upgrade E: previous signal for hysteresis
        # === v3.0 NEW PARAMETERS ===
        signal_age: int = 0,                # Upgrade K: bars since last signal change
        flip_count_5bar: int = 0,           # Upgrade K: signal flips in last 5 bars
        # === v9.0: Structural Anchor ===
        total_score: float = 50.0,          # Composite score for Base_Bias (0-100)
    ) -> SignalResult:
        """
        Main classification entry point.
        
        Converts factor scores into a probability distribution over
        3 classes (BULLISH, NEUTRAL, BEARISH) and derives a signal string.
        
        v5.5: Uses composable pipeline stages via _run_pipeline().
        
        v8.0: total_score REMOVED from logit weight matrix (double-counting fix).
        v9.0: total_score RE-INTRODUCED as Structural Anchor (Base_Bias).
        Instead of being a feature in the weight matrix, total_score now serves
        as a sigmoid-gated bias that only activates when the composite score
        deviates strongly from neutral (50). This provides consensus-strength
        information without double-counting individual sub-scores.
        
        Args:
            trend_score: Trend factor score (0-100)
            momentum_score: Momentum factor score (0-100)
            volume_score: Volume factor score (0-100)
            volatility_score: Volatility factor score (0-100)
            indicators: Raw indicators dict (for RSI/ADX context, optional)
            stage: Weinstein stage (0-4), 0 = unknown
            stage_confirmed: Whether stage is confirmed (prevents whipsaw)
            rs_ibd: IBD-style RS ranking (1-99), default 50 (neutral)
            mansfield_rs: Mansfield RS (% above/below 52w MA), default 0.0
            mansfield_slope: Mansfield RS slope (% per week), default 0.0
            momentum_decay_score: Momentum trajectory (0-100), 50=neutral
            candlestick_score: Candlestick pattern score (0-100), 50=neutral
            entry_zone_score: Entry zone quality score (0-100), 50=neutral
            penalty_reward_delta: PR delta fed into logits (v2.0 Upgrade A)
            previous_signal: Previous signal string for hysteresis (v2.0)
            signal_age: Bars since last signal change (v3.0 Upgrade K)
            flip_count_5bar: Signal flips in last 5 bars (v3.0 Upgrade K)
            total_score: Composite score for Base_Bias (v9.0 Structural Anchor)
            
        Returns:
            SignalResult with signal string, probabilities, confidence,
            audit trail, and calibrated confidence
        """
        ctx = self._build_context(
            trend_score, momentum_score, volume_score,
            volatility_score, indicators, stage, stage_confirmed,
            rs_ibd, mansfield_rs, mansfield_slope,
            momentum_decay_score, candlestick_score, entry_zone_score,
            penalty_reward_delta, previous_signal, signal_age, flip_count_5bar,
            total_score,
        )
        self._run_pipeline(ctx)
        return self._build_result(ctx)
    
    def _build_context(
        self,
        trend_score: float, momentum_score: float,
        volume_score: float, volatility_score: float,
        indicators: Optional[Dict], stage: int, stage_confirmed: bool,
        rs_ibd: int, mansfield_rs: float, mansfield_slope: float,
        momentum_decay_score: float, candlestick_score: float,
        entry_zone_score: float, penalty_reward_delta: float,
        previous_signal: str, signal_age: int, flip_count_5bar: int,
        total_score: float = 50.0,
    ) -> SignalContext:
        """Build and sanitize SignalContext from raw inputs."""
        # Normalize Mansfield scores via tanh
        mansfield_rs_norm = 50.0 + 50.0 * math.tanh(mansfield_rs / self.mansfield_rs_scale)
        mansfield_slope_norm = 50.0 + 50.0 * math.tanh(mansfield_slope / self.mansfield_slope_scale)
        
        # v8.0: 'total' removed from scores dict — it was a weighted
        # composite of the sub-scores below, causing double-counting
        # in logit computation. See implementation_plan for details.
        scores = {
            'trend': trend_score,
            'momentum': momentum_score,
            'volume': volume_score,
            'volatility': volatility_score,
            'rs_ibd': float(rs_ibd),
            'mansfield_rs': mansfield_rs_norm,
            'mansfield_slope': mansfield_slope_norm,
            'momentum_decay': momentum_decay_score,
            'candlestick': candlestick_score,
            'entry_zone': entry_zone_score,
        }
        
        # Validate, sanitize (Upgrade L), then dampen outliers (Upgrade J)
        scores = self._validate_and_sanitize_scores(scores)
        scores = self._dampen_outlier_scores(scores)
        
        # v11.0: Extract stage_confirmation_days for graduated gravity
        _stage_conf_days = 0
        if indicators:
            _stage_conf_days = indicators.get('stage_confirmation_days', 0) or 0
        
        return SignalContext(
            scores=scores,
            effective_temp=self.temperature,
            stage=stage,
            stage_confirmed=stage_confirmed,
            stage_confirmation_days=_stage_conf_days,
            indicators=indicators,
            # Read from sanitized scores dict (post Upgrade L + J) to ensure
            # context rules and volatility damping see the same values as
            # logit computation. Fixes raw-vs-sanitized asymmetry.
            trend_score=scores['trend'],
            momentum_decay_score=scores['momentum_decay'],
            volume_score=scores['volume'],
            candlestick_score=scores['candlestick'],
            volatility_score=scores['volatility'],
            previous_signal=previous_signal,
            signal_age=signal_age,
            flip_count_5bar=flip_count_5bar,
            penalty_reward_delta=penalty_reward_delta,
            total_score=total_score,
        )
    
    def _run_pipeline(self, ctx: SignalContext) -> None:
        """Execute all pipeline stages in order on the SignalContext.
        
        v5.5 Upgrade X: Composable pipeline architecture.
        Each stage reads/writes ctx fields and optionally records audit entries.
        """
        # Pre-pipeline: factor agreement (needed by later stages)
        ctx.factor_agreement = self._compute_factor_agreement(ctx.scores)
        
        for stage_name in self._PIPELINE_STAGES:
            stage_fn = getattr(self, stage_name)
            stage_fn(ctx)
    
    def _build_result(self, ctx: SignalContext) -> SignalResult:
        """Convert populated SignalContext into a SignalResult."""
        return SignalResult(
            signal=ctx.signal,
            p_bullish=round(ctx.p_bull, 4),
            p_neutral=round(ctx.p_neut, 4),
            p_bearish=round(ctx.p_bear, 4),
            confidence=round(ctx.raw_confidence, 4),
            signal_strength=ctx.signal_strength,
            stage_adjusted=ctx.stage_adjusted,
            audit_trail=ctx.audit_trail,
            top_contributors=ctx.top_contributors,
            logit_breakdown=ctx.logit_breakdown,
            raw_confidence=round(ctx.raw_confidence, 4),
            calibrated_confidence=round(ctx.calibrated_confidence_value, 4),
        )
    
    # =========================================================================
    # Pipeline Stage Methods (v5.5 Upgrade X)
    # Each takes (ctx: SignalContext) → None, reads/writes ctx fields.
    # =========================================================================
    
    def _stage_compute_temperature(self, ctx: SignalContext) -> None:
        """Compute effective temperature (Upgrade B/M/Q)."""
        if self._explicit_temperature:
            ctx.effective_temp = self.temperature
        else:
            ctx.effective_temp = self._get_effective_temperature(
                ctx.scores, ctx.stage, ctx.stage_confirmed
            )
    
    def _stage_multi_timeframe_boost(self, ctx: SignalContext) -> None:
        """Apply multi-timeframe weight boost (Upgrade G)."""
        ctx.effective_weights = self._apply_multi_timeframe_boost(ctx.scores)
    
    def _stage_scores_to_logits(self, ctx: SignalContext) -> None:
        """Convert scores to 3-class logits (core computation)."""
        ctx.logit_bull, ctx.logit_neut, ctx.logit_bear = self._scores_to_logits(
            ctx.scores, ctx.effective_temp, ctx.effective_weights
        )
        # Note: logits start at 0.0 so absolute values == deltas here.
        # [INIT] prefix signals to audit consumers that this is the base
        # logit initialization, not a subsequent modification.
        ctx.record(
            'ScoresToLogits', ctx.logit_bull, ctx.logit_neut, ctx.logit_bear,
            f'[INIT] temp={ctx.effective_temp:.1f}, multi_tf={"yes" if ctx.effective_weights else "no"}',
        )
    
    def _stage_pr_delta(self, ctx: SignalContext) -> None:
        """Apply PR delta adjustment (Upgrade A)."""
        if ctx.penalty_reward_delta == 0.0:
            return
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        ctx.logit_bull, ctx.logit_neut, ctx.logit_bear = self._apply_pr_delta(
            ctx.logit_bull, ctx.logit_neut, ctx.logit_bear, ctx.penalty_reward_delta
        )
        ctx.record(
            'PRDelta',
            ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
            ctx.logit_bear - prev_bear,
            f'delta={ctx.penalty_reward_delta:.2f}',
        )
    
    def _stage_base_bias(self, ctx: SignalContext) -> None:
        """Apply Structural Anchor bias from total_score (v9.0).
        
        Converts total_score (0-100) into a sigmoid-gated bias that provides
        consensus-strength information to the logit space. Key properties:
        
        1. Dead Zone: |total_score - 50| < dead_zone → bias ≈ 0 (noise suppression)
        2. Sigmoid Gate: Smooth transition from dead zone to active zone
        3. Dynamic Damping: Asymmetric application to directional logits
        4. Zero-Drift: total_score=50 → bias=0.0 EXACTLY
        
        This is NOT double-counting because:
        - Sub-scores are features in the weight matrix (linear contribution)
        - Base_bias is a gated shift that only activates on strong consensus
        - Dead zone eliminates the neutral-range noise that caused v7.x issues
        """
        cfg = self.base_bias_cfg
        if not cfg.get('enabled', True):
            return
        
        # NaN/inf guard: treat invalid total_score as neutral (zero-drift)
        ts = ctx.total_score
        if math.isnan(ts) or math.isinf(ts):
            return
        
        # Deviation from neutral
        deviation = ts - 50.0  # Range: [-50, +50]
        
        # Zero-drift: exact neutral → skip entirely
        if abs(deviation) < 1e-9:
            return
        
        # Sigmoid gate: smooth transition around dead_zone boundary
        dead_zone = cfg.get('dead_zone', 15.0)
        steepness = cfg.get('steepness', 0.20)
        
        # gate = sigmoid((|deviation| - dead_zone) * steepness)
        # When |deviation| << dead_zone → gate ≈ 0 (noise suppressed)
        # When |deviation| >> dead_zone → gate ≈ 1 (fully active)
        gate_input = (abs(deviation) - dead_zone) * steepness
        gate = 1.0 / (1.0 + math.exp(-gate_input))
        
        # Early exit: gate too small → negligible effect
        if gate < 0.01:
            return
        
        # Normalized bias: [-1, 1] × gate
        raw_bias = (deviation / 50.0) * gate
        
        # Scale to logit-friendly range
        bias_strength = cfg.get('bias_strength', 0.08)
        base_bias = raw_bias * bias_strength
        
        # Dynamic Damping: asymmetric application
        damping_ratio = cfg.get('damping_ratio', 0.50)
        neut_share = cfg.get('neut_share', 0.10)
        
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        
        if base_bias > 0:
            # Bullish consensus → push bull up, dampen bear
            ctx.logit_bull += base_bias
            ctx.logit_bear -= base_bias * damping_ratio
        else:
            # Bearish consensus → push bear up, dampen bull
            ctx.logit_bear += abs(base_bias)
            ctx.logit_bull -= abs(base_bias) * damping_ratio
        
        # Neutral: small opposing push (stabilizer)
        ctx.logit_neut -= abs(base_bias) * neut_share
        
        ctx.record(
            'BaseBias',
            ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
            ctx.logit_bear - prev_bear,
            f'total_score={ctx.total_score:.1f}, gate={gate:.3f}, bias={base_bias:.4f}',
            deviation=round(deviation, 2),
            gate=round(gate, 4),
            base_bias=round(base_bias, 6),
        )
    
    def _stage_stage_adjustment(self, ctx: SignalContext) -> None:
        """Apply stage adjustments — shift + scale (Upgrade C/N).
        
        v11.0 Gravity Loophole Fix:
        Previously, unconfirmed Stage 4 stocks received NO stage penalty
        (early return), creating a 3-day "no-gravity zone" where stocks
        transitioning from Stage 3 → Stage 4 lost all bearish pressure.
        
        Now: unconfirmed Stage 4 receives a GRADUATED penalty that
        interpolates from the fallback stage penalty (Stage 3) to the
        full Stage 4 penalty based on confirmation_days progress.
        This ensures bearish pressure is never dropped during breakdowns.
        """
        stage = ctx.stage
        if stage not in self.stage_adjustments:
            return
        
        # v11.0: Graduated gravity for unconfirmed Stage 4
        # Instead of `return` (old behavior), apply interpolated penalty
        gl_cfg = self.gravity_loophole_cfg
        if stage == 4 and not ctx.stage_confirmed:
            if not gl_cfg.get('enabled', True):
                return  # Feature disabled → preserve old behavior
            
            fallback_stage = gl_cfg.get('fallback_stage', 3)
            min_conf_days = gl_cfg.get('min_confirmation_days', 3)
            conf_days = ctx.stage_confirmation_days
            
            adj_floor = self.stage_adjustments.get(fallback_stage)
            adj_target = self.stage_adjustments[4]
            
            if not adj_floor:
                # No fallback stage config → apply full Stage 4 as safety
                adj_floor = adj_target
            
            # Interpolation ratio: 0.0 (day 1) → 1.0 (day >= min_conf_days)
            # Day 1: 100% fallback (Stage 3) penalty
            # Day 2: ~50% interpolation toward Stage 4
            # Day 3+: 100% Stage 4 penalty
            ratio = min(1.0, max(0.0, conf_days / max(1, min_conf_days)))
            
            prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
            
            # Interpolate shifts
            bull_shift = adj_floor.get('bullish', 0) * (1 - ratio) + adj_target['bullish'] * ratio
            neut_shift = adj_floor.get('neutral', 0) * (1 - ratio) + adj_target['neutral'] * ratio
            bear_shift = adj_floor.get('bearish', 0) * (1 - ratio) + adj_target['bearish'] * ratio
            
            # Interpolate scales
            bull_scale = adj_floor.get('bull_scale', 1.0) * (1 - ratio) + adj_target.get('bull_scale', 1.0) * ratio
            bear_scale = adj_floor.get('bear_scale', 1.0) * (1 - ratio) + adj_target.get('bear_scale', 1.0) * ratio
            
            if bull_scale != 1.0:
                ctx.logit_bull *= bull_scale
            if bear_scale != 1.0:
                ctx.logit_bear *= bear_scale
            ctx.logit_bull += bull_shift
            ctx.logit_neut += neut_shift
            ctx.logit_bear += bear_shift
            ctx.stage_adjusted = True
            
            ctx.record(
                'StageGravityFix',
                ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
                ctx.logit_bear - prev_bear,
                f'stage=4(unconfirmed), conf_days={conf_days}, '
                f'ratio={ratio:.2f}, floor=Stage{fallback_stage}',
            )
            return
        
        adj = self.stage_adjustments[stage]
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        
        # Upgrade N: Stage 2 tries sub-classification first
        if stage == 2:
            ctx.logit_bull, ctx.logit_neut, ctx.logit_bear, ctx.stage_adjusted = (
                self._apply_stage2_sub(
                    ctx.logit_bull, ctx.logit_neut, ctx.logit_bear,
                    ctx.momentum_decay_score, ctx.stage_confirmed
                )
            )
            if ctx.stage_adjusted:
                ctx.record(
                    'Stage2Sub',
                    ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
                    ctx.logit_bear - prev_bear,
                    f'decay={ctx.momentum_decay_score:.0f}',
                )
        
        # Fallback to standard stage_adjustments if stage2_sub didn't apply
        if not ctx.stage_adjusted:
            bull_scale = adj.get('bull_scale', 1.0)
            bear_scale = adj.get('bear_scale', 1.0)
            if bull_scale != 1.0:
                ctx.logit_bull *= bull_scale
            if bear_scale != 1.0:
                ctx.logit_bear *= bear_scale
            ctx.logit_bull += adj['bullish']
            ctx.logit_neut += adj['neutral']
            ctx.logit_bear += adj['bearish']
            ctx.stage_adjusted = True
            ctx.record(
                'StageAdjust',
                ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
                ctx.logit_bear - prev_bear,
                f'stage={stage}, confirmed={ctx.stage_confirmed}',
            )
    
    def _stage_signal_age_fatigue(self, ctx: SignalContext) -> None:
        """Apply progressive signal-age fatigue (Upgrade AA).
        
        Signals held too long without pullback face increasing conviction decay.
        Each bar beyond age_threshold, the dominant logit is reduced by
        fatigue_rate, capped at max_fatigue.
        
        Addresses mean-reversion risk: MUA MẠNH 15 phiên liên tiếp không pullback
        → xác suất đỉnh tăng theo thời gian.
        
        Zero-drift: disabled by default (enabled=False in config).
        """
        cfg = self.signal_age_fatigue_cfg
        if not cfg.get('enabled', False):
            return
        
        age_threshold = cfg.get('age_threshold', 5)
        if ctx.signal_age < age_threshold:
            return
        
        fatigue_rate = cfg.get('fatigue_rate', 0.02)
        max_fatigue = cfg.get('max_fatigue', 0.15)
        fatigue = min(max_fatigue, fatigue_rate * (ctx.signal_age - age_threshold))
        
        if fatigue <= 0:
            return
        
        prev_bull, prev_bear = ctx.logit_bull, ctx.logit_bear
        
        # Determine previous signal direction and apply fatigue
        if any(kw in ctx.previous_signal for kw in ('MUA MẠNH', 'MUA', 'THEO DÕI MUA')):
            ctx.logit_bull -= fatigue
        elif any(kw in ctx.previous_signal for kw in ('BÁN MẠNH', 'BÁN', 'THEO DÕI BÁN')):
            ctx.logit_bear -= fatigue
        else:
            return  # NEUTRAL signals don't fatigue
        
        ctx.record(
            'SignalAgeFatigue',
            ctx.logit_bull - prev_bull, 0.0,
            ctx.logit_bear - prev_bear,
            f'age={ctx.signal_age}, threshold={age_threshold}, fatigue={fatigue:.3f}',
        )
    
    def _stage_context_rules(self, ctx: SignalContext) -> None:
        """Apply context adjustments (Upgrade D)."""
        # Early return if no indicators provided — context rules need
        # RSI/ADX/MSB from upstream. Mansfield norms alone are insufficient.
        if ctx.indicators is None:
            _logger.debug("_stage_context_rules: indicators is None, skipping context rules")
            return

        # Inject normalized RS scores into indicators for D7 rule.
        # _build_context() stores tanh-normalized values in ctx.scores['mansfield_rs']
        # and ctx.scores['mansfield_slope'], but D7 reads from ctx.indicators.
        ctx.indicators['mansfield_rs_norm'] = ctx.scores.get('mansfield_rs', 50.0)
        ctx.indicators['mansfield_slope_norm'] = ctx.scores.get('mansfield_slope', 50.0)
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        ctx.logit_bull, ctx.logit_neut, ctx.logit_bear = self._apply_context_adjustments(
            ctx.logit_bull, ctx.logit_neut, ctx.logit_bear,
            ctx.indicators, ctx.trend_score, ctx.momentum_decay_score,
            ctx.volume_score, ctx.candlestick_score,
            ctx.scores.get('entry_zone', 50.0),
        )
        ctx.record(
            'ContextRules',
            ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
            ctx.logit_bear - prev_bear,
            'context adjustments applied',
        )
    
    def _stage_fibonacci_context(self, ctx: SignalContext) -> None:
        """Fibonacci level context rules (v10.0).
        
        Adjusts logits based on current price position relative to
        Fibonacci retracement/extension levels. Four rules:
        
        1. Golden Zone pullback (38.2%-61.8%) in bullish stage → support signal
        2. Deep retracement (61.8%-78.6%) in bearish stage → warning
        3. Extension zone (beyond swing range in trend direction) → FOMO caution
        4. Breakdown zone (beyond swing range AGAINST trend) → structural failure
        
        Fibonacci levels are pre-computed by core.data.fibonacci module and
        stored in ctx.indicators with 'fib_' prefix.
        
        Pipeline position: after _stage_context_rules, before _stage_volatility_damping.
        Rationale: Fibonacci is a structural context feature (like positional awareness),
        but should run before volatility damping which operates on absolute vol levels.
        """
        cfg = self.fibonacci_ctx_cfg
        if not cfg.get('enabled', False):
            return
        if not ctx.indicators:
            return
        
        fib_zone = ctx.indicators.get('fib_zone', 'NEUTRAL')
        if fib_zone == 'NEUTRAL':  # No fibonacci data computed
            return
        
        fib_confluence = ctx.indicators.get('fib_confluence_score', 0) or 0
        stage = ctx.stage
        structure_bias = ctx.indicators.get('structure_bias', 'NEUTRAL')
        
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        
        # Rule 1: Golden Zone pullback in bullish context
        # Price is at 38.2%-61.8% retracement — ideal buy zone if trend is intact
        golden_cfg = cfg.get('golden_zone', {})
        if (fib_zone == 'GOLDEN_ZONE'
                and stage in golden_cfg.get('stages', [1, 2])
                and structure_bias != 'BEARISH'):
            max_push = golden_cfg.get('max_bull_push', 0.08)
            scale = golden_cfg.get('confluence_scale', 0.08)
            bull_push = min(max_push, fib_confluence / 100.0 * scale)
            bear_damp = golden_cfg.get('bear_damping', 0.50)
            
            ctx.logit_bull += bull_push
            ctx.logit_bear -= bull_push * bear_damp
            ctx.record(
                'FibGoldenZone', bull_push, 0.0, -bull_push * bear_damp,
                f'confluence={fib_confluence:.0f}, stage={stage}',
            )
            return  # Only one fibonacci rule per bar
        
        # Rule 2: Deep retracement in bearish context
        # Price at 61.8%-78.6% retrace in Stage 3/4 — structural weakness warning
        deep_cfg = cfg.get('deep_retrace', {})
        if (fib_zone == 'DEEP_RETRACE'
                and stage in deep_cfg.get('stages', [3, 4])):
            bear_push = deep_cfg.get('bear_push', 0.06)
            bull_damp = deep_cfg.get('bull_damping', 0.50)
            
            ctx.logit_bear += bear_push
            ctx.logit_bull -= bear_push * bull_damp
            ctx.record(
                'FibDeepRetrace', -bear_push * bull_damp, 0.0, bear_push,
                f'stage={stage}',
            )
            return
        
        # Rule 3: Extension zone — FOMO warning (price beyond swing range in trend direction)
        ext_cfg = cfg.get('extension', {})
        if fib_zone == 'EXTENSION':
            bull_reduce = ext_cfg.get('bull_reduce', -0.06)
            neut_push = ext_cfg.get('neut_push', 0.04)
            
            ctx.logit_bull += bull_reduce
            ctx.logit_neut += neut_push
            ctx.record(
                'FibExtension', bull_reduce, neut_push, 0.0,
                'fib_zone=EXTENSION',
            )
            return
        
        # Rule 4: Breakdown zone — structural failure (price beyond swing range
        # in OPPOSITE direction of trend). Much stronger than EXTENSION.
        # UPTREND breakdown (price < swing_low) → heavy bearish penalty
        # DOWNTREND breakdown (price > swing_high) → bullish recovery signal
        breakdown_cfg = cfg.get('breakdown', {})
        if fib_zone == 'BREAKDOWN':
            fib_direction = ctx.indicators.get('fib_direction', 'NEUTRAL')
            
            if fib_direction == 'UPTREND':
                # Uptrend breakdown: price below swing_low → bearish penalty
                bear_push = breakdown_cfg.get('bear_push', 0.12)
                bull_reduce = breakdown_cfg.get('bull_reduce', -0.10)
                ctx.logit_bear += bear_push
                ctx.logit_bull += bull_reduce
                ctx.record(
                    'FibBreakdown', bull_reduce, 0.0, bear_push,
                    f'UPTREND_BREAKDOWN, stage={stage}',
                )
            elif fib_direction == 'DOWNTREND':
                # Downtrend breakdown: price above swing_high → bullish recovery
                bull_push = breakdown_cfg.get('recovery_bull_push', 0.08)
                bear_reduce = breakdown_cfg.get('recovery_bear_reduce', -0.06)
                ctx.logit_bull += bull_push
                ctx.logit_bear += bear_reduce
                ctx.record(
                    'FibBreakdown', bull_push, 0.0, bear_reduce,
                    f'DOWNTREND_BREAKDOWN, stage={stage}',
                )
    
    def _stage_volatility_damping(self, ctx: SignalContext) -> None:
        """Apply volatility damping (Upgrade O)."""
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        ctx.logit_bull, ctx.logit_neut, ctx.logit_bear = self._apply_volatility_damping(
            ctx.logit_bull, ctx.logit_neut, ctx.logit_bear, ctx.volatility_score
        )
        ctx.record(
            'VolatilityDamping',
            ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
            ctx.logit_bear - prev_bear,
            f'vol_score={ctx.volatility_score:.0f}',
        )
    
    def _stage_positional_awareness(self, ctx: SignalContext) -> None:
        """Apply positional awareness adjustments (v7.0).
        
        Reads market structure data from ctx.indicators to modulate logits
        based on price position relative to key structure levels:
        - Demand zone + near support → bullish push
        - Supply zone + near resistance → bearish push + bullish reduce
        - Ceiling trap (near resistance + extended z_poc) → bullish dampen
        - VCP near pivot in demand zone → bullish push
        - Pocket Pivot confirmed → bullish push
        - Liquidity sweep confirmed in demand → bullish push
        
        Zero-drift: disabled via config → no logit changes.
        """
        cfg = self.positional_cfg
        if not cfg.get('enabled', True) or ctx.indicators is None:
            return
        
        ind = ctx.indicators
        current_zone = ind.get('current_zone', 'NEUTRAL') or 'NEUTRAL'
        dist_support = ind.get('distance_to_support', 5.0) or 5.0
        dist_resistance = ind.get('distance_to_resistance', 5.0) or 5.0
        z_poc = ind.get('z_score_poc', 0.0) or 0.0
        zone_strength = ind.get('zone_strength', 0.5) or 0.5
        
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        detail_parts = []
        
        # --- Rule 1: Demand zone + near support ---
        cfg_dns = cfg.get('demand_near_support', {})
        if (current_zone == 'DEMAND' and
                dist_support <= cfg_dns.get('max_distance_pct', 2.0)):
            push = cfg_dns.get('bull_push', 0.06) * zone_strength
            ctx.logit_bull += push
            detail_parts.append(f'demand+support({dist_support:.1f}%,zs={zone_strength:.2f})')
        
        # --- Rule 2: Supply zone + near resistance ---
        cfg_snr = cfg.get('supply_near_resistance', {})
        if (current_zone == 'SUPPLY' and
                dist_resistance <= cfg_snr.get('max_distance_pct', 2.0)):
            ctx.logit_bear += cfg_snr.get('bear_push', 0.06) * zone_strength
            ctx.logit_bull += cfg_snr.get('bull_reduce', -0.08) * zone_strength
            detail_parts.append(f'supply+resist({dist_resistance:.1f}%,zs={zone_strength:.2f})')
        
        # --- Rule 3: Ceiling trap (near resistance + extended) ---
        cfg_ct = cfg.get('ceiling_trap', {})
        if (dist_resistance <= cfg_ct.get('max_distance_pct', 1.5) and
                z_poc >= cfg_ct.get('z_poc_min', 1.5)):
            ctx.logit_bull += cfg_ct.get('bull_reduce', -0.10)
            ctx.logit_neut += cfg_ct.get('neut_push', 0.06)
            detail_parts.append(f'ceiling_trap(dr={dist_resistance:.1f}%,z={z_poc:.2f})')
        
        # --- Rule 4: VCP near pivot in favorable zone ---
        cfg_vcp = cfg.get('vcp_breakout', {})
        vcp_detected = ind.get('vcp_detected', False)
        if vcp_detected and current_zone != 'SUPPLY':
            vcp_pivot = ind.get('vcp_pivot_price', 0) or 0
            current_close = ind.get('close', 0)
            if current_close and vcp_pivot > 0:
                dist_to_pivot_pct = abs(current_close - vcp_pivot) / vcp_pivot * 100
                if dist_to_pivot_pct <= cfg_vcp.get('pivot_distance_pct', 3.0):
                    vcp_conf = (ind.get('vcp_confidence', 0) or 0) / 100.0
                    push = cfg_vcp.get('bull_push_scale', 0.08) * vcp_conf
                    ctx.logit_bull += push
                    detail_parts.append(f'vcp(d={dist_to_pivot_pct:.1f}%,c={vcp_conf:.2f})')
        
        # --- Rule 5: Pocket Pivot confirmed ---
        cfg_pp = cfg.get('pocket_pivot', {})
        if ind.get('pocket_pivot_detected', False):
            ctx.logit_bull += cfg_pp.get('bull_push', 0.04)
            detail_parts.append('pocket_pivot')
        
        # --- Rule 6: Liquidity sweep confirmed in demand zone ---
        cfg_sw = cfg.get('sweep_confluence', {})
        if (ind.get('sweep_detected', False) and
                ind.get('sweep_confirmed', False) and
                ind.get('sweep_type', 'NONE') == 'STOP_HUNT_LOW' and
                current_zone == 'DEMAND'):
            conf_str = ind.get('sweep_confirmation_strength', 0.7) or 0.7
            push = cfg_sw.get('bull_push_scale', 0.06) * conf_str
            ctx.logit_bull += push
            detail_parts.append(f'sweep_demand(cs={conf_str:.2f})')
        
        # Only record if any rule fired
        if detail_parts:
            ctx.record(
                'PositionalAwareness',
                ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
                ctx.logit_bear - prev_bear,
                ', '.join(detail_parts),
            )
    
    def _stage_risk_reward_gate(self, ctx: SignalContext) -> None:
        """Apply risk-reward ratio gating (v7.0).
        
        Modulates bullish conviction based on risk/reward ratio:
        - R/R >= 3.0 + bullish dominant → boost bullish logit
        - R/R < 0.8 + bullish dominant → reduce bullish, push neutral
        - R/R < 0.5 (extreme) → hard gate: cap logit_bull at logit_neut
        
        Only affects bullish-dominant scenarios (logit_bull > logit_bear)
        to avoid reinforcing bearish signals when R/R is favorable.
        
        Zero-drift: disabled via config → no logit changes.
        """
        cfg = self.rr_gate_cfg
        if not cfg.get('enabled', True) or ctx.indicators is None:
            return
        
        rr = ctx.indicators.get('risk_reward_ratio', 1.0) or 1.0
        
        # Only gate when bullish is dominant direction
        bull_dominant = ctx.logit_bull > ctx.logit_bear
        if not bull_dominant:
            return
        
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        detail = ''
        
        # --- Tier 1: Extreme unfavorable R/R (hard gate) ---
        cfg_extreme = cfg.get('extreme_unfavorable', {})
        if rr <= cfg_extreme.get('rr_max', 0.5):
            if cfg_extreme.get('hard_gate', True):
                # Cap bullish logit at neutral level
                if ctx.logit_bull > ctx.logit_neut:
                    ctx.logit_bull = ctx.logit_neut
                    detail = f'hard_gate(rr={rr:.2f})'
        
        # --- Tier 2: Unfavorable R/R (soft reduce) ---
        elif rr <= cfg.get('unfavorable', {}).get('rr_max', 0.8):
            cfg_unfav = cfg['unfavorable']
            ctx.logit_bull += cfg_unfav.get('bull_reduce', -0.08)
            ctx.logit_neut += cfg_unfav.get('neut_push', 0.05)
            detail = f'unfavorable(rr={rr:.2f})'
        
        # --- Tier 3: Favorable R/R (boost) ---
        elif rr >= cfg.get('favorable', {}).get('rr_min', 3.0):
            cfg_fav = cfg['favorable']
            ctx.logit_bull += cfg_fav.get('bull_boost', 0.06)
            detail = f'favorable(rr={rr:.2f})'
        
        if detail:
            ctx.record(
                'RiskRewardGate',
                ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
                ctx.logit_bear - prev_bear,
                detail,
            )
    
    def _stage_hysteresis(self, ctx: SignalContext) -> None:
        """Apply enhanced hysteresis (Upgrade E/K/P)."""
        if not ctx.previous_signal or not self.hysteresis_cfg.get('enabled', True):
            return
        prev_bull, prev_neut, prev_bear = ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        ctx.logit_bull, ctx.logit_neut, ctx.logit_bear = self._apply_hysteresis(
            ctx.logit_bull, ctx.logit_neut, ctx.logit_bear, ctx.previous_signal,
            signal_age=ctx.signal_age, flip_count_5bar=ctx.flip_count_5bar,
        )
        ctx.record(
            'Hysteresis',
            ctx.logit_bull - prev_bull, ctx.logit_neut - prev_neut,
            ctx.logit_bear - prev_bear,
            f'prev={ctx.previous_signal}, age={ctx.signal_age}, flips={ctx.flip_count_5bar}',
        )
    
    def _stage_logit_guard(self, ctx: SignalContext) -> None:
        """Cap logit magnitude to prevent softmax saturation (Upgrade W).
        
        When multiple stages stack (stage adj + context rules + hysteresis),
        the logit spread can exceed reasonable bounds, causing P(class) > 0.95
        which produces false high confidence.
        
        Uses symmetric capping: max(|logit_i - logit_j|) <= max_spread.
        
        Zero-drift guarantee: when logit_guard.enabled=False or spread is
        within bounds, output is identical to previous versions.
        """
        cfg = self.config.get('logit_guard', {})
        if not cfg.get('enabled', True):
            return
        
        max_spread = cfg.get('max_spread', 4.0)
        logits = [ctx.logit_bull, ctx.logit_neut, ctx.logit_bear]
        spread = max(logits) - min(logits)
        
        if spread <= max_spread:
            return
        
        # Scale all logits toward mean to fit within max_spread
        scale = max_spread / spread
        mean_logit = sum(logits) / 3.0
        prev = (ctx.logit_bull, ctx.logit_neut, ctx.logit_bear)
        ctx.logit_bull = mean_logit + (ctx.logit_bull - mean_logit) * scale
        ctx.logit_neut = mean_logit + (ctx.logit_neut - mean_logit) * scale
        ctx.logit_bear = mean_logit + (ctx.logit_bear - mean_logit) * scale
        ctx.record(
            'LogitGuard',
            ctx.logit_bull - prev[0], ctx.logit_neut - prev[1],
            ctx.logit_bear - prev[2],
            f'spread={spread:.2f} > max={max_spread}, scale={scale:.3f}',
        )
    
    def _stage_softmax(self, ctx: SignalContext) -> None:
        """Softmax normalization."""
        ctx.p_bull, ctx.p_neut, ctx.p_bear = self._softmax(
            ctx.logit_bull, ctx.logit_neut, ctx.logit_bear
        )
    
    def _stage_derive_signal(self, ctx: SignalContext) -> None:
        """Derive signal string, strength, and confidence from probabilities."""
        signal, strength = self._probabilities_to_signal(
            ctx.p_bull, ctx.p_neut, ctx.p_bear,
            factor_agreement=ctx.factor_agreement,
        )
        
        # Add stage annotation if adjusted
        if ctx.stage_adjusted:
            if ctx.stage == 4 and signal in ("MUA MẠNH", "MUA"):
                signal = f"{signal} (Stage 4)"
            elif ctx.stage == 3 and signal in ("MUA MẠNH", "MUA"):
                signal = f"{signal} (Stage 3 Cảnh báo)"
            elif ctx.stage == 1 and signal in ("THEO DÕI MUA", "MUA"):
                signal = f"{signal} (Stage 1 Sớm)"
        
        ctx.signal = signal
        ctx.signal_strength = strength
        
        # Raw confidence = prob gap
        probs_sorted = sorted([ctx.p_bull, ctx.p_neut, ctx.p_bear], reverse=True)
        ctx.raw_confidence = probs_sorted[0] - probs_sorted[1]
    
    def _stage_calibrated_confidence(self, ctx: SignalContext) -> None:
        """Compute multi-dimensional calibrated confidence (Upgrade V)."""
        ctx.calibrated_confidence_value = self._compute_calibrated_confidence(
            ctx.raw_confidence, ctx,
        )
    
    def _stage_audit_summary(self, ctx: SignalContext) -> None:
        """Compute top contributors and logit breakdown for explainability."""
        ctx.top_contributors = self._compute_top_contributors(
            ctx.scores, ctx.effective_temp, ctx.effective_weights
        )
        ctx.logit_breakdown = {
            'final_bull': round(ctx.logit_bull, 4),
            'final_neut': round(ctx.logit_neut, 4),
            'final_bear': round(ctx.logit_bear, 4),
        }
    
    # =========================================================================
    # v5.0 Upgrade V: Calibrated Confidence
    # =========================================================================
    
    def _compute_calibrated_confidence(
        self,
        raw_confidence: float,
        ctx: SignalContext,
    ) -> float:
        """
        Compute multi-dimensional calibrated confidence score.
        
        Combines multiple signals of reliability:
        - prob_gap: Raw probability gap (existing metric)
        - factor_agreement: Cross-factor directional consensus
        - score_variance: Lower variance → higher confidence
        - hysteresis_stability: Signal age vs flip count balance
        
        Zero-drift guarantee: when calibrated_confidence.enabled=False,
        returns raw_confidence (identical to v4.0 behavior).
        
        Args:
            raw_confidence: Original max(p) - second_max(p) metric
            ctx: SignalContext with computed intermediates
            
        Returns:
            Calibrated confidence score (0.0-1.0)
        """
        cfg = self.calibrated_conf_cfg
        if not cfg.get('enabled', True):
            return raw_confidence
        
        weights = cfg.get('weights', {})
        w_prob = weights.get('prob_gap', 0.40)
        w_agree = weights.get('factor_agreement', 0.30)
        w_var = weights.get('score_variance', 0.15)
        w_stab = weights.get('hysteresis_stability', 0.15)
        
        # Component 1: Probability gap (already 0-1)
        c_prob = min(1.0, raw_confidence)
        
        # Component 2: Factor agreement (already 0-1)
        c_agree = ctx.factor_agreement
        
        # Component 3: Score variance (low = high confidence)
        score_values = list(ctx.scores.values())
        if score_values:
            mean_s = sum(score_values) / len(score_values)
            variance = sum((s - mean_s) ** 2 for s in score_values) / len(score_values)
        else:
            variance = 0.0
        var_scale = cfg.get('score_variance_scale', 400.0)
        c_var = 1.0 - min(1.0, variance / var_scale)
        
        # Component 4: Hysteresis stability
        # High signal_age + low flip_count → stable → high confidence
        if ctx.signal_age > 0:
            age_contrib = min(1.0, ctx.signal_age / 10.0)  # Saturates at 10
        else:
            age_contrib = 0.5  # Unknown/new → moderate
        flip_penalty = min(1.0, ctx.flip_count_5bar * 0.25)  # Each flip -25%
        c_stab = max(0.0, age_contrib * (1.0 - flip_penalty))
        
        calibrated = (
            w_prob * c_prob
            + w_agree * c_agree
            + w_var * c_var
            + w_stab * c_stab
        )
        # Clamp to [0, 1]
        return max(0.0, min(1.0, calibrated))
    
    # =========================================================================
    # v5.0 Upgrade U: Top Contributors
    # =========================================================================
    
    def _compute_top_contributors(
        self,
        scores: Dict[str, float],
        effective_temp: float,
        effective_weights: Optional[Dict[str, list]] = None,
    ) -> List[str]:
        """
        Identify top 3 factor contributors by absolute logit magnitude.
        
        Computes each factor's individual logit contribution and returns
        the factor names sorted by total |logit_bull + logit_bear| impact.
        
        v5.5: Uses effective_weights (multi-TF boosted) when available,
        so top contributors reflect the actual weights used in logit computation.
        
        Args:
            scores: Factor scores dict
            effective_temp: Temperature used for centering
            effective_weights: Optional boosted weights from Upgrade G
            
        Returns:
            List of top 3 factor names by absolute contribution
        """
        weights = effective_weights if effective_weights is not None else self.weights
        contributions = {}
        for factor, score in scores.items():
            if factor not in weights:
                continue
            centered = (score - 50.0) / effective_temp
            w = weights[factor]
            # Total absolute impact across bull + bear logits
            impact = abs(centered * w[0]) + abs(centered * w[2])
            contributions[factor] = impact
        
        sorted_factors = sorted(contributions, key=contributions.get, reverse=True)
        return sorted_factors[:3]
    
    # =========================================================================
    # v3.2 Upgrade O: Volatility Damping Factor
    # =========================================================================
    
    def _apply_volatility_damping(
        self,
        logit_bull: float, logit_neut: float, logit_bear: float,
        volatility_score: float,
    ) -> Tuple[float, float, float]:
        """
        Apply non-linear damping when volatility exceeds threshold.
        
        Uses a sigmoid ramp that activates when volatility_score drops
        below vol_threshold (low score = high actual volatility).
        
        Zero-drift guarantee: when volatility_score >= vol_threshold,
        adjustment is exactly 0. The system behaves identically to
        the pre-upgrade version for all normal-volatility scenarios.
        
        Args:
            logit_bull, logit_neut, logit_bear: Current logits
            volatility_score: Volatility factor score (0-100)
            
        Returns:
            Adjusted (logit_bull, logit_neut, logit_bear)
        """
        cfg = self.vol_damping_cfg
        if not cfg.get('enabled', True):
            return logit_bull, logit_neut, logit_bear
        
        vol_threshold = cfg.get('vol_threshold', 40.0)
        damping_input = vol_threshold - volatility_score
        
        # Zero-drift: no effect when volatility is normal or low
        if damping_input <= 0:
            return logit_bull, logit_neut, logit_bear
        
        # Sigmoid activation: smooth 0→1 ramp
        knee = cfg.get('knee_point', 15.0)
        steepness = cfg.get('steepness', 0.15)
        
        # Sigmoid: 1 / (1 + exp(-steepness * (input - knee)))
        x = steepness * (damping_input - knee)
        x = max(-500, min(500, x))  # overflow guard
        activation = 1.0 / (1.0 + math.exp(-x))
        
        # Apply damping to logits
        bull_damping = cfg.get('bull_damping', 0.20)
        neutral_push = cfg.get('neutral_push', 0.15)
        bear_push = cfg.get('bear_push', 0.10)
        
        logit_bull -= activation * bull_damping
        logit_neut += activation * neutral_push
        logit_bear += activation * bear_push
        
        return logit_bull, logit_neut, logit_bear
    
    # =========================================================================
    # v2.0 Upgrade A: PR Delta Propagation
    # =========================================================================
    
    def _apply_pr_delta(
        self,
        logit_bull: float, logit_neut: float, logit_bear: float,
        delta: float
    ) -> Tuple[float, float, float]:
        """
        Propagate penalty/reward delta into logit space.
        
        When the PR engine penalizes a stock (delta < 0), the classifier
        should shift away from bullish. When it rewards (delta > 0), shift
        toward bullish. This resolves the inconsistency where total_score
        reflects PR adjustments but sub-scores do not.
        
        Args:
            logit_bull, logit_neut, logit_bear: Current logits
            delta: total_score change from PR engine (can be negative)
            
        Returns:
            Adjusted (logit_bull, logit_neut, logit_bear)
        """
        cfg = self.pr_delta_cfg
        sensitivity = cfg.get('sensitivity', 0.12)
        bull_share = cfg.get('bull_share', 0.6)
        bear_share = cfg.get('bear_share', 0.6)
        neut_share = cfg.get('neut_share', 0.1)
        
        # Normalize delta: typical range is [-25, +25], scale to logit-friendly range
        pr_shift = (delta / 50.0) * sensitivity
        
        logit_bull += pr_shift * bull_share
        logit_bear -= pr_shift * bear_share   # Opposite direction
        logit_neut -= pr_shift * neut_share   # Small opposite effect
        
        return logit_bull, logit_neut, logit_bear
    
    # =========================================================================
    # v3.0 Upgrade L: Score Validity Guard
    # =========================================================================
    
    def _validate_and_sanitize_scores(
        self, scores: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Validate input scores, clamp to [0, 100], replace NaN/None with 50.
        
        Guards against corrupt upstream data that would otherwise produce
        silently wrong probabilities.
        
        Args:
            scores: Dict of {factor_name: score_value}
            
        Returns:
            Sanitized scores dict with all values in [0, 100]
        """
        sanitized = {}
        for name, score in scores.items():
            if score is None or (isinstance(score, float) and math.isnan(score)):
                _logger.warning(
                    "Invalid score for '%s': %s → using neutral 50.0", name, score
                )
                sanitized[name] = 50.0
            else:
                val = float(score)
                if val < 0.0 or val > 100.0:
                    _logger.warning(
                        "Score for '%s' out of range: %.2f → clamped to [0, 100]",
                        name, val,
                    )
                sanitized[name] = max(0.0, min(100.0, val))
        return sanitized
    
    # =========================================================================
    # v3.0 Upgrade J: Score Outlier Dampening
    # =========================================================================
    
    def _dampen_outlier_scores(
        self, scores: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Dampen extreme outlier scores toward the mean to prevent
        single-factor dominance in logit computation.
        
        Only affects scores that deviate more than `deviation_threshold`
        from the cross-factor mean. The excess beyond threshold is
        squashed by `dampening_factor`.
        
        Example: mean=55, score=90, threshold=25, factor=0.3
          deviation=35, excess=10, dampened_excess=7.0
          result = 55 + 25 + 7.0 = 87.0
        
        Args:
            scores: Dict of validated factor scores
            
        Returns:
            Dampened scores dict (original if disabled)
        """
        cfg = self.outlier_cfg
        if not cfg.get('enabled', True):
            return scores
        
        threshold = cfg.get('deviation_threshold', 25.0)
        factor = cfg.get('dampening_factor', 0.3)
        
        values = list(scores.values())
        if not values:
            return scores
        mean_s = sum(values) / len(values)
        
        dampened = {}
        for name, score in scores.items():
            deviation = score - mean_s
            abs_dev = abs(deviation)
            if abs_dev > threshold:
                excess = abs_dev - threshold
                dampened_dev = threshold + excess * (1.0 - factor)
                dampened[name] = mean_s + dampened_dev * (1.0 if deviation > 0 else -1.0)
            else:
                dampened[name] = score
        return dampened
    
    # =========================================================================
    # v3.0 Upgrade H: Factor Agreement
    # =========================================================================
    
    def _compute_factor_agreement(self, scores: Dict[str, float]) -> float:
        """
        Compute cross-factor directional agreement score (weight-proportional).
        
        v11.0 Upgrade H-v2: Weight-Proportional Voting.
        Replaces count-based voting where each factor had equal influence
        (1 vote each) with weight-proportional voting using logit weights
        from the weight matrix. This aligns agreement measurement with
        actual logit impact — a factor contributing 28% to logits (trend)
        now has 7× the voting power of a 4% factor (candlestick).
        
        v11.1 Fix: Direction-Aware Weight Selection.
        Previously used abs(w[0]) (bull weight) for all directions, which
        underestimated bearish factor importance for asymmetric factors:
        momentum_decay has w[0]=0.10 but w[2]=-0.14 (1.40× bear ratio).
        Now uses abs(w[0]) for bullish scores and abs(w[2]) for bearish
        scores, correctly reflecting each factor's actual logit contribution
        in the direction it's voting.
        
        Fixes the "shakeout signal loss" problem on Vietnam stock market:
        when core factors (trend, momentum, volume) agree on direction but
        minor noise factors (candlestick, mansfield_slope) dissent during
        T+2 shakeout, the old count-based system could artificially lower
        agreement and trigger false signal downgrades.
        
        Properties preserved:
        - volatility excluded (non-directional)
        - Neutral scores (within dead_zone) excluded from denominator
        - Returns 0.5 when all factors neutral
        - Degenerates to count-based when all weights are equal AND symmetric
        
        Used by:
        - _probabilities_to_signal: downgrades strength when agreement < 0.45
        - _compute_calibrated_confidence: 30% weight component
        
        Args:
            scores: Dict of factor scores (0-100)
            
        Returns:
            Agreement score 0.0-1.0 (1.0 = all directional factors agree)
        """
        cfg = self.agreement_cfg
        if not cfg.get('enabled', True):
            return 1.0  # Disabled → max agreement (no downgrade)
        
        dead_zone = cfg.get('directional_dead_zone', 5.0)
        
        # Accumulate directional weight by direction.
        # Each factor's vote is proportional to its logit weight magnitude.
        bull_weight = 0.0
        bear_weight = 0.0
        
        for name, score in scores.items():
            # Exclude volatility (non-directional risk metric).
            if name == 'volatility':
                continue
            # Require factor exists in weight matrix with valid structure.
            # Guards against optimizer YAML injecting scalar entries.
            if name not in self.weights:
                continue
            w = self.weights[name]
            if not isinstance(w, list) or len(w) < 1:
                continue
            
            # Direction-aware weight selection (v11.1 fix).
            # Asymmetric factors (momentum, momentum_decay, candlestick) have
            # |w[2]| > |w[0]| by design (Upgrade I bear ratios: 1.20×-1.40×).
            # Using abs(w[0]) for all directions underestimates bearish factor
            # influence — e.g., momentum_decay has w[0]=0.10 but w[2]=-0.14,
            # so its bearish impact is 40% larger than its bullish impact.
            # We use the weight channel that matches the score's direction
            # to accurately reflect each factor's actual logit contribution.
            if score > 50.0 + dead_zone:
                factor_weight = abs(w[0])  # Bullish score → bull channel weight
                bull_weight += factor_weight
            elif score < 50.0 - dead_zone:
                factor_weight = abs(w[2]) if len(w) >= 3 else abs(w[0])  # Bearish score → bear channel weight
                bear_weight += factor_weight
            # Neutral (within dead_zone): excluded — no dilution (Bug 2 fix preserved)
        
        total_directional = bull_weight + bear_weight
        if total_directional < 1e-9:
            return 0.5  # All neutral → moderate agreement
        
        # Agreement = dominant direction's weight share of total directional weight
        majority_weight = max(bull_weight, bear_weight)
        return majority_weight / total_directional
    
    # =========================================================================
    # v3.0 Upgrade G: Multi-Timeframe Weighting
    # =========================================================================
    
    def _apply_multi_timeframe_boost(
        self, scores: Dict[str, float]
    ) -> Optional[Dict[str, list]]:
        """
        Detect fast/slow factor divergence and return boosted weights.
        
        When fast factors (momentum, candlestick, momentum_decay) diverge
        strongly from slow factors (trend, mansfield_rs), fast factors
        get a weight boost to capture early reversals.
        
        Args:
            scores: Dict of factor scores
            
        Returns:
            Modified weights dict if divergence detected, else None
            (None signals _scores_to_logits to use default self.weights)
        """
        cfg = self.multi_tf_cfg
        if not cfg.get('enabled', True):
            return None
        
        fast_names = cfg.get('fast_factors', ['momentum', 'momentum_decay', 'candlestick'])
        slow_names = cfg.get('slow_factors', ['trend', 'mansfield_rs'])
        threshold = cfg.get('divergence_threshold', 12.0)
        boost = cfg.get('divergence_boost', 0.15)
        
        # Compute averages
        fast_vals = [scores[f] for f in fast_names if f in scores]
        slow_vals = [scores[f] for f in slow_names if f in scores]
        
        if not fast_vals or not slow_vals:
            return None
        
        fast_avg = sum(fast_vals) / len(fast_vals)
        slow_avg = sum(slow_vals) / len(slow_vals)
        divergence = abs(fast_avg - slow_avg)
        
        if divergence < threshold:
            return None
        
        # Build boosted weights: copy original, scale fast factor weights.
        # Compensate slow factor weights downward so total |w[0]|+|w[1]|+|w[2]|
        # sum stays invariant — prevents implicit temperature reduction.
        # All 3 channels (bull, neut, bear) are scaled to maintain symmetric
        # renormalization; leaving w[1] unscaled would cause neutral class
        # to drift independently in reversal zones.
        boosted = {}
        scale = 1.0 + boost * min(1.0, (divergence - threshold) / threshold)

        # Compute weight sums for renormalization.
        # Guard: self.weights may contain scalar float entries (e.g. 'total_bull')
        # from optimizer YAML — skip non-list entries.
        sum_before = sum(
            abs(w[0]) + abs(w[1]) + abs(w[2]) for w in self.weights.values()
            if isinstance(w, list) and len(w) >= 3
        )
        sum_fast_before = sum(
            abs(self.weights[f][0]) + abs(self.weights[f][1]) + abs(self.weights[f][2])
            for f in fast_names
            if f in self.weights and isinstance(self.weights[f], list)
        )
        sum_fast_after = sum_fast_before * scale
        sum_slow_before = sum_before - sum_fast_before
        # Target: sum_slow_after + sum_fast_after = sum_before
        slow_scale = (
            (sum_before - sum_fast_after) / sum_slow_before
            if sum_slow_before > 0 else 1.0
        )

        for factor, w in self.weights.items():
            if not isinstance(w, list) or len(w) < 3:
                boosted[factor] = w  # Pass through scalar entries unchanged
            elif factor in fast_names:
                boosted[factor] = [w[0] * scale, w[1] * scale, w[2] * scale]
            else:
                boosted[factor] = [w[0] * slow_scale, w[1] * slow_scale, w[2] * slow_scale]
        return boosted
    
    # =========================================================================
    # v3.0 Upgrade N: Stage 2 Sub-Classification
    # =========================================================================
    
    def _apply_stage2_sub(
        self,
        logit_bull: float, logit_neut: float, logit_bear: float,
        momentum_decay_score: float,
        stage_confirmed: bool,
    ) -> Tuple[float, float, float, bool]:
        """
        Sub-classify Stage 2 based on momentum trajectory.
        
        Stage 2 (advancing) is not monolithic:
        - Early/accelerating Stage 2: momentum_decay high → slight bullish push
        - Late/decelerating Stage 2: momentum_decay low → warning shift to neutral
        
        Args:
            logit_bull, logit_neut, logit_bear: Current logits
            momentum_decay_score: Momentum trajectory (0-100)
            stage_confirmed: Whether stage is confirmed
            
        Returns:
            (logit_bull, logit_neut, logit_bear, stage_adjusted)
        """
        cfg = self.stage2_sub_cfg
        if not cfg.get('enabled', True) or not stage_confirmed:
            return logit_bull, logit_neut, logit_bear, False
        
        accel_thresh = cfg.get('accel_threshold', 65)
        decel_thresh = cfg.get('decel_threshold', 35)
        
        if momentum_decay_score > accel_thresh:
            logit_bull += cfg.get('accel_bull_push', 0.05)
            return logit_bull, logit_neut, logit_bear, True
        elif momentum_decay_score < decel_thresh:
            logit_bull += cfg.get('decel_bull_reduce', -0.08)
            logit_neut += cfg.get('decel_neut_push', 0.05)
            return logit_bull, logit_neut, logit_bear, True
        
        return logit_bull, logit_neut, logit_bear, False
    
    # =========================================================================
    # v2.0 Upgrade B / v3.0 Upgrade M / v3.5 Upgrade Q: Adaptive Temperature
    # =========================================================================
    
    def _get_effective_temperature(
        self, scores: Dict[str, float], stage: int = 0,
        stage_confirmed: bool = False,
    ) -> float:
        """
        Compute adaptive temperature based on score distribution and stage.
        
        v3.0 Upgrade M: Uses smooth linear interpolation instead of
        piecewise step function for more stable temperature transitions.
        
        v3.5 Upgrade Q: Reversal-Aware Temperature.
        Fixes the Temperature Paradox: when high variance comes from
        fast/slow factor DIVERGENCE (reversal zone), the system was
        incorrectly lowering temperature (becoming more decisive).
        Now detects reversal zones and OVERRIDES the variance-based
        adjustment with a positive temp_adj (softer/more uncertain),
        allowing bear signals to break through trend inertia.
        
        Args:
            scores: Dict of factor scores (0-100)
            stage: Weinstein stage (0-4)
            stage_confirmed: Whether stage is confirmed
            
        Returns:
            Effective temperature for softmax
        """
        cfg = self.adaptive_temp_cfg
        if not cfg.get('enabled', True):
            return self.temperature
        
        base_temp = self.temperature
        min_temp = cfg.get('min_temp', 4.0)
        max_temp = cfg.get('max_temp', 16.0)
        
        # Calculate variance of scores
        score_values = list(scores.values())
        mean_score = sum(score_values) / len(score_values)
        variance = sum((s - mean_score) ** 2 for s in score_values) / len(score_values)
        
        # v3.0 Upgrade M: Smooth linear interpolation instead of steps
        low_var = cfg.get('low_variance_threshold', 50)
        high_var = cfg.get('high_variance_threshold', 200)
        low_var_adj = cfg.get('low_variance_adj', 3.0)
        high_var_adj = cfg.get('high_variance_adj', -2.0)
        
        if variance <= low_var:
            temp_adj = low_var_adj
        elif variance >= high_var:
            temp_adj = high_var_adj
        else:
            # Smooth interpolation: low_var → high_var maps to low_var_adj → high_var_adj
            ratio = (variance - low_var) / (high_var - low_var)
            temp_adj = low_var_adj + ratio * (high_var_adj - low_var_adj)
        
        # v3.5 Upgrade Q: Detect reversal zone via fast/slow divergence.
        # When high variance is caused by fast factors (momentum, candlestick,
        # decay) diverging from slow factors (trend, mansfield_rs), the
        # variance-based temp reduction is WRONG — it makes the system more
        # decisive when it should be uncertain. Override with positive temp_adj.
        rev_cfg = cfg.get('reversal_zone', {})
        if rev_cfg.get('enabled', True):
            fast_names = rev_cfg.get('fast_factors',
                                    ['momentum', 'momentum_decay', 'candlestick'])
            slow_names = rev_cfg.get('slow_factors', ['trend', 'mansfield_rs'])
            
            fast_vals = [scores[f] for f in fast_names if f in scores]
            slow_vals = [scores[f] for f in slow_names if f in scores]
            
            if fast_vals and slow_vals:
                fast_avg = sum(fast_vals) / len(fast_vals)
                slow_avg = sum(slow_vals) / len(slow_vals)
                divergence = abs(fast_avg - slow_avg)
                div_threshold = rev_cfg.get('divergence_threshold', 15.0)
                
                if divergence >= div_threshold:
                    # IN REVERSAL ZONE: override variance-based adjustment.
                    # Scale override strength by how far divergence exceeds
                    # threshold, capped at 1.0 for smooth ramp-in.
                    override_strength = min(
                        1.0, (divergence - div_threshold) / div_threshold
                    )
                    override_adj = rev_cfg.get('temp_override_adj', 3.0)
                    # Blend: interpolate from current temp_adj toward override_adj
                    temp_adj = temp_adj + override_strength * (
                        override_adj - temp_adj
                    )
        
        # Trending stages (2=advancing, 4=declining) get slightly sharper temperature
        trending_adj = cfg.get('trending_stage_adj', -1.0)
        if stage in (2, 4) and stage_confirmed:
            temp_adj += trending_adj
        # v11.0: Unconfirmed Stage 4 also gets partial trending sharpness
        # via gravity loophole fix — prevents softmax from being too soft
        # during critical breakdown transitions
        elif stage == 4 and not stage_confirmed:
            gl_cfg = self.gravity_loophole_cfg
            if gl_cfg.get('enabled', True):
                ratio_scale = gl_cfg.get('temp_ratio_scale', 0.5)
                temp_adj += trending_adj * ratio_scale
        
        effective = max(min_temp, min(max_temp, base_temp + temp_adj))
        return effective
    
    # =========================================================================
    # v2.0 Upgrade D: Extended Context Rules
    # =========================================================================
    
    def _apply_context_adjustments(
        self,
        logit_bull: float, logit_neut: float, logit_bear: float,
        indicators: Dict,
        trend_score: float = 50.0,
        momentum_decay_score: float = 50.0,
        volume_score: float = 50.0,
        candlestick_score: float = 50.0,
        entry_zone_score: float = 50.0,
    ) -> Tuple[float, float, float]:
        """
        Apply all context-based logit adjustments (original + extended).
        
        Original rules:
        - Super momentum: RSI > 70 + ADX >= 25 + bullish MSB
          (v6.0: Stage guard + RSI tier system)
        - Oversold divergence: RSI < 25 + bullish divergence
        
        Extended rules (v2.0):
        - Trend-momentum divergence: trend high + momentum decaying
        - Volume climax warning: volume spike + bearish candlestick
        - Stage transition signals: 2→3, 1→2
        
        Market structure rules (v3.0):
        - D4: Price Extension FOMO Warning: z_poc extended + no bullish structure
        - D5: Structure-Volume Confluence: bullish MSB + confirmed liquidity sweep
        
        v6.0 rules:
        - D9: RSI Extreme + Entry Zone Composite
        - D10: Distribution Stall Pattern
        """
        rsi = indicators.get('rsi', 50) or 50
        adx = indicators.get('adx', 0) or 0
        msb_type = indicators.get('msb_type', 'NONE')
        
        # === ORIGINAL: Super momentum (v6.0: Stage Guard + RSI Tier) ===
        cfg_sm = self.context_cfg['super_momentum']
        if (rsi > cfg_sm['rsi_min'] and adx >= cfg_sm['adx_min'] and 
            msb_type == 'BULLISH'):
            # v6.0 Stage Guard: block at Stage 3/4 (topping/declining)
            current_stage = indicators.get('stage', 0) or 0
            blocked_stages = cfg_sm.get('blocked_stages', [3, 4])
            if current_stage not in blocked_stages:
                rsi_extreme = cfg_sm.get('rsi_extreme', 80)
                if rsi > rsi_extreme:
                    # RSI Extreme tier: halved effect, only if entry is decent
                    entry_min = cfg_sm.get('entry_zone_min', 50)
                    entry = indicators.get('entry_zone_score', entry_zone_score) or entry_zone_score
                    if entry >= entry_min:
                        scale = cfg_sm.get('extreme_scale', 0.5)
                        logit_bull += cfg_sm['bullish_push'] * scale
                        logit_bear += cfg_sm['bearish_reduce'] * scale
                    # else: RSI extreme + poor entry → skip entirely
                else:
                    # RSI 70-80 + healthy structure: full effect
                    logit_bull += cfg_sm['bullish_push']
                    logit_bear += cfg_sm['bearish_reduce']
        
        # === ORIGINAL: Oversold divergence (v6.1: Stage Guard) ===
        cfg_od = self.context_cfg['oversold_divergence']
        rsi_divergence = indicators.get('rsi_divergence', 'NONE') or 'NONE'
        if rsi < cfg_od['rsi_max'] and rsi_divergence == 'BULLISH_DIVERGENCE':
            blocked_stages_od = cfg_od.get('blocked_stages', [3, 4])
            current_stage_od = indicators.get('stage', 0) or 0
            if current_stage_od not in blocked_stages_od:
                logit_bull += cfg_od['bullish_push']
                logit_bear += cfg_od.get('bearish_reduce', 0.0)
        
        # === UPGRADE D1: Trend-Momentum Divergence ===
        # Trend score high but momentum decaying → warning signal
        cfg_tmd = self.context_cfg.get('trend_momentum_divergence', {})
        if cfg_tmd:
            if (trend_score > cfg_tmd.get('trend_min', 65) and 
                momentum_decay_score < cfg_tmd.get('decay_max', 35)):
                logit_bull += cfg_tmd.get('bullish_reduce', -0.10)
                logit_neut += cfg_tmd.get('neutral_push', 0.08)
        
        # === UPGRADE D2: Volume Climax Warning ===
        # Volume spike + bearish candlestick pattern → exhaustion signal
        cfg_vcw = self.context_cfg.get('volume_climax_warning', {})
        if cfg_vcw:
            if (volume_score > cfg_vcw.get('volume_score_min', 70) and
                candlestick_score < cfg_vcw.get('candle_score_max', 35)):
                logit_bear += cfg_vcw.get('bearish_push', 0.08)
        
        # === UPGRADE D3: Stage Transition Signals ===
        cfg_st = self.context_cfg.get('stage_transition', {})
        if cfg_st:
            transition = indicators.get('stage_transition_signal', '') or ''
            if transition in ('STAGE_3_WARNING', 'STAGE_3_APPROACHING') and '2_to_3' in cfg_st:
                st_cfg = cfg_st['2_to_3']
                logit_bull += st_cfg.get('bullish_reduce', -0.12)
                logit_neut += st_cfg.get('neutral_push', 0.10)
            elif transition in ('STAGE_2_EMERGING', 'STAGE_2_POTENTIAL') and '1_to_2' in cfg_st:
                st_cfg = cfg_st['1_to_2']
                logit_bull += st_cfg.get('bullish_push', 0.08)
                logit_bear += st_cfg.get('bearish_reduce', -0.05)
        
        # === UPGRADE D4: Price Extension FOMO Warning ===
        # When price is extended above POC (high Z-score) without bullish
        # structure confirmation → dampen bullish signal to prevent FOMO entries
        cfg_pew = self.context_cfg.get('price_extension_warning', {})
        if cfg_pew:
            z_poc = indicators.get('z_score_poc', 0) or 0
            struct_bias = indicators.get('structure_bias', 'NEUTRAL')
            if z_poc > cfg_pew.get('z_threshold', 2.0) and struct_bias != 'BULLISH':
                logit_bull += cfg_pew.get('bullish_reduce', -0.12)
                logit_neut += cfg_pew.get('neutral_push', 0.08)
        
        # === UPGRADE D5: Structure-Volume Confluence ===
        # When bullish Market Structure Break + confirmed liquidity sweep
        # (stop hunt low recovered) → smart money confirmed reversal
        cfg_svc = self.context_cfg.get('structure_volume_confluence', {})
        if cfg_svc:
            sweep_confirmed = indicators.get('sweep_confirmed', False)
            sweep_type = indicators.get('sweep_type', 'NONE')
            if (msb_type == 'BULLISH' and sweep_confirmed
                    and sweep_type == 'STOP_HUNT_LOW'):
                logit_bull += cfg_svc.get('bullish_push', 0.10)
                logit_bear += cfg_svc.get('bearish_reduce', -0.05)
        
        # === UPGRADE D6: Extreme Candle Warning ===
        # When intraday range is extreme (spread_ratio > 3× average) AND price
        # moved significantly, override logits to reflect the amplitude signal.
        # This catches cases where TA-Lib detects no pattern but the candle
        # is an extreme reversal (e.g., High=Ceiling, Close=Low=Floor on HOSE).
        cfg_ecw = self.context_cfg.get('extreme_candle_warning', {})
        if cfg_ecw:
            spread_ratio = indicators.get('spread_ratio', 1.0) or 1.0
            # Use price_change from indicators if available, fallback to close-based calc
            price_change_pct = indicators.get('price_change_pct', 0) or 0
            
            sr_min = cfg_ecw.get('spread_ratio_min', 3.0)
            pc_thresh = cfg_ecw.get('price_change_threshold', 5.0)
            
            if spread_ratio >= sr_min:
                if price_change_pct <= -pc_thresh:
                    # Extreme down candle → dampen bullish, boost bearish
                    logit_bull += cfg_ecw.get('bearish_bull_reduce', -0.15)
                    logit_bear += cfg_ecw.get('bearish_bear_push', 0.10)
                elif price_change_pct >= pc_thresh:
                    # Extreme up candle → boost bullish, dampen bearish
                    logit_bull += cfg_ecw.get('bullish_bull_push', 0.10)
                    logit_bear += cfg_ecw.get('bullish_bear_reduce', -0.08)
        
        # === UPGRADE D7: RS Momentum Confluence (v5.5 Upgrade Y) ===
        # When RS level and RS slope agree → signal confirmation
        # When they diverge → warning (RS strength but decaying, or vice versa)
        cfg_rsc = self.context_cfg.get('rs_momentum_confluence', {})
        if cfg_rsc.get('enabled', False):
            # RS scores passed through indicators dict by pipeline
            rs_score = indicators.get('mansfield_rs_norm', 50.0)
            slope_score = indicators.get('mansfield_slope_norm', 50.0)
            
            rs_high = cfg_rsc.get('rs_high', 60.0)
            rs_low = cfg_rsc.get('rs_low', 40.0)
            slope_high = cfg_rsc.get('slope_high', 60.0)
            slope_low = cfg_rsc.get('slope_low', 40.0)
            
            if rs_score > rs_high and slope_score > slope_high:
                logit_bull += cfg_rsc.get('confluence_bull_push', 0.06)
            elif rs_score < rs_low and slope_score < slope_low:
                logit_bear += cfg_rsc.get('confluence_bear_push', 0.06)
            elif rs_score > rs_high and slope_score < slope_low:
                # RS strong but decaying — divergence warning
                logit_neut += cfg_rsc.get('divergence_neut_push', 0.05)
                logit_bull += cfg_rsc.get('divergence_bull_reduce', -0.05)
            elif rs_score < rs_low and slope_score > slope_high:
                # RS weak but improving — recovery signal
                logit_bull += cfg_rsc.get('recovery_bull_push', 0.04)
                logit_bear += cfg_rsc.get('recovery_bear_reduce', -0.03)
        
        # === UPGRADE D8: Volume Dry-Up Warning (v5.5 Upgrade Z) ===
        # Low volume in Stage 2 = distribution risk, reduce bullish conviction
        cfg_vdw = self.context_cfg.get('volume_dryup_warning', {})
        if cfg_vdw.get('enabled', False):
            if indicators.get('stage', 0) == 2:
                vol_thresh = cfg_vdw.get('volume_threshold', 35.0)
                if volume_score < vol_thresh:
                    # Attenuate effect when stage is unconfirmed (detection lag)
                    scale = 1.0 if indicators.get('stage_confirmed', False) else cfg_vdw.get('unconfirmed_scale', 0.6)
                    logit_neut += cfg_vdw.get('neut_push', 0.06) * scale
                    logit_bull += cfg_vdw.get('bull_reduce', -0.04) * scale
        
        # === UPGRADE D9: RSI Extreme + Entry Zone Composite (v6.0) ===
        # RSI >80 (exhaustion) + poor entry_zone (<35, too extended)
        # = stock overextended, dampen bullish. Distinct from super_momentum.
        cfg_d9 = self.context_cfg.get('rsi_extreme_entry_zone', {})
        if cfg_d9.get('enabled', False):
            d9_rsi_extreme = cfg_d9.get('rsi_extreme', 80)
            d9_entry_max = cfg_d9.get('entry_zone_max', 35)
            if rsi > d9_rsi_extreme and entry_zone_score < d9_entry_max:
                logit_bull += cfg_d9.get('bull_reduce', -0.18)
                logit_neut += cfg_d9.get('neut_push', 0.10)
        
        # === UPGRADE D10: Distribution Stall Pattern (v6.0) ===
        # Strong trend + momentum NOT accelerating (stall zone 35-50)
        # + declining volume = early distribution pattern.
        # Boundary with D1: D1 fires at decay<35, D10 fires [35-50].
        cfg_d10 = self.context_cfg.get('distribution_stall', {})
        if cfg_d10.get('enabled', False):
            d10_trend_min = cfg_d10.get('trend_min', 65)
            d10_decay_min = cfg_d10.get('decay_stall_min', 35)
            d10_decay_max = cfg_d10.get('decay_stall_max', 50)
            d10_vol_max = cfg_d10.get('volume_weak_max', 40)
            if (trend_score > d10_trend_min
                    and d10_decay_min <= momentum_decay_score <= d10_decay_max
                    and volume_score < d10_vol_max):
                logit_bull += cfg_d10.get('bull_reduce', -0.08)
                logit_neut += cfg_d10.get('neut_push', 0.06)
        
        return logit_bull, logit_neut, logit_bear
    
    # =========================================================================
    # v3.4 Upgrade P: Reversal Pressure Computation
    # =========================================================================
    
    def _compute_reversal_pressure(
        self,
        logit_bull: float, logit_bear: float,
        previous_signal: str,
    ) -> float:
        """
        Compute reversal pressure: how strongly current logits oppose
        the previous signal direction.
        
        Returns 0.0 when logits agree with previous direction (no conflict),
        ramps toward 1.0 when logits strongly oppose (strong reversal evidence).
        Uses sigmoid interpolation between onset and saturation thresholds.
        
        Zero-drift guarantee: when previous signal is NEUTRAL or logits
        are in the same direction, pressure = 0.0 → no hysteresis change.
        
        Args:
            logit_bull: Current bullish logit (before hysteresis)
            logit_bear: Current bearish logit (before hysteresis)
            previous_signal: Previous signal string
            
        Returns:
            reversal_pressure: 0.0 (no conflict) to 1.0 (strong reversal)
        """
        rev_cfg = self.hysteresis_cfg.get('reversal_aware', {})
        if not rev_cfg.get('enabled', True):
            return 0.0
        
        # Logit gap: positive = bullish dominance, negative = bearish dominance
        logit_gap = logit_bull - logit_bear
        
        # Determine raw pressure based on conflict with previous direction
        if any(kw in previous_signal for kw in ('MUA MẠNH', 'MUA', 'THEO DÕI MUA')):
            # Previous was BULLISH → pressure when logits are bearish (gap < 0)
            raw_pressure = max(0.0, -logit_gap)
        elif any(kw in previous_signal for kw in ('BÁN MẠNH', 'BÁN', 'THEO DÕI BÁN')):
            # Previous was BEARISH → pressure when logits are bullish (gap > 0)
            raw_pressure = max(0.0, logit_gap)
        else:
            # Previous was NEUTRAL → no directional conflict
            return 0.0
        
        if raw_pressure <= 0.0:
            return 0.0
        
        # Sigmoid ramp: onset → saturation maps to 0 → 1
        onset = rev_cfg.get('onset_threshold', 0.05)
        saturation = rev_cfg.get('saturation_threshold', 0.25)
        
        if saturation <= onset:
            # Guard: degenerate config → binary step at onset
            return 1.0 if raw_pressure >= onset else 0.0
        
        if raw_pressure <= onset:
            return 0.0
        
        # Normalize to [0, 1] range then apply sigmoid for smooth transition
        normalized = (raw_pressure - onset) / (saturation - onset)
        # Smooth sigmoid: 3x² - 2x³ (Hermite interpolation, C1 continuous)
        normalized = min(1.0, normalized)
        pressure = normalized * normalized * (3.0 - 2.0 * normalized)
        
        return pressure
    
    # =========================================================================
    # v3.0 Upgrade K / v3.4 Upgrade P / v3.6 Fix: Reversal-Aware Signal Hysteresis
    # =========================================================================
    
    def _apply_hysteresis(
        self,
        logit_bull: float, logit_neut: float, logit_bear: float,
        previous_signal: str,
        signal_age: int = 0,
        flip_count_5bar: int = 0,
    ) -> Tuple[float, float, float]:
        """
        Apply reversal-aware signal inertia to prevent whipsaw flip-flops.
        
        v3.0 Upgrade K enhancements:
        - Age factor: older signals have stronger inertia (up to age_factor_max×)
        - Whipsaw penalty: frequent flips increase inertia strength
        
        v3.4 Upgrade P enhancement:
        - Reversal pressure: when logits strongly oppose previous signal
          direction, scale down hysteresis to allow faster reversal response.
          Uses sigmoid ramp for smooth transition.
        
        v3.6 Fix: Hysteresis lock after whipsaw
        - Input consistency guard: caps flip_count when signal_age is high
          (they cannot both be large simultaneously per compute_hysteresis_features)
        - Whipsaw-reversal decay coupling: reversal pressure also decays
          the whipsaw factor, breaking the paradox where real reversals
          increase anti-reversal inertia
        - Faster reversal pressure ramp: onset 0.05→0.02, saturation 0.25→0.15
        - Lower min_scale: 0.10→0.05 for stronger reversal override
        
        Backward compatible:
        - signal_age=0, flip_count_5bar=0 → v2.0 behavior
        - reversal_aware.enabled=False → v3.0 behavior
        
        Args:
            logit_bull, logit_neut, logit_bear: Current logits
            previous_signal: Previous signal string (e.g. "MUA", "BÁN MẠNH")
            signal_age: Bars since last signal direction change (0 = unknown)
            flip_count_5bar: Number of signal direction flips in last 5 bars
            
        Returns:
            Adjusted (logit_bull, logit_neut, logit_bear)
        """
        base_strength = self.hysteresis_cfg.get('strength', 0.08)
        
        # v3.6 Fix D (revised): Input consistency guard.
        # In a 5-bar window, if the last signal_age bars have the same
        # direction, at most (5 - signal_age) transitions can occur.
        # Cap flip_count_5bar to this theoretical maximum.
        if signal_age >= 1:
            max_flips = max(1, 5 - signal_age)  # Floor at 1 to be conservative
            if flip_count_5bar > max_flips:
                flip_count_5bar = max_flips
        
        # v3.0 Upgrade K: Age-dependent inertia
        age_rate = self.hysteresis_cfg.get('age_factor_rate', 0.1)
        age_max = self.hysteresis_cfg.get('age_factor_max', 2.0)
        age_factor = min(age_max, 1.0 + signal_age * age_rate)
        
        # v3.0 Upgrade K: Whipsaw detection — more flips = stronger inertia
        whipsaw_penalty = self.hysteresis_cfg.get('whipsaw_penalty', 0.3)
        whipsaw_factor_max = self.hysteresis_cfg.get('whipsaw_factor_max', 2.0)
        whipsaw_factor = min(whipsaw_factor_max, 1.0 + flip_count_5bar * whipsaw_penalty)
        
        effective_strength = base_strength * age_factor * whipsaw_factor
        
        # Hard cap to prevent hysteresis from dominating other logit adjustments
        strength_max = self.hysteresis_cfg.get('effective_strength_max', 0.30)
        effective_strength = min(strength_max, effective_strength)
        
        # v3.4 Upgrade P + v3.6 Fix B: Reversal-aware scaling
        # When logits strongly oppose previous signal, reduce hysteresis.
        # v3.6: Also decay whipsaw_factor contribution to break the paradox
        # where real reversals trigger high flip_count → strong anti-reversal inertia.
        reversal_pressure = self._compute_reversal_pressure(
            logit_bull, logit_bear, previous_signal
        )
        if reversal_pressure > 0.0:
            rev_cfg = self.hysteresis_cfg.get('reversal_aware', {})
            min_scale = rev_cfg.get('min_scale', 0.05)
            reversal_scale = max(min_scale, 1.0 - reversal_pressure)
            
            # v3.6 Fix B: Whipsaw-reversal decay coupling.
            # When reversal pressure is high, the whipsaw penalty should
            # NOT resist the reversal — decay whipsaw contribution.
            whipsaw_decay_rate = rev_cfg.get('whipsaw_decay_rate', 0.5)
            if whipsaw_factor > 1.0 and reversal_pressure > 0.0:
                # Decay the excess whipsaw factor (above baseline 1.0)
                whipsaw_excess = whipsaw_factor - 1.0
                decayed_excess = whipsaw_excess * (1.0 - reversal_pressure * whipsaw_decay_rate)
                decayed_whipsaw = 1.0 + max(0.0, decayed_excess)
                # Recompute effective_strength with decayed whipsaw
                effective_strength = base_strength * age_factor * decayed_whipsaw
                effective_strength = min(strength_max, effective_strength)
            
            effective_strength *= reversal_scale
        
        if any(kw in previous_signal for kw in ('MUA MẠNH', 'MUA', 'THEO DÕI MUA')):
            logit_bull += effective_strength
        elif any(kw in previous_signal for kw in ('BÁN MẠNH', 'BÁN', 'THEO DÕI BÁN')):
            logit_bear += effective_strength
        elif 'TRUNG LẬP' in previous_signal:
            logit_neut += effective_strength
        
        return logit_bull, logit_neut, logit_bear
    
    # =========================================================================
    # Core Methods (updated)
    # =========================================================================
    
    def _scores_to_logits(
        self, scores: Dict[str, float],
        effective_temp: Optional[float] = None,
        effective_weights: Optional[Dict[str, list]] = None,
    ) -> Tuple[float, float, float]:
        """
        Convert factor scores to 3-class logits via weighted sum.
        
        Each score is centered at 50 and scaled by temperature, then
        multiplied by per-class weights and summed.
        
        v3.0: Accepts optional effective_weights from multi-timeframe boost.
        
        Args:
            scores: Dict of {factor_name: score_value (0-100)}
            effective_temp: Temperature to use (Upgrade B/M). If None, uses self.temperature.
            effective_weights: Optional boosted weights from Upgrade G. If None, uses self.weights.
            
        Returns:
            Tuple of (logit_bullish, logit_neutral, logit_bearish)
        """
        temp = effective_temp if effective_temp is not None else self.temperature
        weights = effective_weights if effective_weights is not None else self.weights
        
        logit_bull = 0.0
        logit_neut = 0.0
        logit_bear = 0.0
        
        for factor, score in scores.items():
            if factor not in weights:
                continue
            
            # Center at 50, scale by temperature
            centered = (score - 50.0) / temp
            
            w = weights[factor]
            logit_bull += centered * w[0]
            logit_neut += centered * w[1]
            logit_bear += centered * w[2]
        
        return logit_bull, logit_neut, logit_bear
    
    def _softmax(
        self, logit_bull: float, logit_neut: float, logit_bear: float
    ) -> Tuple[float, float, float]:
        """
        Numerically stable softmax over 3 logits.
        
        Subtracts max logit before exponentiation to prevent overflow.
        
        Returns:
            Tuple of (p_bullish, p_neutral, p_bearish) summing to 1.0
        """
        max_logit = max(logit_bull, logit_neut, logit_bear)
        
        # Subtract max for numerical stability
        exp_bull = math.exp(logit_bull - max_logit)
        exp_neut = math.exp(logit_neut - max_logit)
        exp_bear = math.exp(logit_bear - max_logit)
        
        total = exp_bull + exp_neut + exp_bear
        
        return (
            exp_bull / total,
            exp_neut / total,
            exp_bear / total,
        )
    
    def _probabilities_to_signal(
        self, p_bull: float, p_neut: float, p_bear: float,
        factor_agreement: float = 1.0,
    ) -> Tuple[str, str]:
        """
        Convert probability distribution to Vietnamese signal string.
        
        v3.0 Upgrade H: Factor agreement gating — when factors disagree
        (low agreement), STRONG is downgraded to MODERATE, MODERATE to WEAK.
        
        Signal assignment logic:
        - P(BULLISH) dominant → MUA MẠNH / MUA / THEO DÕI MUA
        - P(BEARISH) dominant → BÁN MẠNH / BÁN / THEO DÕI BÁN
        - Otherwise → TRUNG LẬP
        
        Confidence thresholds determine strength:
        - "STRONG": max(p) >= 0.70 and gap >= 0.25
        - "MODERATE": max(p) >= 0.50
        - "WEAK": everything else
        
        Args:
            p_bull, p_neut, p_bear: Class probabilities
            factor_agreement: 0.0-1.0 factor agreement score (Upgrade H)
            
        Returns:
            Tuple of (signal_string, strength_string)
        """
        # Find dominant class
        probs = {'BULLISH': p_bull, 'NEUTRAL': p_neut, 'BEARISH': p_bear}
        dominant = max(probs, key=probs.get)
        max_p = probs[dominant]
        
        # Confidence = gap between top-1 and top-2
        sorted_probs = sorted(probs.values(), reverse=True)
        gap = sorted_probs[0] - sorted_probs[1]
        
        # Load thresholds from config
        t_strong = self.signal_thresholds['strong']
        t_mod = self.signal_thresholds['moderate']
        t_weak = self.signal_thresholds['weak']
        
        # v3.0 Upgrade H: Low agreement → downgrade strength by one level
        low_agreement = (
            self.agreement_cfg.get('enabled', True)
            and factor_agreement < self.agreement_cfg.get('low_agreement_threshold', 0.45)
        )
        
        if dominant == 'BULLISH':
            if max_p >= t_strong['p_min'] and gap >= t_strong['gap_min']:
                if low_agreement:
                    return "MUA", "MODERATE"  # Downgrade: STRONG → MODERATE
                return "MUA MẠNH", "STRONG"
            elif max_p >= t_mod['p_min'] and gap >= t_mod['gap_min']:
                if low_agreement:
                    return "THEO DÕI MUA", "WEAK"  # Downgrade: MODERATE → WEAK
                return "MUA", "MODERATE"
            elif max_p >= t_weak['p_min']:
                return "THEO DÕI MUA", "WEAK"
            else:
                return "TRUNG LẬP", "WEAK"
        
        elif dominant == 'BEARISH':
            if max_p >= t_strong['p_min'] and gap >= t_strong['gap_min']:
                if low_agreement:
                    return "BÁN", "MODERATE"  # Downgrade: STRONG → MODERATE
                return "BÁN MẠNH", "STRONG"
            elif max_p >= t_mod['p_min'] and gap >= t_mod['gap_min']:
                if low_agreement:
                    return "THEO DÕI BÁN", "WEAK"  # Downgrade: MODERATE → WEAK
                return "BÁN", "MODERATE"
            elif max_p >= t_weak['p_min']:
                return "THEO DÕI BÁN", "WEAK"
            else:
                return "TRUNG LẬP", "WEAK"
        
        else:  # NEUTRAL dominant
            if p_bull > p_bear and p_bull >= t_weak['p_min']:
                return "THEO DÕI MUA", "WEAK"
            elif p_bear > p_bull and p_bear >= t_weak['p_min']:
                return "THEO DÕI BÁN", "WEAK"
            return "TRUNG LẬP", "WEAK"
