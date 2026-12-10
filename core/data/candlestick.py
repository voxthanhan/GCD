#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Candlestick Pattern Recognition Module - Nhận diện mô hình nến

Sử dụng TA-Lib CDL* functions (vectorized) để phát hiện mô hình nến,
kết hợp với confluence scoring dựa trên bối cảnh kỹ thuật hiện có.

Nguyên tắc:
- Confluence-first: Chỉ cộng điểm khi pattern được xác nhận bởi nhiều yếu tố
- Recency: Chỉ xét 3 nến cuối cùng
- Vectorization: Dùng TA-Lib CDL* trên NumPy arrays, không dùng Python loops
"""

import numpy as np
import pandas as pd
import talib
from typing import Dict, Any, Tuple, List


# =============================================================================
# PATTERN DEFINITIONS
# =============================================================================

# Mỗi pattern: (tên TA-Lib function, base_score, hướng)
# base_score: mức ảnh hưởng cơ bản của pattern (0-20)
# direction: 'BULLISH', 'BEARISH', 'NEUTRAL'

BULLISH_PATTERNS = {
    'CDL_HAMMER':           {'func': talib.CDLHAMMER,           'base_score': 15, 'name': 'Hammer'},
    'CDL_MORNINGSTAR':      {'func': talib.CDLMORNINGSTAR,      'base_score': 18, 'name': 'Morning Star'},
    'CDL_ENGULFING_BULL':   {'func': talib.CDLENGULFING,        'base_score': 16, 'name': 'Bullish Engulfing'},
    'CDL_PIERCING':         {'func': talib.CDLPIERCING,         'base_score': 14, 'name': 'Piercing'},
    'CDL_3WHITESOLDIERS':   {'func': talib.CDL3WHITESOLDIERS,   'base_score': 20, 'name': 'Three White Soldiers'},
    'CDL_DRAGONFLYDOJI':    {'func': talib.CDLDRAGONFLYDOJI,    'base_score': 12, 'name': 'Dragonfly Doji'},
}

BEARISH_PATTERNS = {
    'CDL_SHOOTINGSTAR':     {'func': talib.CDLSHOOTINGSTAR,     'base_score': 15, 'name': 'Shooting Star'},
    'CDL_EVENINGSTAR':      {'func': talib.CDLEVENINGSTAR,      'base_score': 18, 'name': 'Evening Star'},
    'CDL_ENGULFING_BEAR':   {'func': talib.CDLENGULFING,        'base_score': 16, 'name': 'Bearish Engulfing'},
    'CDL_DARKCLOUDCOVER':   {'func': talib.CDLDARKCLOUDCOVER,   'base_score': 14, 'name': 'Dark Cloud Cover'},
    'CDL_3BLACKCROWS':      {'func': talib.CDL3BLACKCROWS,      'base_score': 20, 'name': 'Three Black Crows'},
    'CDL_GRAVESTONEDOJI':   {'func': talib.CDLGRAVESTONEDOJI,   'base_score': 12, 'name': 'Gravestone Doji'},
}

NEUTRAL_PATTERNS = {
    'CDL_DOJI':             {'func': talib.CDLDOJI,             'base_score': 5,  'name': 'Doji'},
    'CDL_SPINNINGTOP':      {'func': talib.CDLSPINNINGTOP,      'base_score': 4,  'name': 'Spinning Top'},
}

# Maximum number of recent candles to consider for pattern scoring
RECENCY_WINDOW = 3

# =============================================================================
# EXTREME CANDLE OVERRIDE (ECO) THRESHOLDS
# Detects amplitude-extreme candles that TA-Lib cannot recognize:
# e.g., High=Ceiling (+7%), Close=Low=Floor (-7%) on HOSE
# =============================================================================

# Minimum candle range as multiple of ATR to qualify as "extreme"
ECO_RANGE_ATR_MIN = 3.0

# Close position thresholds (0 = close at low, 1 = close at high)
ECO_CLOSE_BEARISH_MAX = 0.15   # Close in bottom 15% → extreme bearish
ECO_CLOSE_BULLISH_MIN = 0.85   # Close in top 15% → extreme bullish

# Base scores for extreme candle signals (same scale as TA-Lib patterns)
ECO_BEARISH_BASE_SCORE = 22    # Stronger than Evening Star (18)
ECO_BULLISH_BASE_SCORE = 22    # Stronger than Morning Star (18)

# Score scaling: higher ATR multiples get stronger scores
# At 3× ATR: base_score, at 5× ATR: base_score * 1.4 (capped)
ECO_ATR_SCALE_MAX = 1.4

# =============================================================================
# NET SIGNAL SCALING (replaces hard-cap ±25)
# Uses scaled tanh: output = L * tanh(k * raw_net_signal)
# - L (SIGNAL_LIMIT): asymptotic limit. At 35, climax signals get ~40%
#   more headroom than the old ±25 hard-cap.
# - k (SIGNAL_STEEPNESS): transition speed. At 0.04:
#     raw=15 → ~18.4 (near-linear for single patterns)
#     raw=25 → ~26.6 (similar to old cap)
#     raw=50 → ~33.1 (climax preserved, not clipped)
# =============================================================================
SIGNAL_LIMIT = 35.0
SIGNAL_STEEPNESS = 0.04


# =============================================================================
# CORE FUNCTION
# =============================================================================

def compute_candlestick_score(
    df: pd.DataFrame,
    indicators: Dict[str, Any]
) -> Tuple[float, Dict[str, Any]]:
    """
    Tính điểm mô hình nến (Candlestick Factor) với confluence scoring.

    Quy trình:
    1. Chạy TA-Lib CDL* functions trên toàn bộ mảng OHLC (vectorized)
    2. Chỉ xét 3 nến cuối cùng (recency rule)
    3. Tính net pattern signal (tổng bullish - tổng bearish)
    4. Áp dụng hệ số hội tụ (confluence) từ các chỉ báo hiện có
    5. Tính điểm cuối cùng: 50 + adjusted_signal, giới hạn [0, 100]

    Args:
        df: DataFrame OHLCV (cần có cột Open, High, Low, Close)
        indicators: Dict chứa các chỉ báo kỹ thuật đã được tính sẵn

    Returns:
        (score, breakdown) - score 0-100 và chi tiết phân tích
    """
    # Validate input
    if df is None or len(df) < 10:
        return 50.0, _empty_breakdown()

    # Extract OHLC arrays (vectorized)
    try:
        open_arr = df['Open'].values.astype(np.float64)
        high_arr = df['High'].values.astype(np.float64)
        low_arr = df['Low'].values.astype(np.float64)
        close_arr = df['Close'].values.astype(np.float64)
    except (KeyError, ValueError):
        return 50.0, _empty_breakdown()

    # ===== STEP 1: DETECT ALL PATTERNS (vectorized) =====
    bullish_signals = _detect_bullish_patterns(open_arr, high_arr, low_arr, close_arr)
    bearish_signals = _detect_bearish_patterns(open_arr, high_arr, low_arr, close_arr)
    neutral_signals = _detect_neutral_patterns(open_arr, high_arr, low_arr, close_arr)

    # ===== STEP 1.5: EXTREME CANDLE OVERRIDE (ECO) =====
    # Detect amplitude-extreme candles that TA-Lib misses
    eco_signals, eco_detail = _detect_extreme_candles(
        open_arr, high_arr, low_arr, close_arr, indicators
    )
    for eco_sig in eco_signals:
        if eco_sig['direction'] == 'BULLISH':
            bullish_signals.append(eco_sig)
        elif eco_sig['direction'] == 'BEARISH':
            bearish_signals.append(eco_sig)

    # ===== STEP 2: SCORE RECENT PATTERNS ONLY =====
    bullish_score, bullish_details = _score_pattern_group(bullish_signals, 'BULLISH')
    bearish_score, bearish_details = _score_pattern_group(bearish_signals, 'BEARISH')
    neutral_score, neutral_details = _score_pattern_group(neutral_signals, 'NEUTRAL')

    # Net pattern signal: positive = bullish domination, negative = bearish domination
    net_signal = bullish_score - bearish_score

    # Scale net_signal using tanh to prevent extreme scores while
    # preserving climax signal intensity (replaces hard-cap ±25).
    # Near-linear for small signals, asymptotically approaches ±SIGNAL_LIMIT.
    net_signal = SIGNAL_LIMIT * np.tanh(SIGNAL_STEEPNESS * net_signal)

    # ===== STEP 3: CONFLUENCE MULTIPLIERS =====
    confluence_mult, confluence_detail = _compute_confluence(net_signal, indicators)

    # ===== STEP 4: FINAL SCORE =====
    # Apply confluence multiplicatively
    adjusted_signal = net_signal * confluence_mult

    # Neutral patterns reduce conviction (push toward 50)
    if neutral_score > 0:
        neutral_dampening = min(0.3, neutral_score / 30.0)
        adjusted_signal *= (1.0 - neutral_dampening)

    # Convert to 0-100 scale centered at 50
    candlestick_score = 50.0 + adjusted_signal
    candlestick_score = max(0.0, min(100.0, candlestick_score))

    # Determine dominant pattern for display
    all_detected = bullish_details + bearish_details + neutral_details
    dominant_pattern = _get_dominant_pattern(all_detected)

    breakdown = {
        'candlestick_score': round(candlestick_score, 2),
        'net_signal': round(net_signal, 2),
        'bullish_score': round(bullish_score, 2),
        'bearish_score': round(bearish_score, 2),
        'neutral_score': round(neutral_score, 2),
        'confluence_multiplier': round(confluence_mult, 3),
        'confluence_detail': confluence_detail,
        'adjusted_signal': round(adjusted_signal, 2),
        'dominant_pattern': dominant_pattern,
        'detected_patterns': [p['name'] for p in all_detected],
        'pattern_count': len(all_detected),
        'extreme_candles': eco_detail,
    }

    return round(candlestick_score, 2), breakdown


# =============================================================================
# PATTERN DETECTION (vectorized via TA-Lib)
# =============================================================================

def _detect_bullish_patterns(
    open_arr: np.ndarray, high_arr: np.ndarray,
    low_arr: np.ndarray, close_arr: np.ndarray
) -> List[Dict]:
    """Phát hiện các mô hình nến tăng giá trong RECENCY_WINDOW nến cuối."""
    signals = []

    for key, config in BULLISH_PATTERNS.items():
        try:
            result = config['func'](open_arr, high_arr, low_arr, close_arr)
            # Check last RECENCY_WINDOW candles
            recent = result[-RECENCY_WINDOW:]

            if key == 'CDL_ENGULFING_BULL':
                # CDLENGULFING returns positive for bullish, negative for bearish
                hits = np.where(recent > 0)[0]
            else:
                hits = np.where(recent != 0)[0]

            if len(hits) > 0:
                # Use the most recent hit
                recency_idx = hits[-1]
                # Recency weight: most recent candle (idx=2) gets full weight,
                # older candles get decayed weight
                recency_weight = 1.0 - (RECENCY_WINDOW - 1 - recency_idx) * 0.25

                signals.append({
                    'name': config['name'],
                    'key': key,
                    'base_score': config['base_score'],
                    'recency_weight': recency_weight,
                    'direction': 'BULLISH',
                    'candle_offset': RECENCY_WINDOW - 1 - recency_idx,
                })
        except Exception:
            continue

    return signals


def _detect_bearish_patterns(
    open_arr: np.ndarray, high_arr: np.ndarray,
    low_arr: np.ndarray, close_arr: np.ndarray
) -> List[Dict]:
    """Phát hiện các mô hình nến giảm giá trong RECENCY_WINDOW nến cuối."""
    signals = []

    for key, config in BEARISH_PATTERNS.items():
        try:
            result = config['func'](open_arr, high_arr, low_arr, close_arr)
            recent = result[-RECENCY_WINDOW:]

            if key == 'CDL_ENGULFING_BEAR':
                # CDLENGULFING returns negative for bearish
                hits = np.where(recent < 0)[0]
            else:
                hits = np.where(recent != 0)[0]

            if len(hits) > 0:
                recency_idx = hits[-1]
                recency_weight = 1.0 - (RECENCY_WINDOW - 1 - recency_idx) * 0.25

                signals.append({
                    'name': config['name'],
                    'key': key,
                    'base_score': config['base_score'],
                    'recency_weight': recency_weight,
                    'direction': 'BEARISH',
                    'candle_offset': RECENCY_WINDOW - 1 - recency_idx,
                })
        except Exception:
            continue

    return signals


def _detect_neutral_patterns(
    open_arr: np.ndarray, high_arr: np.ndarray,
    low_arr: np.ndarray, close_arr: np.ndarray
) -> List[Dict]:
    """Phát hiện các mô hình nến trung lập trong RECENCY_WINDOW nến cuối."""
    signals = []

    for key, config in NEUTRAL_PATTERNS.items():
        try:
            result = config['func'](open_arr, high_arr, low_arr, close_arr)
            recent = result[-RECENCY_WINDOW:]

            hits = np.where(recent != 0)[0]
            if len(hits) > 0:
                recency_idx = hits[-1]
                recency_weight = 1.0 - (RECENCY_WINDOW - 1 - recency_idx) * 0.25

                signals.append({
                    'name': config['name'],
                    'key': key,
                    'base_score': config['base_score'],
                    'recency_weight': recency_weight,
                    'direction': 'NEUTRAL',
                    'candle_offset': RECENCY_WINDOW - 1 - recency_idx,
                })
        except Exception:
            continue

    return signals


# =============================================================================
# EXTREME CANDLE OVERRIDE (ECO) DETECTION
# =============================================================================

def _detect_extreme_candles(
    open_arr: np.ndarray, high_arr: np.ndarray,
    low_arr: np.ndarray, close_arr: np.ndarray,
    indicators: Dict[str, Any]
) -> Tuple[List[Dict], Dict[str, Any]]:
    """
    Phát hiện nến biên độ cực đoan mà TA-Lib không thể nhận diện.

    TA-Lib CDL* chỉ nhận diện "hình dáng" (shape) — ví dụ Hammer cần thân nhỏ
    + râu dưới dài. Nhưng trên thị trường Việt Nam (HOSE ±7%), nến có:
      - High = Trần (+7%), Close = Low = Sàn (-7%) → range ~14%
    không match bất kỳ CDL* pattern nào → candlestick_score = 50 (neutral).

    ECO giải quyết bằng cách:
    1. Tính candle_range / ATR → amplitude chuẩn hóa
    2. Nếu >= ECO_RANGE_ATR_MIN (mặc định 3×):
       - close_position gần 0 → Extreme Bearish Reversal
       - close_position gần 1 → Extreme Bullish Reversal
    3. Signal được đưa vào pool bullish/bearish bình thường

    Args:
        open_arr, high_arr, low_arr, close_arr: OHLC arrays
        indicators: Dict chỉ báo kỹ thuật (cần 'atr' hoặc 'atr_pct')

    Returns:
        (signals_list, detail_dict)
    """
    signals = []
    detail = {
        'eco_detected': False,
        'eco_type': 'NONE',
        'range_vs_atr': 0.0,
        'close_position': 0.5,
    }

    n = len(close_arr)
    if n < 20:  # Need enough data for ATR context
        return signals, detail

    # Get ATR from indicators (already computed by indicators module)
    atr = indicators.get('atr')
    if atr is None or atr <= 0:
        return signals, detail

    # Check candles within RECENCY_WINDOW
    for offset in range(min(RECENCY_WINDOW, n)):
        idx = n - 1 - offset
        candle_high = high_arr[idx]
        candle_low = low_arr[idx]
        candle_close = close_arr[idx]
        candle_open = open_arr[idx]
        candle_range = candle_high - candle_low

        if candle_range <= 0 or atr <= 0:
            continue

        range_vs_atr = candle_range / atr

        if range_vs_atr < ECO_RANGE_ATR_MIN:
            continue

        # Close position: 0 = close at low, 1 = close at high
        close_position = (candle_close - candle_low) / candle_range

        # ATR scaling: higher ATR multiples get stronger base scores
        # Linear from 1.0 at ECO_RANGE_ATR_MIN to ECO_ATR_SCALE_MAX at 5× ATR
        atr_scale = min(
            ECO_ATR_SCALE_MAX,
            1.0 + (range_vs_atr - ECO_RANGE_ATR_MIN) / (5.0 - ECO_RANGE_ATR_MIN) * (ECO_ATR_SCALE_MAX - 1.0)
        )

        # Recency weight: most recent candle gets full weight
        recency_weight = 1.0 - offset * 0.25

        eco_type = None
        base_score = 0

        # --- Extreme Bearish Reversal ---
        # Close near the low of an extreme-range candle
        if close_position <= ECO_CLOSE_BEARISH_MAX:
            eco_type = 'EXTREME_BEARISH_REVERSAL'
            base_score = ECO_BEARISH_BASE_SCORE * atr_scale
            signals.append({
                'name': f'Extreme Bearish Reversal ({range_vs_atr:.1f}× ATR)',
                'key': 'ECO_EXTREME_BEARISH',
                'base_score': base_score,
                'recency_weight': recency_weight,
                'direction': 'BEARISH',
                'candle_offset': offset,
            })

        # --- Extreme Bullish Reversal ---
        # Close near the high of an extreme-range candle
        elif close_position >= ECO_CLOSE_BULLISH_MIN:
            eco_type = 'EXTREME_BULLISH_REVERSAL'
            base_score = ECO_BULLISH_BASE_SCORE * atr_scale
            signals.append({
                'name': f'Extreme Bullish Reversal ({range_vs_atr:.1f}× ATR)',
                'key': 'ECO_EXTREME_BULLISH',
                'base_score': base_score,
                'recency_weight': recency_weight,
                'direction': 'BULLISH',
                'candle_offset': offset,
            })

        # --- Extreme Distribution (close mid-range with upper shadow) ---
        # Wide-range candle with close in middle + significant upper shadow
        elif close_position <= 0.4:
            upper_shadow = candle_high - max(candle_open, candle_close)
            if upper_shadow > candle_range * 0.3:  # 30%+ upper shadow
                eco_type = 'EXTREME_DISTRIBUTION'
                base_score = ECO_BEARISH_BASE_SCORE * atr_scale * 0.7  # Weaker
                signals.append({
                    'name': f'Extreme Distribution ({range_vs_atr:.1f}× ATR)',
                    'key': 'ECO_EXTREME_DISTRIBUTION',
                    'base_score': base_score,
                    'recency_weight': recency_weight,
                    'direction': 'BEARISH',
                    'candle_offset': offset,
                })

        if eco_type is not None:
            # Update detail with the most recent (offset=0) extreme candle
            if offset == 0:
                detail = {
                    'eco_detected': True,
                    'eco_type': eco_type,
                    'range_vs_atr': round(range_vs_atr, 2),
                    'close_position': round(close_position, 4),
                    'base_score': round(base_score, 2),
                    'atr_scale': round(atr_scale, 3),
                }

    return signals, detail


# =============================================================================
# PATTERN SCORING
# =============================================================================

def _score_pattern_group(signals: List[Dict], direction: str) -> Tuple[float, List[Dict]]:
    """
    Tính điểm cho một nhóm mô hình (bullish/bearish/neutral).

    Sử dụng base_score * recency_weight, trả raw total.
    Cap được áp dụng trên net_signal (sau khi trừ) để bảo toàn
    tỷ lệ tương đối giữa bullish và bearish.

    Returns:
        (total_score, detail_list)
    """
    if not signals:
        return 0.0, []

    total = 0.0
    details = []

    for sig in signals:
        weighted_score = sig['base_score'] * sig['recency_weight']
        total += weighted_score
        details.append({
            'name': sig['name'],
            'weighted_score': round(weighted_score, 2),
            'recency_weight': round(sig['recency_weight'], 2),
            'candle_offset': sig['candle_offset'],
        })

    return total, details


# =============================================================================
# CONFLUENCE SCORING
# =============================================================================

def _compute_confluence(
    net_signal: float,
    indicators: Dict[str, Any]
) -> Tuple[float, Dict[str, Any]]:
    """
    Tính hệ số hội tụ (confluence multiplier) dựa trên bối cảnh kỹ thuật.

    Hệ số nhân (multiplicative), bắt đầu tại 1.0:
    - Cùng hướng với structure_bias: +0.30
    - Ngược hướng với structure_bias: -0.20
    - Nằm trong vùng phù hợp (DEMAND/SUPPLY): +0.20
    - Ngược vùng: -0.15
    - Volume xác nhận (volume_ratio > 1.5): +0.15
    - Trend xác nhận (ADX > 25): +0.10
    - Stage context: ±0.15 đến ±0.25

    Returns:
        (confluence_multiplier, detail_dict)
    """
    multiplier = 1.0
    detail = {}

    # Determine pattern direction from net_signal
    if abs(net_signal) < 1.0:
        # No significant pattern → no confluence adjustment
        return 1.0, {'reason': 'no_significant_pattern'}

    is_bullish_pattern = net_signal > 0

    # --- Structure Bias ---
    structure_bias = indicators.get('structure_bias', 'NEUTRAL')
    structure_adj = 0.0

    if structure_bias == 'BULLISH' and is_bullish_pattern:
        structure_adj = 0.30  # Alignment bonus
    elif structure_bias == 'BEARISH' and not is_bullish_pattern:
        structure_adj = 0.30  # Alignment bonus
    elif structure_bias == 'BULLISH' and not is_bullish_pattern:
        structure_adj = -0.20  # Contradiction penalty
    elif structure_bias == 'BEARISH' and is_bullish_pattern:
        structure_adj = -0.20  # Contradiction penalty

    multiplier += structure_adj
    detail['structure_bias'] = structure_bias
    detail['structure_adj'] = round(structure_adj, 2)

    # --- Supply/Demand Zone ---
    current_zone = indicators.get('current_zone', 'NEUTRAL')
    zone_adj = 0.0

    if current_zone == 'DEMAND' and is_bullish_pattern:
        zone_adj = 0.20  # Bullish pattern at demand zone
    elif current_zone == 'SUPPLY' and not is_bullish_pattern:
        zone_adj = 0.20  # Bearish pattern at supply zone
    elif current_zone == 'DEMAND' and not is_bullish_pattern:
        zone_adj = -0.15  # Bearish pattern at demand zone (contradiction)
    elif current_zone == 'SUPPLY' and is_bullish_pattern:
        zone_adj = -0.15  # Bullish pattern at supply zone (contradiction)

    multiplier += zone_adj
    detail['current_zone'] = current_zone
    detail['zone_adj'] = round(zone_adj, 2)

    # --- Volume Confirmation ---
    volume_ratio = indicators.get('volume_ratio', 1.0) or 1.0
    volume_adj = 0.0

    if volume_ratio > 1.5:
        volume_adj = 0.15  # High volume confirms the pattern
    elif volume_ratio < 0.6:
        volume_adj = -0.10  # Very low volume weakens the pattern

    multiplier += volume_adj
    detail['volume_ratio'] = round(volume_ratio, 2)
    detail['volume_adj'] = round(volume_adj, 2)

    # --- Trend Confirmation (ADX) ---
    adx = indicators.get('adx', 0) or 0
    trend_adj = 0.0

    if adx > 25:
        trend_adj = 0.10  # Strong trend confirms pattern

    multiplier += trend_adj
    detail['adx'] = round(adx, 2)
    detail['trend_adj'] = round(trend_adj, 2)

    # --- Stage Context ---
    stage = indicators.get('stage', 0) or 0
    stage_adj = 0.0

    if is_bullish_pattern:
        if stage == 2:
            stage_adj = 0.15  # Stage 2 (advancing) + bullish = strong
        elif stage == 4:
            stage_adj = -0.25  # Stage 4 (declining) + bullish = weak/trap
        elif stage == 1:
            stage_adj = 0.10  # Stage 1 (basing) + bullish = early opportunity
        elif stage == 3:
            stage_adj = -0.15  # Stage 3 (topping) + bullish = risky
    else:
        # Bearish pattern
        if stage == 3:
            stage_adj = 0.15  # Stage 3 (topping) + bearish = confirmation
        elif stage == 4:
            stage_adj = 0.10  # Stage 4 (declining) + bearish = continuation
        elif stage == 2:
            stage_adj = -0.20  # Stage 2 (advancing) + bearish = likely false
        elif stage == 1:
            stage_adj = -0.10  # Stage 1 (basing) + bearish = questionable

    multiplier += stage_adj
    detail['stage'] = stage
    detail['stage_adj'] = round(stage_adj, 2)

    # Clamp multiplier to reasonable range [0.3, 2.0]
    multiplier = max(0.3, min(2.0, multiplier))

    detail['total_multiplier'] = round(multiplier, 3)

    return multiplier, detail


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _get_dominant_pattern(all_detected: List[Dict]) -> str:
    """Lấy tên mô hình có điểm cao nhất."""
    if not all_detected:
        return 'NONE'
    best = max(all_detected, key=lambda x: x.get('weighted_score', 0))
    return best.get('name', 'NONE')


def _empty_breakdown() -> Dict[str, Any]:
    """Trả về breakdown rỗng khi không đủ dữ liệu."""
    return {
        'candlestick_score': 50.0,
        'net_signal': 0.0,
        'bullish_score': 0.0,
        'bearish_score': 0.0,
        'neutral_score': 0.0,
        'confluence_multiplier': 1.0,
        'confluence_detail': {},
        'adjusted_signal': 0.0,
        'dominant_pattern': 'NONE',
        'detected_patterns': [],
        'pattern_count': 0,
        'extreme_candles': {
            'eco_detected': False,
            'eco_type': 'NONE',
            'range_vs_atr': 0.0,
            'close_position': 0.5,
        },
    }
