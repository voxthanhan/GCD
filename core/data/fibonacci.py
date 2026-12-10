#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fibonacci Retracement & Extension Module

Tính toán mức Fibonacci dựa trên swing points từ MarketStructure.
Tái sử dụng swing_highs/swing_lows đã detect — KHÔNG tính swing mới.

Các mức chuẩn:
- Retracement: 0.236, 0.382, 0.500, 0.618, 0.786
- Extension:   1.000, 1.272, 1.618

Output:
- FibonacciResult dataclass với levels, zone classification, confluence
- Dict format tương thích với indicators.update() pattern

Design:
- Pure functions, thread-safe, no shared state
- O(1) per swing pair — không ảnh hưởng hiệu năng pipeline
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field

from utils.logger import LoggerMixin


# =============================================================================
# FIBONACCI CONSTANTS (mathematical, NEVER tuned by optimizer)
# =============================================================================

RETRACEMENT_LEVELS = {
    'fib_236': 0.236,
    'fib_382': 0.382,
    'fib_500': 0.500,
    'fib_618': 0.618,
    'fib_786': 0.786,
}

EXTENSION_LEVELS = {
    'fib_ext_100': 1.000,
    'fib_ext_127': 1.272,
    'fib_ext_162': 1.618,
}


# =============================================================================
# RESULT DATACLASS
# =============================================================================

@dataclass
class FibonacciResult:
    """Kết quả tính Fibonacci Retracement & Extension."""
    
    # Swing pair & direction
    direction: str              # 'UPTREND' | 'DOWNTREND' | 'NEUTRAL'
    swing_high: float           # Giá Swing High dùng để tính
    swing_low: float            # Giá Swing Low dùng để tính
    swing_range: float          # swing_high - swing_low
    
    # Retracement levels (giá tuyệt đối)
    fib_236: float = 0.0
    fib_382: float = 0.0
    fib_500: float = 0.0
    fib_618: float = 0.0
    fib_786: float = 0.0
    
    # Extension levels (giá tuyệt đối)
    fib_ext_100: float = 0.0
    fib_ext_127: float = 0.0
    fib_ext_162: float = 0.0
    
    # Current price position analysis
    nearest_fib_level: float = 0.0
    nearest_fib_name: str = ''
    distance_to_nearest_fib_pct: float = 0.0
    fib_zone: str = 'NEUTRAL'      # GOLDEN_ZONE, DEEP_RETRACE, SHALLOW, EXTENSION, BREAKDOWN, BETWEEN, NEUTRAL
    fib_support: float = 0.0       # Fibonacci support gần nhất DƯỚI current price
    fib_resistance: float = 0.0    # Fibonacci resistance gần nhất TRÊN current price
    
    # Confluence with other indicators
    confluence_score: float = 0.0  # 0-100


# =============================================================================
# CORE CALCULATION FUNCTIONS
# =============================================================================

def _select_major_swing_pair(
    swing_highs: List,
    swing_lows: List,
    lookback: int = 50,
    total_bars: int = 0,
) -> Optional[Tuple[float, float, int, int]]:
    """
    Chọn major swing pair có ý nghĩa nhất trong lookback period.
    
    Strategy: Highest swing_high + Lowest swing_low trong window.
    Filter: Chỉ chọn swings trong `lookback` phiên gần nhất.
    
    Args:
        swing_highs: List[SwingPoint] từ market_structure (có .price, .index)
        swing_lows: List[SwingPoint] từ market_structure (có .price, .index)
        lookback: Số phiên tối đa để tìm swing (default 50)
        total_bars: Tổng số bars trong DataFrame
        
    Returns:
        (swing_high_price, swing_low_price, high_index, low_index) hoặc None
    """
    if not swing_highs or not swing_lows:
        return None
    
    # Filter swings within lookback window
    min_index = max(0, total_bars - lookback) if total_bars > 0 else 0
    
    recent_highs = [sh for sh in swing_highs if sh.index >= min_index]
    recent_lows = [sl for sl in swing_lows if sl.index >= min_index]
    
    if not recent_highs or not recent_lows:
        return None
    
    # Chọn highest high + lowest low
    best_high = max(recent_highs, key=lambda x: x.price)
    best_low = min(recent_lows, key=lambda x: x.price)
    
    # Guard: swing range quá nhỏ (< 1% giá) → không có ý nghĩa
    if best_high.price <= best_low.price:
        return None
    
    range_pct = (best_high.price - best_low.price) / best_low.price * 100
    if range_pct < 1.0:
        return None
    
    # Temporal contiguity guard: swings too far apart are likely from
    # different price moves and produce meaningless Fibonacci levels.
    # Max allowed gap = 70% of lookback window.
    max_gap = int(lookback * 0.7)
    if abs(best_high.index - best_low.index) > max_gap:
        # Fallback: find the best pair with closer temporal proximity
        # Try top-3 highs × top-3 lows for a temporally valid pair
        candidates = []
        for h in sorted(recent_highs, key=lambda x: x.price, reverse=True)[:3]:
            for l in sorted(recent_lows, key=lambda x: x.price)[:3]:
                if h.price <= l.price:
                    continue
                gap = abs(h.index - l.index)
                if gap <= max_gap:
                    r_pct = (h.price - l.price) / l.price * 100
                    if r_pct >= 1.0:
                        candidates.append((h, l, r_pct))
        if candidates:
            # Pick pair with largest range among temporally valid pairs
            best_pair = max(candidates, key=lambda x: x[2])
            best_high, best_low = best_pair[0], best_pair[1]
        # else: proceed with original pair (better than nothing)
    
    return (best_high.price, best_low.price, best_high.index, best_low.index)


def _compute_retracement_levels(
    swing_high: float,
    swing_low: float,
    direction: str,
) -> Dict[str, float]:
    """
    Tính Fibonacci retracement levels.
    
    UPTREND (pullback từ high xuống):
      level = swing_high - ratio * range
    
    DOWNTREND (recovery từ low lên):
      level = swing_low + ratio * range
    
    Args:
        swing_high: Giá swing high
        swing_low: Giá swing low
        direction: 'UPTREND' hoặc 'DOWNTREND'
        
    Returns:
        Dict {fib_name: price_level}
    """
    swing_range = swing_high - swing_low
    levels = {}
    
    for name, ratio in RETRACEMENT_LEVELS.items():
        if direction == 'UPTREND':
            # Retracement từ high xuống
            levels[name] = swing_high - ratio * swing_range
        else:
            # Recovery từ low lên
            levels[name] = swing_low + ratio * swing_range
    
    return levels


def _compute_extension_levels(
    swing_high: float,
    swing_low: float,
    direction: str,
) -> Dict[str, float]:
    """
    Tính Fibonacci extension levels.
    
    UPTREND: target phía trên swing_high
      level = swing_low + ratio * range  (projection upward from low)
    
    DOWNTREND: target phía dưới swing_low
      level = swing_high - ratio * range  (projection downward from high)
    
    Args:
        swing_high: Giá swing high
        swing_low: Giá swing low
        direction: 'UPTREND' hoặc 'DOWNTREND'
        
    Returns:
        Dict {fib_name: price_level}
    """
    swing_range = swing_high - swing_low
    levels = {}
    
    for name, ratio in EXTENSION_LEVELS.items():
        if direction == 'UPTREND':
            levels[name] = swing_low + ratio * swing_range
        else:
            levels[name] = swing_high - ratio * swing_range
    
    return levels


def _classify_fib_zone(
    current_price: float,
    retracement_levels: Dict[str, float],
    swing_high: float,
    swing_low: float,
    direction: str,
) -> str:
    """
    Phân loại vùng Fibonacci hiện tại.
    
    UPTREND zones (pullback from high):
    - SHALLOW:       price > fib_236 (chưa pullback đủ, quá gần đỉnh)
    - GOLDEN_ZONE:   fib_382 <= price <= fib_618 (vùng mua lý tưởng)
    - DEEP_RETRACE:  fib_618 < price <= fib_786 (pullback sâu, rủi ro hơn)
    - EXTENSION:     price > swing_high (vượt đỉnh — FOMO risk)
    - BREAKDOWN:     price < swing_low (xuyên đáy — structural failure)
    - BETWEEN:       không thuộc vùng đặc biệt nào
    
    Returns:
        Zone classification string
    """
    fib_236 = retracement_levels.get('fib_236', 0)
    fib_382 = retracement_levels.get('fib_382', 0)
    fib_618 = retracement_levels.get('fib_618', 0)
    fib_786 = retracement_levels.get('fib_786', 0)
    
    if direction == 'UPTREND':
        # Breakout above swing high — extension / FOMO risk
        if current_price > swing_high:
            return 'EXTENSION'
        # Below swing low in uptrend — structural breakdown
        if current_price < swing_low:
            return 'BREAKDOWN'
        # Chưa pullback đủ (gần đỉnh)
        if current_price > fib_236:
            return 'SHALLOW'
        # Golden Zone: 38.2% - 61.8% retracement
        if fib_618 <= current_price <= fib_382:
            return 'GOLDEN_ZONE'
        # Deep Retrace: 61.8% - 78.6%
        if fib_786 <= current_price < fib_618:
            return 'DEEP_RETRACE'
        # Giữa 23.6% và 38.2%
        if fib_382 < current_price <= fib_236:
            return 'BETWEEN'
        # Below 78.6% retracement
        return 'DEEP_RETRACE'
    
    elif direction == 'DOWNTREND':
        # Breakdown continues past low — extension in downtrend
        if current_price < swing_low:
            return 'EXTENSION'
        # Above swing high in downtrend — structural breakdown (reversal)
        if current_price > swing_high:
            return 'BREAKDOWN'
        # Recovery chưa đủ (gần đáy)
        if current_price < fib_236:
            return 'SHALLOW'
        # Golden Zone: recovery 38.2% - 61.8%
        if fib_382 <= current_price <= fib_618:
            return 'GOLDEN_ZONE'
        # Deep recovery: 61.8% - 78.6%
        if fib_618 < current_price <= fib_786:
            return 'DEEP_RETRACE'
        # Between 23.6% and 38.2%
        if fib_236 <= current_price < fib_382:
            return 'BETWEEN'
        return 'DEEP_RETRACE'
    
    return 'NEUTRAL'


def _find_nearest_fib(
    current_price: float,
    all_levels: Dict[str, float],
) -> Tuple[float, str, float]:
    """
    Tìm mức Fibonacci gần nhất và tính % distance.
    
    Args:
        current_price: Giá hiện tại
        all_levels: Dict tất cả levels {name: price}
        
    Returns:
        (nearest_price, nearest_name, distance_pct)
    """
    if not all_levels or current_price <= 0:
        return 0.0, '', 0.0
    
    nearest_name = ''
    nearest_price = 0.0
    min_distance = float('inf')
    
    for name, level in all_levels.items():
        if level <= 0:
            continue
        distance = abs(current_price - level)
        if distance < min_distance:
            min_distance = distance
            nearest_name = name
            nearest_price = level
    
    distance_pct = (min_distance / current_price * 100) if current_price > 0 else 0.0
    
    return nearest_price, nearest_name, distance_pct


def _find_fib_support_resistance(
    current_price: float,
    all_levels: Dict[str, float],
) -> Tuple[float, float]:
    """
    Tìm Fibonacci support (gần nhất dưới giá) và resistance (gần nhất trên giá).
    
    Args:
        current_price: Giá hiện tại
        all_levels: Dict tất cả levels {name: price}
        
    Returns:
        (fib_support, fib_resistance)
    """
    supports = []
    resistances = []
    
    for name, level in all_levels.items():
        if level <= 0:
            continue
        if level < current_price:
            supports.append(level)
        elif level > current_price:
            resistances.append(level)
    
    fib_support = max(supports) if supports else 0.0
    fib_resistance = min(resistances) if resistances else 0.0
    
    return fib_support, fib_resistance


def _calculate_confluence(
    all_levels: Dict[str, float],
    indicators: Optional[Dict],
    tolerance_pct: float = 1.5,
) -> float:
    """
    Tính confluence score: mức hội tụ Fibonacci với các S/R khác.
    
    Kiểm tra overlap giữa fibonacci levels và:
    1. SMA 20, SMA 50, SMA 200 (max 15 pts each, total 45)
    2. POC - Point of Control (max 20 pts)
    3. Demand zone midpoint (max 15 pts)
    4. VAH/VAL (max 10 pts each, total 20)
    
    Overlap = giá cách nhau <= tolerance_pct % giá.
    
    Args:
        all_levels: Dict tất cả Fibonacci levels {name: price}
        indicators: Dict indicators (MAs, POC, demand zones, etc.)
        tolerance_pct: % tolerance cho overlap detection (default 1.5%)
        
    Returns:
        Confluence score 0-100
    """
    if not indicators or not all_levels:
        return 0.0
    
    fib_prices = [v for v in all_levels.values() if v > 0]
    if not fib_prices:
        return 0.0
    
    score = 0.0
    
    def _has_overlap(reference_price: float) -> bool:
        """Check if any fib level overlaps with reference price."""
        if reference_price is None or reference_price <= 0:
            return False
        for fp in fib_prices:
            if abs(fp - reference_price) / reference_price * 100 <= tolerance_pct:
                return True
        return False
    
    # 1. Moving Averages (15 pts each, max 45)
    for ma_key in ('sma_20', 'sma_50', 'sma_200'):
        ma_val = indicators.get(ma_key)
        if _has_overlap(ma_val):
            score += 15.0
    
    # 2. POC (20 pts)
    poc = indicators.get('poc')
    if _has_overlap(poc):
        score += 20.0
    
    # 3. Demand zone midpoints (15 pts for any overlap)
    demand_zones = indicators.get('demand_zones_count', 0) or 0
    # demand zone prices stored as nearest_support from indicators
    nearest_support = indicators.get('nearest_support')
    if _has_overlap(nearest_support):
        score += 15.0
    
    # 4. VAH/VAL (10 pts each)
    vah = indicators.get('vah')
    val = indicators.get('val')
    if _has_overlap(vah):
        score += 10.0
    if _has_overlap(val):
        score += 10.0
    
    return min(100.0, score)


# =============================================================================
# MAIN PUBLIC FUNCTION
# =============================================================================

def calculate_fibonacci_levels(
    df,
    swing_highs: List,
    swing_lows: List,
    current_price: float,
    indicators: Optional[Dict] = None,
    lookback: int = 50,
) -> Dict[str, Any]:
    """
    Main entry point — Tính Fibonacci levels và trả về dict cho indicators.update().
    
    Tái sử dụng swing points từ market_structure.detect_market_structure().
    KHÔNG tính swing mới → tránh trùng lặp code.
    
    Pipeline position:
        indicators → market_structure.analyze() → ★ fibonacci → screener._compute_score
    
    Args:
        df: DataFrame OHLCV (dùng lấy total_bars)
        swing_highs: List[SwingPoint] từ market_structure (raw objects)
        swing_lows: List[SwingPoint] từ market_structure (raw objects)
        current_price: Giá đóng cửa hiện tại
        indicators: Dict indicators (cho confluence calculation)
        lookback: Số phiên tìm swing pair (default 50)
        
    Returns:
        Dict với prefix 'fib_' tương thích với indicators.update()
    """
    empty = _empty_fib_dict()
    
    if current_price <= 0:
        return empty
    
    total_bars = len(df) if df is not None else 0
    
    # Step 1: Select major swing pair
    pair = _select_major_swing_pair(swing_highs, swing_lows, lookback, total_bars)
    if pair is None:
        return empty
    
    swing_high, swing_low, high_idx, low_idx = pair
    swing_range = swing_high - swing_low
    
    # Step 2: Determine direction
    # High occurred BEFORE low → price is falling (current = downtrend context)
    # High occurred AFTER low → price rose (current = uptrend context)
    if high_idx > low_idx:
        direction = 'UPTREND'
    elif low_idx > high_idx:
        direction = 'DOWNTREND'
    else:
        direction = 'UPTREND' if current_price >= (swing_high + swing_low) / 2 else 'DOWNTREND'
    
    # Step 3: Compute levels
    retracement = _compute_retracement_levels(swing_high, swing_low, direction)
    extension = _compute_extension_levels(swing_high, swing_low, direction)
    all_levels = {**retracement, **extension}
    
    # Step 4: Zone classification
    fib_zone = _classify_fib_zone(current_price, retracement, swing_high, swing_low, direction)
    
    # Step 5: Nearest level
    nearest_price, nearest_name, distance_pct = _find_nearest_fib(current_price, all_levels)
    
    # Step 6: Support/Resistance
    fib_support, fib_resistance = _find_fib_support_resistance(current_price, all_levels)
    
    # Step 7: Confluence with other indicators
    confluence_score = _calculate_confluence(all_levels, indicators)
    
    # Build result
    result = FibonacciResult(
        direction=direction,
        swing_high=round(swing_high, 2),
        swing_low=round(swing_low, 2),
        swing_range=round(swing_range, 2),
        # Retracement
        fib_236=round(retracement.get('fib_236', 0), 2),
        fib_382=round(retracement.get('fib_382', 0), 2),
        fib_500=round(retracement.get('fib_500', 0), 2),
        fib_618=round(retracement.get('fib_618', 0), 2),
        fib_786=round(retracement.get('fib_786', 0), 2),
        # Extension
        fib_ext_100=round(extension.get('fib_ext_100', 0), 2),
        fib_ext_127=round(extension.get('fib_ext_127', 0), 2),
        fib_ext_162=round(extension.get('fib_ext_162', 0), 2),
        # Position
        nearest_fib_level=round(nearest_price, 2),
        nearest_fib_name=nearest_name,
        distance_to_nearest_fib_pct=round(distance_pct, 3),
        fib_zone=fib_zone,
        fib_support=round(fib_support, 2),
        fib_resistance=round(fib_resistance, 2),
        confluence_score=round(confluence_score, 2),
    )
    
    return fib_result_to_dict(result)


def fib_result_to_dict(result: FibonacciResult) -> Dict[str, Any]:
    """
    Serialize FibonacciResult thành dict với prefix 'fib_' cho indicators.update().
    
    Prefix convention:
    - fib_direction, fib_zone, fib_confluence_score: metadata
    - fib_236, fib_382, ...: price levels
    - fib_support, fib_resistance: nearest S/R
    """
    return {
        'fib_direction': result.direction,
        'fib_swing_high': result.swing_high,
        'fib_swing_low': result.swing_low,
        'fib_swing_range': result.swing_range,
        # Retracement levels
        'fib_236': result.fib_236,
        'fib_382': result.fib_382,
        'fib_500': result.fib_500,
        'fib_618': result.fib_618,
        'fib_786': result.fib_786,
        # Extension levels
        'fib_ext_100': result.fib_ext_100,
        'fib_ext_127': result.fib_ext_127,
        'fib_ext_162': result.fib_ext_162,
        # Position analysis
        'fib_nearest_level': result.nearest_fib_level,
        'fib_nearest_name': result.nearest_fib_name,
        'fib_distance_to_nearest_pct': result.distance_to_nearest_fib_pct,
        'fib_zone': result.fib_zone,
        'fib_support': result.fib_support,
        'fib_resistance': result.fib_resistance,
        # Confluence
        'fib_confluence_score': result.confluence_score,
    }


def _empty_fib_dict() -> Dict[str, Any]:
    """Return empty fibonacci dict khi không thể tính."""
    return {
        'fib_direction': 'NEUTRAL',
        'fib_swing_high': 0.0,
        'fib_swing_low': 0.0,
        'fib_swing_range': 0.0,
        'fib_236': 0.0,
        'fib_382': 0.0,
        'fib_500': 0.0,
        'fib_618': 0.0,
        'fib_786': 0.0,
        'fib_ext_100': 0.0,
        'fib_ext_127': 0.0,
        'fib_ext_162': 0.0,
        'fib_nearest_level': 0.0,
        'fib_nearest_name': '',
        'fib_distance_to_nearest_pct': 0.0,
        'fib_zone': 'NEUTRAL',
        'fib_support': 0.0,
        'fib_resistance': 0.0,
        'fib_confluence_score': 0.0,
    }
