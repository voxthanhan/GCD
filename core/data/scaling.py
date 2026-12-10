#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scaling Utility Functions for Smooth Score Computation

Thay thế hard threshold if-else bằng các hàm smooth scaling
để tránh "điểm nhảy bậc" trong stock screener.
"""

import math
from typing import Literal


def linear_scale(value: float, in_min: float, in_max: float, 
                 out_min: float, out_max: float) -> float:
    """
    Linear interpolation với auto-clamp.
    
    Args:
        value: Giá trị đầu vào
        in_min, in_max: Khoảng input
        out_min, out_max: Khoảng output
        
    Returns:
        Giá trị đã scale, clamp trong [out_min, out_max]
        
    Example:
        linear_scale(5, 0, 10, 0, 100) -> 50
        linear_scale(15, 0, 10, 0, 100) -> 100 (clamped)
    """
    if in_max == in_min:
        return (out_min + out_max) / 2
    
    # Clamp input
    value = max(in_min, min(in_max, value))
    
    # Linear interpolation
    ratio = (value - in_min) / (in_max - in_min)
    result = out_min + ratio * (out_max - out_min)
    
    return result


def sigmoid_scale(value: float, center: float, steepness: float,
                  out_min: float, out_max: float) -> float:
    """
    Sigmoid (S-curve) smooth transition quanh điểm center.
    
    Args:
        value: Giá trị đầu vào
        center: Điểm giữa của sigmoid (output = midpoint tại đây)
        steepness: Độ dốc (0.1 = rất thoải, 1.0 = dốc)
        out_min, out_max: Khoảng output
        
    Returns:
        Giá trị smooth trong [out_min, out_max]
        
    Example:
        sigmoid_scale(50, center=50, steepness=0.1, out_min=0, out_max=100) -> 50
        sigmoid_scale(70, center=50, steepness=0.1, out_min=0, out_max=100) -> ~88
    """
    # Prevent overflow
    x = steepness * (value - center)
    x = max(-500, min(500, x))
    
    # Sigmoid: 1 / (1 + e^(-x))
    sigmoid = 1 / (1 + math.exp(-x))
    
    # Scale to output range
    result = out_min + sigmoid * (out_max - out_min)
    
    return result


def capped_linear(value: float, threshold: float, max_change: float,
                  direction: Literal['above', 'below'] = 'above',
                  slope: float = 1.0) -> float:
    """
    Linear scaling với cap, bắt đầu từ threshold.
    
    Args:
        value: Giá trị đầu vào
        threshold: Ngưỡng bắt đầu tính
        max_change: Giá trị thay đổi tối đa (có thể âm)
        direction: 'above' = bonus khi > threshold, 'below' = bonus khi < threshold
        slope: Độ dốc (1.0 = linear, 0.5 = thoải hơn)
        
    Returns:
        Giá trị điều chỉnh trong [0, max_change] hoặc [max_change, 0]
        
    Example:
        capped_linear(25, threshold=20, max_change=35, direction='above') 
        -> 5*slope, capped at 35
    """
    if direction == 'above':
        if value <= threshold:
            return 0
        delta = (value - threshold) * slope
    else:  # below
        if value >= threshold:
            return 0
        delta = (threshold - value) * slope
    
    # Cap the result
    if max_change >= 0:
        return min(delta, max_change)
    else:
        return max(-delta, max_change)


def bell_curve(value: float, optimal: float, sigma: float,
               peak_score: float) -> float:
    """
    Gaussian-like bell curve cho optimal zone.
    
    Args:
        value: Giá trị đầu vào
        optimal: Giá trị tối ưu (đỉnh của bell curve)
        sigma: Độ rộng (standard deviation)
        peak_score: Điểm tại đỉnh
        
    Returns:
        Điểm trong [0, peak_score], cao nhất tại optimal
        
    Example:
        bell_curve(2.75, optimal=2.75, sigma=1.5, peak_score=25) -> 25
        bell_curve(5.0, optimal=2.75, sigma=1.5, peak_score=25) -> ~10.4
    """
    if sigma <= 0:
        return peak_score if value == optimal else 0
    
    # Gaussian: e^(-(x-μ)²/(2σ²))
    exponent = -((value - optimal) ** 2) / (2 * sigma ** 2)
    gaussian = math.exp(exponent)
    
    return peak_score * gaussian


def asymmetric_scale(value: float, center: float,
                     up_steepness: float, down_steepness: float,
                     out_min: float, out_max: float) -> float:
    """
    Sigmoid với độ dốc khác nhau cho upside/downside.
    
    Args:
        value: Giá trị đầu vào
        center: Điểm giữa
        up_steepness: Độ dốc khi value > center
        down_steepness: Độ dốc khi value < center
        out_min, out_max: Khoảng output
        
    Returns:
        Giá trị smooth trong [out_min, out_max]
        
    Example:
        # Dốc hơn khi giảm, thoải hơn khi tăng
        asymmetric_scale(60, center=50, up_steepness=0.05, down_steepness=0.15, 
                         out_min=0, out_max=100)
    """
    if value >= center:
        steepness = up_steepness
    else:
        steepness = down_steepness
    
    return sigmoid_scale(value, center, steepness, out_min, out_max)


def smooth_step(value: float, edge0: float, edge1: float,
                out_min: float, out_max: float) -> float:
    """
    Hermite interpolation (smoothstep) - even smoother than sigmoid.
    
    Args:
        value: Giá trị đầu vào
        edge0, edge1: Khoảng transition
        out_min, out_max: Khoảng output
        
    Returns:
        Giá trị smooth với derivative = 0 tại edges
    """
    if edge1 == edge0:
        return (out_min + out_max) / 2
    
    # Normalize to 0-1
    t = (value - edge0) / (edge1 - edge0)
    t = max(0, min(1, t))
    
    # Smoothstep: 3t² - 2t³
    smooth = t * t * (3 - 2 * t)
    
    return out_min + smooth * (out_max - out_min)


def zone_score(value: float, zones: list, scores: list) -> float:
    """
    Multi-zone linear interpolation.
    
    Args:
        value: Giá trị đầu vào
        zones: List các ngưỡng, ví dụ [0, 30, 50, 70, 100]
        scores: List các điểm tương ứng, ví dụ [20, 40, 60, 40, 20]
        
    Returns:
        Điểm được interpolate giữa các zone
        
    Example:
        zone_score(40, zones=[0, 30, 50, 70, 100], scores=[20, 40, 60, 40, 20])
        -> interpolate giữa 40 và 60 = 50
    """
    if len(zones) != len(scores) or len(zones) < 2:
        return 50
    
    # Clamp to range
    if value <= zones[0]:
        return scores[0]
    if value >= zones[-1]:
        return scores[-1]
    
    # Find the zone
    for i in range(len(zones) - 1):
        if zones[i] <= value <= zones[i + 1]:
            return linear_scale(value, zones[i], zones[i + 1], 
                               scores[i], scores[i + 1])
    
    return scores[len(scores) // 2]


def slope_adjusted_penalty(raw_penalty: float, slope: float,
                           slope_neutralizer: float = 0.5,
                           min_factor: float = 0.2) -> float:
    """
    Adjust penalty based on indicator slope (rate of change).
    
    Positive slope (momentum rising) reduces penalty.
    Negative slope (momentum slowing) keeps or increases penalty.
    
    Args:
        raw_penalty: Base penalty value (positive number)
        slope: Rate of change of indicator (positive = rising)
        slope_neutralizer: How much positive slope reduces penalty (0.5 = halves at slope=1)
        min_factor: Minimum penalty factor (0.2 = penalty never goes below 20% of original)
        
    Returns:
        Adjusted penalty (0 to raw_penalty), reduced by positive slope
        
    Example:
        # MFI at 80 (penalty=10), but MFI still rising (slope=2)
        slope_adjusted_penalty(10, slope=2.0) -> ~5 (reduced by 50%)
        
        # MFI at 80 (penalty=10), MFI declining (slope=-1)
        slope_adjusted_penalty(10, slope=-1.0) -> 10 (no reduction)
    """
    if raw_penalty <= 0:
        return 0
    
    if slope <= 0:
        # Momentum slowing or reversing: full penalty applies
        return raw_penalty
    
    # Positive slope reduces penalty using sigmoid decay
    # Factor ranges from min_factor to 1.0
    # sigmoid: 1 / (1 + e^(slope * neutralizer))
    decay = 1 / (1 + math.exp(slope * slope_neutralizer))
    
    # Map sigmoid (0.5 -> 0) to factor (min_factor -> 1)
    # At slope=0: decay=0.5, factor=1.0
    # At slope=large: decay->0, factor->min_factor
    factor = min_factor + (1 - min_factor) * (decay * 2)
    factor = max(min_factor, min(1.0, factor))
    
    return raw_penalty * factor


def momentum_consensus_factor(price_slope: float, ma_slope: float,
                               volume_slope: float = 0) -> float:
    """
    Calculate momentum consensus factor (0.0 to 1.5).
    
    When price, MA, and volume all move in same direction,
    the factor is higher (1.0-1.5). When diverged, factor is lower (0.0-0.7).
    
    Args:
        price_slope: Rate of price change
        ma_slope: Rate of MA change
        volume_slope: Rate of volume change (optional)
        
    Returns:
        Consensus factor (0.0 to 1.5)
        
    Example:
        # Price rising, MA rising -> bullish consensus
        momentum_consensus_factor(0.5, 0.3) -> ~1.2
        
        # Price rising but MA flat -> partial consensus
        momentum_consensus_factor(0.5, 0.0) -> ~0.8
    """
    # Base consensus: price and MA alignment
    if price_slope * ma_slope > 0:
        # Same direction
        base = 1.0 + min(0.3, abs(price_slope) * 0.1)
    elif price_slope * ma_slope < 0:
        # Opposite direction
        base = 0.5
    else:
        # One is zero
        base = 0.7
    
    # Volume confirmation (optional)
    if volume_slope != 0:
        if price_slope * volume_slope > 0:
            # Volume confirms price direction
            base *= 1.1
        elif price_slope * volume_slope < 0:
            # Volume diverges from price
            base *= 0.9
    
    return max(0.0, min(1.5, base))


def volatility_adjusted_threshold(base_threshold: float, atr_pct: float,
                                   sensitivity: float = 2.5,
                                   atr_baseline: float = 2.0,
                                   min_adjust: float = -5.0,
                                   max_adjust: float = 10.0) -> float:
    """
    Adjust a fixed threshold based on stock volatility (ATR%).
    
    Higher volatility stocks need higher thresholds to trigger the same signal.
    Lower volatility stocks should trigger earlier.
    
    Args:
        base_threshold: Base threshold value (e.g., 75 for MFI overbought)
        atr_pct: ATR as percentage of price (e.g., 2.0 = 2%)
        sensitivity: How much threshold changes per 1% ATR deviation
        atr_baseline: Baseline ATR% for no adjustment (default 2%)
        min_adjust: Minimum adjustment (e.g., -5)
        max_adjust: Maximum adjustment (e.g., +10)
        
    Returns:
        Adjusted threshold
        
    Example:
        # Base threshold 75, ATR% = 4% (high volatility)
        volatility_adjusted_threshold(75, 4.0) -> 80  # Higher threshold
        
        # Base threshold 75, ATR% = 1% (low volatility)
        volatility_adjusted_threshold(75, 1.0) -> 72.5  # Lower threshold
    """
    # Calculate adjustment based on deviation from baseline
    atr_deviation = atr_pct - atr_baseline
    adjustment = atr_deviation * sensitivity
    
    # Clamp adjustment
    adjustment = max(min_adjust, min(max_adjust, adjustment))
    
    return base_threshold + adjustment


def calculate_tightness_score(bb_width_pct: float, atr_ratio_20: float,
                               ma_convergence_pct: float = 0) -> float:
    """
    Calculate tightness/compression score (0-100).
    
    High tightness often precedes significant moves (breakouts).
    
    Args:
        bb_width_pct: Bollinger Band width as percentage
        atr_ratio_20: Current ATR / 20-day average ATR
        ma_convergence_pct: Distance between MA20 and MA50 as percentage
        
    Returns:
        Tightness score (0-100). Higher = more compressed = potential breakout
        
    Example:
        # Narrow BBands, low ATR, converging MAs
        calculate_tightness_score(4.0, 0.6, 1.0) -> ~80 (high tightness)
        
        # Wide BBands, high ATR
        calculate_tightness_score(12.0, 1.5, 5.0) -> ~30 (low tightness)
    """
    # BB Width component: 4% -> high score, 15% -> low score
    bb_component = linear_scale(bb_width_pct, in_min=4, in_max=15, 
                                out_min=40, out_max=0)
    
    # ATR Ratio component: 0.5 -> high score, 1.5 -> low score
    atr_component = linear_scale(atr_ratio_20, in_min=0.5, in_max=1.5,
                                 out_min=35, out_max=0)
    
    # MA Convergence component: 0% -> high score, 5% -> low score
    ma_component = linear_scale(ma_convergence_pct, in_min=0, in_max=5,
                                out_min=25, out_max=0)
    
    tightness = bb_component + atr_component + ma_component
    return max(0, min(100, tightness))


def detect_volume_exhaustion(volume_ratio: float, volume_ratio_prev: float,
                              rsi: float, price_change: float) -> float:
    """
    Detect volume exhaustion pattern - volume climax followed by decline at extremes.
    
    Volume exhaustion often signals potential reversal.
    
    Args:
        volume_ratio: Current volume / 20-day average
        volume_ratio_prev: Previous bar's volume ratio
        rsi: Current RSI value
        price_change: Price change percentage
        
    Returns:
        Exhaustion score: positive = bullish exhaustion (potential bounce),
                         negative = bearish exhaustion (potential top)
        
    Example:
        # Previous bar had volume spike, current declining, RSI oversold
        detect_volume_exhaustion(1.2, 2.5, 22, -1.5) -> +15 (bullish exhaustion)
    """
    exhaustion_score = 0.0
    
    # Check for climax followed by declining volume
    had_climax = volume_ratio_prev > 2.0
    volume_declining = volume_ratio < volume_ratio_prev * 0.7
    
    if not (had_climax and volume_declining):
        return 0.0
    
    # At extreme (overbought/oversold area)
    if rsi < 30:  # Oversold + volume exhaustion = bullish
        # Selling exhaustion at bottom
        exhaustion_score = linear_scale(rsi, in_min=15, in_max=30,
                                        out_min=18, out_max=8)
    elif rsi > 70:  # Overbought + volume exhaustion = bearish
        # Buying exhaustion at top
        exhaustion_score = -linear_scale(rsi, in_min=70, in_max=85,
                                         out_min=8, out_max=18)
    
    return exhaustion_score


def percentile_to_score(percentile: float, 
                        top_tier_threshold: float = 10,
                        mid_tier_threshold: float = 30,
                        lower_tier_threshold: float = 50) -> float:
    """
    Map percentile rank to leadership score with emphasis on top tiers.
    
    Higher percentiles get disproportionately higher scores to reward
    stocks in the top decile/quartile of relative strength.
    
    Args:
        percentile: Percentile rank (1-99, higher = stronger)
        top_tier_threshold: Threshold for top tier (default 10 = top 10%)
        mid_tier_threshold: Threshold for mid tier (default 30 = top 30%)
        lower_tier_threshold: Threshold for lower tier (default 50 = top 50%)
        
    Returns:
        Leadership score (0-100)
        
    Example:
        percentile_to_score(95) -> ~95 (top 5% = excellent)
        percentile_to_score(80) -> ~70 (top 20% = good)
        percentile_to_score(50) -> ~45 (median = neutral)
        percentile_to_score(25) -> ~25 (bottom quartile = weak)
    """
    # Invert percentile: 99 = top 1%, 1 = bottom 1%
    # Top tier: percentile >= (100 - top_tier_threshold) = top 10% -> 85-100
    # Mid tier: percentile >= (100 - mid_tier_threshold) = top 30% -> 60-85
    # Lower tier: percentile >= (100 - lower_tier_threshold) = top 50% -> 40-60
    # Bottom half: percentile < 50 -> 20-40
    
    top_cutoff = 100 - top_tier_threshold      # 90 for top 10%
    mid_cutoff = 100 - mid_tier_threshold      # 70 for top 30%
    lower_cutoff = 100 - lower_tier_threshold  # 50 for top 50%
    
    if percentile >= top_cutoff:
        # Top tier: 90-99 -> 85-100
        return linear_scale(percentile, in_min=top_cutoff, in_max=99, 
                           out_min=85, out_max=100)
    elif percentile >= mid_cutoff:
        # Mid tier: 70-89 -> 60-85
        return linear_scale(percentile, in_min=mid_cutoff, in_max=top_cutoff,
                           out_min=60, out_max=85)
    elif percentile >= lower_cutoff:
        # Lower tier: 50-69 -> 40-60
        return linear_scale(percentile, in_min=lower_cutoff, in_max=mid_cutoff,
                           out_min=40, out_max=60)
    else:
        # Bottom half: 1-49 -> 20-40
        return linear_scale(percentile, in_min=1, in_max=lower_cutoff,
                           out_min=20, out_max=40)


def calculate_breakout_confidence(
    tightness_score: float,
    volume_ratio: float,
    distance_to_resistance_pct: float,
    clv: float,
    msb_bullish: bool
) -> float:
    """
    Calculate breakout confidence score based on multiple factors.
    
    A high confidence breakout has:
    - High tightness (compression before expansion)
    - Volume surge (institutional interest)
    - Price near/above resistance
    - CLV positive (closing near highs)
    - Bullish market structure break
    
    Args:
        tightness_score: 0-100, from calculate_tightness_score()
        volume_ratio: Current volume / 20-day avg
        distance_to_resistance_pct: % distance to resistance (negative = above)
        clv: Close Location Value (-1 to +1)
        msb_bullish: True if MSB type is BULLISH
        
    Returns:
        Confidence score 0-100
        
    Example:
        calculate_breakout_confidence(75, 2.0, -1.5, 0.8, True) -> ~85 (high confidence)
        calculate_breakout_confidence(40, 1.2, 5.0, 0.3, False) -> ~25 (low confidence)
    """
    confidence = 0.0
    
    # Factor 1: Tightness (30%)
    # High tightness = compression precedes breakout
    tightness_component = sigmoid_scale(tightness_score, center=50, steepness=0.08,
                                        out_min=0, out_max=30)
    
    # Factor 2: Volume surge (25%)
    # 1.5x = moderate, 2.5x = strong breakout volume
    volume_component = sigmoid_scale(volume_ratio, center=1.5, steepness=1.5,
                                     out_min=0, out_max=25)
    
    # Factor 3: Price position (20%)
    # Near or above resistance = higher confidence
    # distance_to_resistance_pct: -2% (above) to +5% (below)
    position_component = sigmoid_scale(-distance_to_resistance_pct, center=0, steepness=0.5,
                                       out_min=0, out_max=20)
    
    # Factor 4: CLV (15%)
    # Closing near high = bullish conviction
    clv_component = linear_scale(clv, in_min=-0.5, in_max=1.0, out_min=0, out_max=15)
    
    # Factor 5: Structure confirmation (10%)
    structure_component = 10.0 if msb_bullish else 0.0
    
    confidence = (tightness_component + volume_component + position_component + 
                  clv_component + structure_component)
    
    return max(0, min(100, confidence))


# =============================================================================
# STAGE ANALYSIS WHIPSAW PREVENTION
# =============================================================================

def calculate_stage_probability(ma_slope: float, price_vs_ma_pct: float,
                                  atr_pct: float = 2.0,
                                  poc_slope: float = 0.0) -> dict:
    """
    Tính xác suất thuộc về mỗi stage dựa trên smooth transitions.
    
    Thay vì hard boundary như:
        if ma_slope > 0.1 → Stage 2
    
    Dùng smooth_step để tính probability gradient:
        probability = smooth_step(ma_slope, edge0=0.05, edge1=0.15, 0, 1)
    
    Args:
        ma_slope: MA150 slope (% per week)
        price_vs_ma_pct: Price distance from MA150 (%)
        atr_pct: ATR percentage for volatility adjustment
        poc_slope: POC slope (falling POC = distribution, boosts Stage 3)
        
    Returns:
        Dict[int, float]: {1: prob, 2: prob, 3: prob, 4: prob}
        
    Example:
        calculate_stage_probability(0.08, 5.0) -> {1: 0.3, 2: 0.6, 3: 0.1, 4: 0.0}
    """
    # Adjust thresholds based on volatility
    slope_flat = volatility_adjusted_threshold(0.1, atr_pct, sensitivity=0.025)
    slope_strong = volatility_adjusted_threshold(0.15, atr_pct, sensitivity=0.04)
    
    # === Stage 2 Probability (ADVANCING) ===
    # Rising MA + price above MA
    stage_2_prob = 0.0
    if price_vs_ma_pct > 0:
        # ma_slope from slope_flat/2 to slope_strong: probability 0 → 1
        stage_2_prob = smooth_step(ma_slope, 
                                   edge0=slope_flat * 0.5, 
                                   edge1=slope_strong,
                                   out_min=0, out_max=1)
    
    # === Stage 4 Probability (DECLINING) ===
    # Falling MA + price below MA
    stage_4_prob = 0.0
    if price_vs_ma_pct < 0:
        # Negative slope from -slope_flat/2 to -slope_strong
        stage_4_prob = smooth_step(-ma_slope,
                                   edge0=slope_flat * 0.5,
                                   edge1=slope_strong,
                                   out_min=0, out_max=1)
    
    # === Stage 1 Probability (BASING) ===
    # Flat MA + price near MA
    # Peak at ma_slope = 0, decays as slope increases
    slope_flatness = bell_curve(ma_slope, optimal=0, sigma=slope_flat, peak_score=1.0)
    price_nearness = bell_curve(price_vs_ma_pct, optimal=0, sigma=5.0, peak_score=1.0)
    stage_1_prob = slope_flatness * price_nearness
    
    # === Stage 3 Probability (TOPPING) ===
    # MA flattening after uptrend, price still high
    stage_3_prob = 0.0
    if 0 < ma_slope < slope_flat and price_vs_ma_pct > -5:
        # Transition zone: slope decreasing toward 0
        slope_declining = smooth_step(ma_slope, 
                                       edge0=slope_flat,
                                       edge1=0,
                                       out_min=0, out_max=1)
        price_still_high = smooth_step(price_vs_ma_pct,
                                        edge0=-5,
                                        edge1=10,
                                        out_min=0, out_max=1)
        stage_3_prob = slope_declining * price_still_high
    
    # POC slope boost: falling POC = distribution → higher Stage 3 prob
    if poc_slope < -0.02:
        poc_boost = smooth_step(-poc_slope, edge0=0.02, edge1=0.08,
                                out_min=0, out_max=0.25)
        stage_3_prob = min(1.0, stage_3_prob + poc_boost)
    
    # Normalize (optional - probabilities don't need to sum to 1)
    return {
        1: round(max(0, min(1, stage_1_prob)), 3),
        2: round(max(0, min(1, stage_2_prob)), 3),
        3: round(max(0, min(1, stage_3_prob)), 3),
        4: round(max(0, min(1, stage_4_prob)), 3)
    }


def stage_with_hysteresis(raw_stage: int, previous_stage: int,
                          confidence: float,
                          previous_confirmed: bool = False,
                          min_confidence_to_switch: float = 65.0,
                          min_confidence_to_exit: float = 55.0) -> tuple:
    """
    Apply hysteresis để tránh stage flip-flop.
    
    Hysteresis logic:
    - Để VÀO stage mới: cần confidence >= min_confidence_to_switch (65%)
    - Để RA khỏi stage đã confirmed: cần confidence >= min_confidence_to_exit (55%)
    - Buffer zone: nếu confidence thấp, giữ stage cũ
    
    Args:
        raw_stage: Stage mới được detect (1-4)
        previous_stage: Stage từ lần tính trước
        confidence: Confidence score (0-100) của raw_stage
        previous_confirmed: Stage trước đã được confirmed chưa
        min_confidence_to_switch: Ngưỡng confidence để chuyển sang stage mới
        min_confidence_to_exit: Ngưỡng confidence để thoát stage đã confirmed
        
    Returns:
        tuple: (final_stage, should_switch, reason)
        - final_stage: Stage cuối cùng sau khi apply hysteresis
        - should_switch: True nếu stage thay đổi
        - reason: Lý do quyết định
        
    Example:
        # Confidence thấp → giữ stage cũ
        stage_with_hysteresis(4, 2, 50) -> (2, False, 'LOW_CONFIDENCE')
        
        # Confidence cao → cho phép switch
        stage_with_hysteresis(4, 2, 75) -> (4, True, 'HIGH_CONFIDENCE_SWITCH')
    """
    # Same stage → no decision needed
    if raw_stage == previous_stage:
        return (raw_stage, False, 'SAME_STAGE')
    
    # First call (no previous) → accept raw stage
    if previous_stage == 0:
        return (raw_stage, True, 'INITIAL')
    
    # Previous stage was confirmed → HARDER to exit (need higher threshold)
    if previous_confirmed:
        if confidence >= min_confidence_to_switch:
            return (raw_stage, True, 'HIGH_CONFIDENCE_SWITCH')
        else:
            return (previous_stage, False, 'CONFIRMED_HOLD')
    else:
        # Previous stage not confirmed → EASIER to change (lower threshold)
        if confidence >= min_confidence_to_exit:
            return (raw_stage, True, 'UNCONFIRMED_SWITCH')
        else:
            return (previous_stage, False, 'LOW_CONFIDENCE')


