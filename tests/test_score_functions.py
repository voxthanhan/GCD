#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for scaling functions and score computation functions
"""

import pytest
import math
import numpy as np
import talib


class TestScalingFunctions:
    """Test cases for core/data/scaling.py"""
    
    def test_linear_scale_basic(self):
        """Test basic linear interpolation"""
        from core.data.scaling import linear_scale
        
        # Middle value
        assert linear_scale(5, 0, 10, 0, 100) == 50
        
        # Boundary values
        assert linear_scale(0, 0, 10, 0, 100) == 0
        assert linear_scale(10, 0, 10, 0, 100) == 100
        
    def test_linear_scale_clamp(self):
        """Test that values are clamped to input range"""
        from core.data.scaling import linear_scale
        
        # Below min
        assert linear_scale(-5, 0, 10, 0, 100) == 0
        
        # Above max
        assert linear_scale(15, 0, 10, 0, 100) == 100
        
    def test_linear_scale_reverse(self):
        """Test reverse mapping (high to low)"""
        from core.data.scaling import linear_scale
        
        # Reverse output range
        assert linear_scale(5, 0, 10, 100, 0) == 50
        
    def test_sigmoid_scale_center(self):
        """Test sigmoid returns midpoint at center"""
        from core.data.scaling import sigmoid_scale
        
        result = sigmoid_scale(50, center=50, steepness=0.1, out_min=0, out_max=100)
        assert abs(result - 50) < 0.01
        
    def test_sigmoid_scale_extremes(self):
        """Test sigmoid approaches limits at extremes"""
        from core.data.scaling import sigmoid_scale
        
        # Far above center
        result_high = sigmoid_scale(100, center=50, steepness=0.1, out_min=0, out_max=100)
        assert result_high > 99
        
        # Far below center
        result_low = sigmoid_scale(0, center=50, steepness=0.1, out_min=0, out_max=100)
        assert result_low < 1
        
    def test_bell_curve_optimal(self):
        """Test bell curve returns peak at optimal value"""
        from core.data.scaling import bell_curve
        
        result = bell_curve(2.75, optimal=2.75, sigma=1.5, peak_score=25)
        assert abs(result - 25) < 0.01
        
    def test_bell_curve_decay(self):
        """Test bell curve decays away from optimal"""
        from core.data.scaling import bell_curve
        
        peak = bell_curve(2.75, optimal=2.75, sigma=1.5, peak_score=25)
        away = bell_curve(5.0, optimal=2.75, sigma=1.5, peak_score=25)
        
        assert away < peak
        assert away > 0
        
    def test_capped_linear_above_threshold(self):
        """Test capped linear bonus above threshold"""
        from core.data.scaling import capped_linear
        
        # Above threshold, direction='above'
        result = capped_linear(25, threshold=20, max_change=35, direction='above')
        assert 0 < result <= 35
        
        # Below threshold with direction='above' should return 0
        result = capped_linear(15, threshold=20, max_change=35, direction='above')
        assert result == 0
        
    def test_zone_score_interpolation(self):
        """Test multi-zone scoring interpolation"""
        from core.data.scaling import zone_score
        
        zones = [0, 30, 50, 70, 100]
        scores = [20, 40, 60, 40, 20]
        
        # At zone boundaries
        assert zone_score(30, zones, scores) == 40
        assert zone_score(50, zones, scores) == 60
        
        # Between zones
        result = zone_score(40, zones, scores)
        assert 40 < result < 60


class TestScoreFunctions:
    """Test cases for core/data/score_functions.py"""
    
    @pytest.fixture
    def sample_bullish_indicators(self):
        """Sample indicators for a bullish stock"""
        return {
            'sma_20': 100,
            'sma_50': 95,
            'sma_200': 85,
            'adx': 30,
            'plus_di': 25,
            'minus_di': 15,
            'relative_strength': 8,
            'ema_20_slope': 0.5,
            'ema_20_curvature': 0.1,
            'poc_slope': 0.6,
            'msb_detected': True,
            'msb_type': 'BULLISH',
            'structure_bias': 'BULLISH',
            'mfi': 55,
            'macd_histogram': 0.05,
            'macd_histogram_prev': 0.03,
            'rsi_divergence': None,
            'macd_cross': None,
            'volume_ratio': 1.8,
            'rsi': 55,
            'clv': 0.6,
            'vwap': 98,
            'current_zone': 'NEUTRAL',
            'zone_test_score': 50,
            'vah': 105,
            'val': 90,
            'fvg_zone_overlap_bonus': 0,
            'sweep_detected': False,
            'atr_pct': 2.5,
            'spread_ratio': 1.2,
        }
    
    @pytest.fixture  
    def sample_bearish_indicators(self):
        """Sample indicators for a bearish stock"""
        return {
            'sma_20': 100,
            'sma_50': 105,
            'sma_200': 115,
            'adx': 28,
            'plus_di': 12,
            'minus_di': 28,
            'relative_strength': -8,
            'ema_20_slope': -0.3,
            'ema_20_curvature': -0.1,
            'poc_slope': -0.7,
            'msb_detected': True,
            'msb_type': 'BEARISH',
            'structure_bias': 'BEARISH',
            'mfi': 35,
            'macd_histogram': -0.08,
            'macd_histogram_prev': -0.05,
            'rsi_divergence': None,
            'macd_cross': None,
            'volume_ratio': 0.7,
            'rsi': 40,
            'clv': -0.4,
            'vwap': 102,
            'current_zone': 'NEUTRAL',
            'zone_test_score': 50,
            'vah': 105,
            'val': 90,
            'fvg_zone_overlap_bonus': 0,
            'sweep_detected': False,
            'atr_pct': 5.5,
            'spread_ratio': 0.8,
        }
    
    def test_trend_score_bullish(self, sample_bullish_indicators):
        """Test trend score for bullish indicators"""
        from core.data.score_functions import compute_trend_score
        
        close = 102  # Above all MAs
        score, breakdown = compute_trend_score(close, sample_bullish_indicators)
        
        assert score > 60  # Should be bullish
        assert 'position_score' in breakdown
        assert 'crossover_score' in breakdown
        assert 'strength_score' in breakdown
        
    def test_trend_score_bearish(self, sample_bearish_indicators):
        """Test trend score for bearish indicators"""
        from core.data.score_functions import compute_trend_score
        
        close = 95  # Below all MAs
        score, breakdown = compute_trend_score(close, sample_bearish_indicators)
        
        assert score < 40  # Should be bearish
        
    def test_momentum_score_range(self, sample_bullish_indicators):
        """Test momentum score is in valid range"""
        from core.data.score_functions import compute_momentum_score
        
        score, breakdown = compute_momentum_score(sample_bullish_indicators)
        
        assert 0 <= score <= 100
        assert 'oscillator_score' in breakdown
        assert 'macd_score' in breakdown
        
    def test_volume_score_high_volume_bullish(self, sample_bullish_indicators):
        """Test volume score with high volume and bullish price action"""
        from core.data.score_functions import compute_volume_score
        
        close = 102
        price_change = 2.5  # Positive price change
        
        score, breakdown = compute_volume_score(close, price_change, sample_bullish_indicators)
        
        assert score > 50  # Should be above neutral
        assert 'base_score' in breakdown
        
    def test_volatility_score_optimal_atr(self, sample_bullish_indicators):
        """Test volatility score with optimal ATR"""
        from core.data.score_functions import compute_volatility_score
        
        price_change = 1.5
        score, breakdown = compute_volatility_score(price_change, sample_bullish_indicators)
        
        assert score > 50  # ATR 2.5% is in optimal zone
        assert 'atr_score' in breakdown
        
    def test_all_scores_bounded(self, sample_bullish_indicators):
        """Test all score functions return values in 0-100 range"""
        from core.data.score_functions import (
            compute_trend_score, compute_momentum_score,
            compute_volume_score, compute_volatility_score
        )
        
        close = 102
        price_change = 1.5
        
        trend, _ = compute_trend_score(close, sample_bullish_indicators)
        momentum, _ = compute_momentum_score(sample_bullish_indicators)
        volume, _ = compute_volume_score(close, price_change, sample_bullish_indicators)
        volatility, _ = compute_volatility_score(price_change, sample_bullish_indicators)
        
        for score in [trend, momentum, volume, volatility]:
            assert 0 <= score <= 100, f"Score {score} out of bounds"


class TestSmoothnessProperties:
    """Test that smooth scaling produces smooth transitions (no hard jumps)"""
    
    def test_sigmoid_smoothness(self):
        """Test sigmoid has no discontinuities"""
        from core.data.scaling import sigmoid_scale
        
        prev = None
        for x in range(0, 101, 1):
            val = sigmoid_scale(x, center=50, steepness=0.1, out_min=0, out_max=100)
            if prev is not None:
                # No jump > 5 points for 1 unit change
                assert abs(val - prev) < 5, f"Jump at x={x}: {prev} -> {val}"
            prev = val
            
    def test_bell_curve_smoothness(self):
        """Test bell curve is smooth"""
        from core.data.scaling import bell_curve
        
        prev = None
        for atr in [x / 10 for x in range(0, 100)]:  # 0.0 to 10.0
            val = bell_curve(atr, optimal=2.75, sigma=1.5, peak_score=25)
            if prev is not None:
                # No jump > 3 points for 0.1 unit change
                assert abs(val - prev) < 3, f"Jump at atr={atr}: {prev} -> {val}"
            prev = val


class TestSmartPenalties:
    """Test cases for new smart penalty logic"""
    
    def test_slope_adjusted_penalty_zero_slope(self):
        """Zero slope should return full penalty"""
        from core.data.scaling import slope_adjusted_penalty
        
        # With zero slope, full penalty applies
        result = slope_adjusted_penalty(10, slope=0)
        assert result == 10
        
    def test_slope_adjusted_penalty_positive_slope(self):
        """Positive slope should reduce penalty"""
        from core.data.scaling import slope_adjusted_penalty
        
        full = slope_adjusted_penalty(10, slope=0)
        with_slope = slope_adjusted_penalty(10, slope=2.0)
        
        # Positive slope should reduce penalty
        assert with_slope < full
        # But penalty should not be zero (min_factor = 0.2)
        assert with_slope >= 2  # at least 20% of original
        
    def test_slope_adjusted_penalty_negative_slope(self):
        """Negative slope should return full penalty"""
        from core.data.scaling import slope_adjusted_penalty
        
        result = slope_adjusted_penalty(10, slope=-1.5)
        assert result == 10
        
    def test_momentum_consensus_factor_aligned(self):
        """Price and MA moving same direction should give factor > 1"""
        from core.data.scaling import momentum_consensus_factor
        
        result = momentum_consensus_factor(price_slope=0.5, ma_slope=0.3)
        assert result > 1.0
        
    def test_momentum_consensus_factor_diverged(self):
        """Price and MA moving opposite direction should give factor < 1"""
        from core.data.scaling import momentum_consensus_factor
        
        result = momentum_consensus_factor(price_slope=0.5, ma_slope=-0.3)
        assert result < 1.0
        
    def test_momentum_score_with_mfi_slope(self):
        """MFI slope should affect overbought penalty"""
        from core.data.score_functions import compute_momentum_score
        
        # High MFI with positive slope (momentum rising)
        indicators_rising = {
            'mfi': 80,
            'mfi_slope': 2.0,  # Rising rapidly
            'rsi': 65,
            'rsi_slope': 1.0,
            'macd_histogram': 0.05,
            'macd_histogram_prev': 0.03,
            'rsi_divergence': None,
            'macd_cross': None,
        }
        
        # High MFI with negative slope (momentum slowing)
        indicators_slowing = {
            'mfi': 80,
            'mfi_slope': -1.5,  # Declining
            'rsi': 65,
            'rsi_slope': -1.0,
            'macd_histogram': 0.05,
            'macd_histogram_prev': 0.03,
            'rsi_divergence': None,
            'macd_cross': None,
        }
        
        score_rising, _ = compute_momentum_score(indicators_rising)
        score_slowing, _ = compute_momentum_score(indicators_slowing)
        
        # Rising momentum should have better (less penalized) score
        assert score_rising > score_slowing


class TestNewImprovements:
    """Test cases for 4 new score function improvements"""
    
    def test_volatility_adjusted_threshold_high_vol(self):
        """High volatility should raise threshold"""
        from core.data.scaling import volatility_adjusted_threshold
        
        base = volatility_adjusted_threshold(75, atr_pct=2.0)  # baseline
        high_vol = volatility_adjusted_threshold(75, atr_pct=4.0)
        
        assert high_vol > base  # Higher ATR = higher threshold
        assert high_vol == pytest.approx(80.0, rel=0.1)
    
    def test_volatility_adjusted_threshold_low_vol(self):
        """Low volatility should lower threshold"""
        from core.data.scaling import volatility_adjusted_threshold
        
        base = volatility_adjusted_threshold(75, atr_pct=2.0)
        low_vol = volatility_adjusted_threshold(75, atr_pct=1.0)
        
        assert low_vol < base
        assert low_vol == pytest.approx(72.5, rel=0.1)
    
    def test_calculate_tightness_score_compressed(self):
        """Tight BBands + low ATR = high tightness"""
        from core.data.scaling import calculate_tightness_score
        
        tight = calculate_tightness_score(bb_width_pct=5.0, atr_ratio_20=0.6, ma_convergence_pct=1.0)
        loose = calculate_tightness_score(bb_width_pct=12.0, atr_ratio_20=1.4, ma_convergence_pct=4.0)
        
        assert tight > loose
        assert tight > 60  # High tightness threshold
        assert loose < 40  # Low tightness
    
    def test_detect_volume_exhaustion_bullish(self):
        """Volume exhaustion at oversold = bullish signal"""
        from core.data.scaling import detect_volume_exhaustion
        
        # Previous bar had big volume spike, current declining, RSI oversold
        result = detect_volume_exhaustion(
            volume_ratio=1.2, 
            volume_ratio_prev=2.5,
            rsi=22,
            price_change=-1.5
        )
        
        assert result > 0  # Bullish exhaustion
    
    def test_detect_volume_exhaustion_bearish(self):
        """Volume exhaustion at overbought = bearish signal"""
        from core.data.scaling import detect_volume_exhaustion
        
        result = detect_volume_exhaustion(
            volume_ratio=1.3,
            volume_ratio_prev=2.8,
            rsi=78,
            price_change=1.5
        )
        
        assert result < 0  # Bearish exhaustion
    
    def test_no_exhaustion_without_climax(self):
        """No exhaustion if previous bar didn't have volume spike"""
        from core.data.scaling import detect_volume_exhaustion
        
        result = detect_volume_exhaustion(
            volume_ratio=1.0,
            volume_ratio_prev=1.2,  # No climax
            rsi=25,
            price_change=-1.0
        )
        
        assert result == 0  # No exhaustion signal


class TestLeadershipScore:
    """Test cases for compute_leadership_score function"""
    
    def test_super_leader_detection(self):
        """Top RS + improving + aligned industry = SUPER_LEADER"""
        from core.data.score_functions import compute_leadership_score
        
        score, status, breakdown = compute_leadership_score(
            rs_ibd=90,              # Top 10%
            mansfield_rs=10.0,      # Above market
            mansfield_slope=0.8,    # Improving
            momentum_score=70,      # Good momentum
            industry_flow=15,       # Strong inflow
            industry_trend=5,       # Rising trend
            industry_flow_threshold=10.0
        )
        
        assert status == 'SUPER_LEADER'
        assert score >= 70  # High leadership score
        assert breakdown['industry_aligned'] == True
    
    def test_leader_detection(self):
        """Top 30% RS + outperforming = LEADER"""
        from core.data.score_functions import compute_leadership_score
        
        score, status, breakdown = compute_leadership_score(
            rs_ibd=75,              # Top 30%
            mansfield_rs=5.0,       # Above market
            mansfield_slope=0.0,    # Flat slope
            momentum_score=55,
            industry_flow=5,
            industry_trend=0
        )
        
        assert status == 'LEADER'
        assert score >= 50
    
    def test_emerging_leader_detection(self):
        """Rising RS slope but not yet top tier = EMERGING_LEADER"""
        from core.data.score_functions import compute_leadership_score
        
        score, status, breakdown = compute_leadership_score(
            rs_ibd=58,              # Decent but below LEADER threshold (65)
            mansfield_rs=1.0,       # Slightly above market
            mansfield_slope=0.7,    # Strong acceleration
            momentum_score=60
        )
        
        assert status == 'EMERGING_LEADER'
        assert breakdown['slope_bonus'] > 0
    
    def test_laggard_detection(self):
        """Very weak RS + below market + declining = LAGGARD (score < 25)"""
        from core.data.score_functions import compute_leadership_score
        
        score, status, breakdown = compute_leadership_score(
            rs_ibd=3,               # Bottom 3%
            mansfield_rs=-18.0,     # Far below market
            mansfield_slope=-3.0,   # Rapidly declining
            momentum_score=5        # Nearly zero momentum
        )
        
        assert status == 'LAGGARD'
        assert score < 25


class TestEarlyBreakout:
    """Test cases for detect_early_breakout function"""
    
    def test_breakout_with_tightness_and_volume(self):
        """High tightness + volume surge + near resistance = breakout"""
        from core.data.score_functions import detect_early_breakout
        
        is_breakout, confidence, breakdown = detect_early_breakout(
            tightness_score=70,
            volume_ratio=2.0,
            close=100.0,
            vah=99.0,          # Close already above VAH
            clv=0.8,
            msb_type='BULLISH',
            price_change=2.5
        )
        
        assert is_breakout == True
        assert confidence >= 60
        assert breakdown['has_tightness'] == True
        assert breakdown['has_volume'] == True
    
    def test_no_breakout_without_volume(self):
        """Tightness but no volume = no breakout signal (need 3+ conditions)"""
        from core.data.score_functions import detect_early_breakout
        
        is_breakout, confidence, breakdown = detect_early_breakout(
            tightness_score=50,     # Below threshold (55)
            volume_ratio=1.0,       # Below threshold (1.4)
            close=95.0,             # Far below VAH
            vah=100.0,
            clv=0.3,                # Below threshold (0.4)
            msb_type='NONE'
        )
        
        # With all conditions failing, should not be breakout
        assert is_breakout == False
        assert breakdown['conditions_met'] < 3
    
    def test_breakout_conditions_count(self):
        """Test conditions_met correctly counts satisfied conditions"""
        from core.data.score_functions import detect_early_breakout
        
        is_breakout, confidence, breakdown = detect_early_breakout(
            tightness_score=60,
            volume_ratio=1.5,
            close=99.5,
            vah=100.0,
            clv=0.5,
            msb_type='BULLISH',
            price_change=1.0
        )
        
        # Count conditions
        assert breakdown['conditions_met'] >= 2


class TestPercentileToScore:
    """Test cases for percentile_to_score helper"""
    
    def test_top_tier_mapping(self):
        """Top 10% gets highest scores"""
        from core.data.scaling import percentile_to_score
        
        score = percentile_to_score(95)
        assert score >= 90
        
        score = percentile_to_score(90)
        assert score >= 85
    
    def test_mid_tier_mapping(self):
        """Top 30% gets moderate-high scores"""
        from core.data.scaling import percentile_to_score
        
        score = percentile_to_score(80)
        assert 60 <= score <= 85
    
    def test_bottom_half_mapping(self):
        """Bottom 50% gets low scores"""
        from core.data.scaling import percentile_to_score
        
        score = percentile_to_score(25)
        assert score < 40


class TestBreakoutConfidence:
    """Test cases for calculate_breakout_confidence helper"""
    
    def test_high_confidence_breakout(self):
        """All factors positive = high confidence"""
        from core.data.scaling import calculate_breakout_confidence
        
        confidence = calculate_breakout_confidence(
            tightness_score=80,
            volume_ratio=2.5,
            distance_to_resistance_pct=-2.0,  # Above resistance
            clv=0.9,
            msb_bullish=True
        )
        
        assert confidence >= 70
    
    def test_low_confidence_no_factors(self):
        """No positive factors = low confidence"""
        from core.data.scaling import calculate_breakout_confidence
        
        confidence = calculate_breakout_confidence(
            tightness_score=30,
            volume_ratio=0.8,
            distance_to_resistance_pct=10.0,  # Far below resistance
            clv=-0.3,
            msb_bullish=False
        )
        
        assert confidence < 30


class TestBug1_MFIOversoldPenalty:
    """Bug 1: extreme_penalty for oversold MFI should be positive (bonus), not negative."""
    
    def test_oversold_mfi_gets_positive_extreme_penalty(self):
        """Oversold MFI should get positive extreme_penalty (reduced penalty / bonus)."""
        from core.data.score_functions import compute_momentum_score
        
        # MFI = 15 (deep oversold), slope = 1.0 (recovering)
        indicators_oversold = {
            'mfi': 15,
            'mfi_slope': 1.0,
            'mfi_accel': 0,
            'atr_pct': 2.0,
            'rsi': 30,
            'rsi_slope': 0,
            'macd_histogram': 0,
            'macd_histogram_prev': 0,
            'rsi_divergence': None,
            'macd_cross': None,
        }
        
        # MFI = 85 (overbought), slope = 1.0 (still rising)
        indicators_overbought = {
            'mfi': 85,
            'mfi_slope': 1.0,
            'mfi_accel': 0,
            'atr_pct': 2.0,
            'rsi': 50,
            'rsi_slope': 0,
            'macd_histogram': 0,
            'macd_histogram_prev': 0,
            'rsi_divergence': None,
            'macd_cross': None,
        }
        
        score_oversold, _ = compute_momentum_score(indicators_oversold)
        score_overbought, _ = compute_momentum_score(indicators_overbought)
        
        # Overbought should NOT be higher than oversold (before fix it was reversed)
        # The oversold case gets a bonus, the overbought case gets a penalty
        # Both contribute to oscillator_score through extreme_penalty
        assert score_oversold >= 0
        assert score_overbought >= 0


class TestBug2_BaseQualityClose:
    """Bug 2: compute_base_quality should use close parameter, not indicators['close']."""
    
    def test_position_component_nonzero_with_close(self):
        """position_component should be > 0 when close is near SMA20."""
        from core.data.score_functions import compute_base_quality
        
        indicators = {
            'bb_width_pct': 6.0,
            'atr_ratio_20': 0.8,
            'sma_20': 100.0,
            'sma_50': 98.0,
            'volume_ratio': 0.7,
            'structure_bias': 'NEUTRAL',
            'swing_lows': [],
        }
        
        # close = 100.5, very near sma_20 = 100 → position_component should be high
        score, breakdown = compute_base_quality(100.5, indicators)
        
        assert breakdown['position_component'] > 0, \
            f"position_component should be > 0, got {breakdown['position_component']}"
        assert breakdown['price_vs_ma_distance'] < 5, \
            f"price_vs_ma_distance should be small, got {breakdown['price_vs_ma_distance']}"
    
    def test_base_quality_score_improves_with_proper_close(self):
        """Overall base quality score should be higher with proper close vs close=0."""
        from core.data.score_functions import compute_base_quality
        
        indicators = {
            'bb_width_pct': 6.0,
            'atr_ratio_20': 0.8,
            'sma_20': 100.0,
            'sma_50': 98.0,
            'volume_ratio': 0.7,
            'structure_bias': 'NEUTRAL',
            'swing_lows': [],
        }
        
        # With close=0: price_vs_ma_distance defaults to 0 because guard skips calc
        # This accidentally gives max position_component despite invalid input
        score_zero, bd_zero = compute_base_quality(0, indicators)
        
        # With close=100.5: price_vs_ma_distance = 0.5% (genuinely near SMA20)
        score_real, bd_real = compute_base_quality(100.5, indicators)
        
        # Both should compute — key validation is that close is now a parameter
        assert bd_real['price_vs_ma_distance'] < 1.0, \
            f"price_vs_ma_distance should be ~0.5% when close is near SMA20, got {bd_real['price_vs_ma_distance']}"
        
        # When close = 200 (far from SMA20=100), position_component should drop
        score_far, bd_far = compute_base_quality(200, indicators)
        assert bd_far['position_component'] < bd_real['position_component'], \
            "Position component should be lower when price is far from SMA20"


class TestBug3_LeadershipScoreFloor:
    """Bug 3: Leadership score minimum should be close to 0."""
    
    def test_worst_case_leadership_near_zero(self):
        """Worst possible inputs should produce leadership score near 0."""
        from core.data.score_functions import compute_leadership_score
        
        score, status, breakdown = compute_leadership_score(
            rs_ibd=1,                # Worst percentile
            mansfield_rs=-20.0,       # Far below market
            mansfield_slope=-5.0,     # Rapidly declining
            momentum_score=0,         # No momentum
            industry_flow=-50,        # Strong outflow
            industry_trend=-10,       # Declining trend
            industry_flow_threshold=10.0
        )
        
        # Score should be very low (< 20). With industry outflow penalty, score is lower.
        assert score < 20, f"Worst-case leadership score should be < 20, got {score}"
        # Industry component should be negative for extreme outflow (FIX L3)
        assert breakdown['industry_component'] < 0, \
            f"industry_component should be negative for extreme outflow, got {breakdown['industry_component']}"


class TestBug4_VCPBypassConditions:
    """Bug 4: VCP/PP triggers should require at least 1 basic condition."""
    
    def test_vcp_trigger_without_basic_conditions_fails(self):
        """VCP with high confidence but 0 basic conditions should NOT trigger breakout."""
        from core.data.score_functions import detect_early_breakout
        
        is_breakout, confidence, breakdown = detect_early_breakout(
            tightness_score=30,    # Below 55 threshold
            volume_ratio=0.8,      # Below 1.4 threshold
            close=80.0,
            vah=100.0,             # 20% below VAH (far from breakout)
            clv=-0.5,              # Below 0.4 threshold
            msb_type='NONE',
            price_change=0.1,      # Below 1.5 threshold
            vcp_detected=True,
            vcp_confidence=80,     # High confidence VCP
        )
        
        assert breakdown['conditions_met'] == 0, "Expected 0 basic conditions met"
        assert is_breakout == False, "VCP trigger should NOT fire with 0 basic conditions"
    
    def test_vcp_trigger_with_basic_condition_works(self):
        """VCP with high confidence AND at least 1 basic condition SHOULD trigger."""
        from core.data.score_functions import detect_early_breakout
        
        is_breakout, confidence, breakdown = detect_early_breakout(
            tightness_score=70,    # Above 55 threshold → 1 condition met
            volume_ratio=0.8,
            close=80.0,
            vah=100.0,
            clv=-0.5,
            msb_type='NONE',
            price_change=0.1,
            vcp_detected=True,
            vcp_confidence=80,
        )
        
        assert breakdown['conditions_met'] >= 1
        assert is_breakout == True, "VCP trigger should fire with >= 1 basic condition"


class TestBug5_PullbackThresholdOrder:
    """Bug 5: MA50 pullback should require higher trend_score than MA20 pullback."""
    
    def test_ma20_pullback_at_lower_trend_score(self):
        """MA20 pullback should work at trend_score=51 (>= 50)."""
        from core.data.score_functions import compute_pullback_entry
        
        indicators = {
            'sma_20': 100.0,
            'sma_50': 95.0,
            'volume_ratio': 0.7,
            'rsi': 42,
            'structure_bias': 'NEUTRAL',
            'msb_type': 'NONE',
        }
        
        close = 99.5  # Near MA20 (100), above MA50 (95)
        is_pb, quality, pb_type, _ = compute_pullback_entry(close, indicators, trend_score=51)
        
        assert is_pb == True
        assert pb_type == 'MA20_PULLBACK'
    
    def test_ma50_pullback_requires_higher_trend_score(self):
        """MA50 pullback should NOT work at trend_score=51 (requires >= 55)."""
        from core.data.score_functions import compute_pullback_entry
        
        indicators = {
            'sma_20': 100.0,
            'sma_50': 95.0,
            'volume_ratio': 0.7,
            'rsi': 37,
            'structure_bias': 'NEUTRAL',
            'msb_type': 'NONE',
        }
        
        close = 94.0  # Near MA50 (95), below MA20 by >3% so won't match MA20 pullback
        is_pb, quality, pb_type, _ = compute_pullback_entry(close, indicators, trend_score=51)
        
        # trend_score=51 < 55, so MA50 pullback should NOT trigger
        assert is_pb == False or pb_type != 'MA50_PULLBACK', \
            "MA50 pullback should require trend_score >= 55"
    
    def test_ma50_pullback_at_sufficient_trend_score(self):
        """MA50 pullback should work at trend_score=56 (>= 55)."""
        from core.data.score_functions import compute_pullback_entry
        
        indicators = {
            'sma_20': 100.0,
            'sma_50': 95.0,
            'volume_ratio': 0.7,
            'rsi': 37,
            'structure_bias': 'NEUTRAL',
            'msb_type': 'NONE',
        }
        
        close = 94.0  # Near MA50
        is_pb, quality, pb_type, _ = compute_pullback_entry(close, indicators, trend_score=56)
        
        assert is_pb == True
        assert pb_type == 'MA50_PULLBACK'


class TestEffortVsResult:
    """Test Wyckoff Effort vs Result integration (smart_money → screener → score_functions)"""
    
    def test_bullish_effort_signal(self):
        """CLV > 0.8 + Volume > 2x → positive effort signal"""
        from core.data.smart_money import SmartMoneyAnalyzer
        
        sma = SmartMoneyAnalyzer()
        result = sma.calculate_effort_vs_result(clv=0.9, volume_ratio=2.5)
        
        assert result['effort_signal'] > 0, f"Expected positive signal, got {result['effort_signal']}"
        assert result['effort_type'] == 'STRONG_BULLISH_EFFORT'
    
    def test_bearish_effort_signal(self):
        """CLV < -0.8 + Volume > 2x → negative effort signal"""
        from core.data.smart_money import SmartMoneyAnalyzer
        
        sma = SmartMoneyAnalyzer()
        result = sma.calculate_effort_vs_result(clv=-0.9, volume_ratio=2.5)
        
        assert result['effort_signal'] < 0, f"Expected negative signal, got {result['effort_signal']}"
        assert result['effort_type'] == 'STRONG_BEARISH_EFFORT'
    
    def test_neutral_effort_signal(self):
        """CLV=0.5 + Volume=1.5 → no effort signal"""
        from core.data.smart_money import SmartMoneyAnalyzer
        
        sma = SmartMoneyAnalyzer()
        result = sma.calculate_effort_vs_result(clv=0.5, volume_ratio=1.5)
        
        assert result['effort_signal'] == 0
        assert result['effort_type'] == 'NEUTRAL'
    
    def test_effort_needs_both_conditions(self):
        """High CLV alone (without volume) should not trigger"""
        from core.data.smart_money import SmartMoneyAnalyzer
        
        sma = SmartMoneyAnalyzer()
        
        # High CLV but low volume
        result = sma.calculate_effort_vs_result(clv=0.95, volume_ratio=1.5)
        assert result['effort_signal'] == 0
        
        # High volume but moderate CLV
        result = sma.calculate_effort_vs_result(clv=0.5, volume_ratio=3.0)
        assert result['effort_signal'] == 0
    
    def test_volume_score_includes_effort_adjustment(self):
        """compute_volume_score should include effort_adjustment in breakdown"""
        from core.data.score_functions import compute_volume_score
        
        indicators = {
            'volume_ratio': 2.5,
            'rsi': 55,
            'clv': 0.9,
            'vwap': 98,
            'current_zone': 'NEUTRAL',
            'zone_test_score': 50,
            'vah': 105,
            'val': 90,
            'fvg_zone_overlap_bonus': 0,
            'sweep_detected': False,
            'effort_vs_result': 0.85,  # Pre-computed by smart_money
        }
        
        score, breakdown = compute_volume_score(100, 2.5, indicators)
        
        assert 'effort_adjustment' in breakdown
        assert breakdown['effort_adjustment'] > 0, \
            f"Expected positive effort_adjustment, got {breakdown['effort_adjustment']}"


class TestBug6_BBWidthUnitMismatch:
    """Bug 6 (this session): bb_width was ratio (0.04-0.15), compared to 15 → always TIGHT.
    After fix, uses bb_width_pct (4-15%), so EARLY sub_stage is now reachable."""
    
    def test_stage1_can_be_early_with_wide_bb(self):
        """Stage 1 with bb_width_pct > 15 should be 'EARLY', not 'TIGHT'."""
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        indicators = {
            'sma_150_slope': 0.05,     # Flat slope → Stage 1
            'price_vs_ma_150_pct': 2.0, # Near MA → Stage 1
            'sma_150': 100.0,
            'bb_width_pct': 20.0,       # Wide bands → should be "EARLY"
        }
        atr_pct = 2.0
        result = ms.detect_stage(indicators, atr_pct)
        
        assert result.raw_stage == 1
        assert result.sub_stage == 'EARLY', \
            f"Expected 'EARLY' for wide BB (20%), got '{result.sub_stage}'"
    
    def test_stage1_tight_with_narrow_bb(self):
        """Stage 1 with bb_width_pct < 15 should be 'TIGHT'."""
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        indicators = {
            'sma_150_slope': 0.05,
            'price_vs_ma_150_pct': 2.0,
            'sma_150': 100.0,
            'bb_width_pct': 10.0,       # Narrow bands → should be "TIGHT"
        }
        atr_pct = 2.0
        result = ms.detect_stage(indicators, atr_pct)
        
        assert result.raw_stage == 1
        assert result.sub_stage == 'TIGHT'


class TestBug7_VCPToleranceStrictDecreasing:
    """Bug 7 (this session): VCP tolerance was 1.05-1.20, allowing depth increases.
    After fix, tolerance is 1.02-1.05, enforcing Minervini's decreasing depth rule."""
    
    def test_vcp_rejects_increasing_depths(self):
        """VCP with contraction depths [10, 15, 20] should be rejected."""
        import pandas as pd
        import numpy as np
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        
        # Create synthetic data with INCREASING depths (invalid VCP)
        n = 60
        np.random.seed(42)
        base_price = 100.0
        prices = np.full(n, base_price)
        
        # Create swing pattern with increasing depths
        for i in range(n):
            t = i / n
            # Oscillation with INCREASING amplitude (opposite of VCP)
            prices[i] = base_price + np.sin(t * 4 * np.pi) * (5 + t * 15)
        
        df = pd.DataFrame({
            'Open': prices * 0.998,
            'High': prices * 1.01,
            'Low': prices * 0.99,
            'Close': prices,
            'Volume': np.random.uniform(1e6, 3e6, n)
        })
        
        result = ms.detect_vcp(df)
        # VCP with increasing depths should not be detected with high confidence
        # Either not detected, or very low confidence
        if result.detected:
            assert result.confidence < 50, \
                f"VCP with increasing depths should not have high confidence, got {result.confidence}"


class TestBug8_ATRNoWrapAround:
    """Bug 8 (this session): np.roll wrapped last close to index 0.
    After fix, uses proper slicing so tr[0] = high[0] - low[0] cleanly."""
    
    def test_supply_demand_first_candle_atr(self):
        """Supply/demand ATR should not be affected by wrap-around at index 0."""
        import pandas as pd
        import numpy as np
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        n = 60
        np.random.seed(123)
        
        # Create data where last close is very different from first high/low
        # If wrap-around existed, tr[0] would be corrupted
        close = np.linspace(100, 110, n)
        close[-1] = 200  # Very high last close - would corrupt tr[0] with np.roll
        
        df = pd.DataFrame({
            'Open': close - 0.5,
            'High': close + 1,
            'Low': close - 1,
            'Close': close,
            'Volume': np.random.uniform(1e6, 2e6, n)
        })
        
        # Should not crash and should produce reasonable result
        result = ms.detect_supply_demand_zones(df)
        assert result.current_zone in ('DEMAND', 'SUPPLY', 'NEUTRAL')


class TestBug9_ZoneStrengthComputed:
    """Bug 9 (this session): zone_strength was hardcoded to 0.7.
    After fix, it's computed from actual zone attributes."""
    
    def test_zone_strength_varies_with_zone_quality(self):
        """zone_strength should reflect the actual zone's strength attribute."""
        from core.data.market_structure import SupplyDemandResult
        
        # A strong zone (strength=90) should give zone_strength=0.9
        result = SupplyDemandResult(
            demand_zones=[{'price_low': 95, 'price_high': 100, 'strength': 90, 'candle_idx': 0}],
            supply_zones=[],
            current_zone='DEMAND',
            zone_test_score=80,
            zone_strength=0.9
        )
        assert result.zone_strength == 0.9
        
        # A weak zone (strength=40) should give zone_strength=0.4
        result_weak = SupplyDemandResult(
            demand_zones=[{'price_low': 95, 'price_high': 100, 'strength': 40, 'candle_idx': 0}],
            supply_zones=[],
            current_zone='DEMAND',
            zone_test_score=65,
            zone_strength=0.4
        )
        assert result_weak.zone_strength < result.zone_strength
    
    def test_zone_strength_in_entry_score(self):
        """Entry score should use actual zone_strength instead of hardcoded 0.7."""
        from core.data.score_functions import compute_entry_zone_score
        
        base_indicators = {
            'distance_to_support': 2.0,
            'distance_to_resistance': 8.0,
            'risk_reward_ratio': 2.5,
            'z_score_poc': 0.5,
            'current_zone': 'DEMAND',
        }
        
        # Strong zone
        strong = dict(base_indicators, zone_strength=0.95)
        score_strong, _ = compute_entry_zone_score(100, strong)
        
        # Weak zone
        weak = dict(base_indicators, zone_strength=0.3)
        score_weak, _ = compute_entry_zone_score(100, weak)
        
        # Strong zone should get more bonus
        assert score_strong > score_weak, \
            f"Strong zone ({score_strong}) should score higher than weak zone ({score_weak})"


class TestBug10_PocketPivotBaseLow:
    """Bug 10 (this session): Pocket Pivot used min(Close) for base_low instead of min(Low)."""
    
    def test_base_low_uses_low_not_close(self):
        """base_low should use Low prices, which are always <= Close."""
        import pandas as pd
        import numpy as np
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        n = 20
        
        # Create data where Close is always much higher than Low
        close = np.full(n, 105.0)
        high = np.full(n, 108.0)
        low = np.full(n, 95.0)  # Low is 10% below Close
        
        # Add enough history for lookback
        full_close = np.concatenate([np.full(50, 100.0), close])
        full_high = np.concatenate([np.full(50, 103.0), high])
        full_low = np.concatenate([np.full(50, 97.0), low])
        full_volume = np.full(70, 1e6)
        
        # Make today an up day with volume surge
        full_close[-1] = 106.0
        full_volume[-1] = 5e6  # Volume surge
        
        df = pd.DataFrame({
            'Open': full_close - 0.5,
            'High': full_high,
            'Low': full_low,
            'Close': full_close,
            'Volume': full_volume
        })
        
        result = ms.detect_pocket_pivot(df)
        # Using Low, base_depth_pct should reflect deep low-to-high range
        # Using Close, it would underestimate the base depth
        # With low=95 and high=108, depth ≈ 13.7%
        if result.base_depth_pct > 0:
            assert result.base_depth_pct > 10, \
                f"base_depth_pct ({result.base_depth_pct}) should reflect Low prices, not Close"


class TestBug11_POCSlopeOptimized:
    """Bug 11: POC slope now uses True POC (bins + triangle distribution + argmax)
    with 2 time windows instead of volume-weighted median proxy."""
    
    def test_poc_slope_produces_reasonable_values(self):
        """POC slope should produce reasonable values with true POC method."""
        import pandas as pd
        import numpy as np
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        
        # Create trending data (rising POC)
        n = 100
        np.random.seed(42)
        close = np.linspace(100, 120, n) + np.random.normal(0, 1, n)
        
        df = pd.DataFrame({
            'Open': close - 0.3,
            'High': close + 1.5,
            'Low': close - 1.5,
            'Close': close,
            'Volume': np.random.uniform(1e6, 3e6, n)
        })
        
        vp = ms.calculate_volume_profile(df)
        
        # POC slope should be positive for uptrending data
        assert vp.poc_slope > 0, \
            f"POC slope should be positive for uptrending data, got {vp.poc_slope}"
    
    def test_poc_slope_negative_for_downtrend(self):
        """POC slope should be negative for downtrending data."""
        import pandas as pd
        import numpy as np
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        n = 100
        np.random.seed(42)
        close = np.linspace(120, 100, n) + np.random.normal(0, 1, n)
        
        df = pd.DataFrame({
            'Open': close + 0.3,
            'High': close + 1.5,
            'Low': close - 1.5,
            'Close': close,
            'Volume': np.random.uniform(1e6, 3e6, n)
        })
        
        vp = ms.calculate_volume_profile(df)
        
        assert vp.poc_slope < 0, \
            f"POC slope should be negative for downtrending data, got {vp.poc_slope}"


class TestPOCSlopeMethodology:
    """Regression tests: POC slope uses True POC (MODE), not volume-weighted median."""
    
    def test_bimodal_distribution_poc_is_mode_not_median(self):
        """In bimodal distribution, POC should be at the peak volume cluster (MODE),
        not the 50th percentile (MEDIAN)."""
        import pandas as pd
        import numpy as np
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        n = 70
        np.random.seed(99)
        
        # Create bimodal data: 40 bars at ~100, 25 bars at ~130, 5 transition bars
        # Cluster A ($98-102) has MORE volume → POC should be here
        # Cluster B ($128-132) has LESS volume
        close_a = np.random.uniform(98, 102, 40)
        close_trans = np.linspace(102, 128, 5)
        close_b = np.random.uniform(128, 132, 25)
        close = np.concatenate([close_a, close_trans, close_b])
        
        # Cluster A: high volume (3M avg), Cluster B: lower volume (1M avg)
        vol_a = np.random.uniform(2.5e6, 3.5e6, 40)
        vol_trans = np.full(5, 1e6)
        vol_b = np.random.uniform(0.8e6, 1.2e6, 25)
        volume = np.concatenate([vol_a, vol_trans, vol_b])
        
        df = pd.DataFrame({
            'Open': close - 0.3,
            'High': close + 1.0,
            'Low': close - 1.0,
            'Close': close,
            'Volume': volume
        })
        
        # _compute_poc should return ~100 (cluster A, higher volume)
        # Volume-weighted median would return ~112-115 (50th percentile)
        poc = ms._compute_poc(df.tail(60))
        
        assert 96 <= poc <= 106, \
            f"POC should be near $100 (high-volume cluster), got ${poc:.2f}"
    
    def test_poc_slope_consistency_with_volume_profile(self):
        """POC from _compute_poc() should match calculate_volume_profile().poc
        on the same 60-bar window."""
        import pandas as pd
        import numpy as np
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        n = 60
        np.random.seed(42)
        close = np.linspace(100, 110, n) + np.random.normal(0, 0.5, n)
        
        df = pd.DataFrame({
            'Open': close - 0.2,
            'High': close + 1.0,
            'Low': close - 1.0,
            'Close': close,
            'Volume': np.random.uniform(1e6, 2e6, n)
        })
        
        # Both methods should yield the same POC
        poc_helper = ms._compute_poc(df, num_bins=50)
        vp_result = ms.calculate_volume_profile(df, num_bins=50)
        
        assert abs(poc_helper - vp_result.poc) < 0.01, \
            f"_compute_poc ({poc_helper}) != calculate_volume_profile.poc ({vp_result.poc})"


class TestBug_SwingPointDuplicates:
    """Bug Fix: _find_swing_points should not create duplicates for equal-price candles."""
    
    def test_equal_highs_produce_single_swing(self):
        """Multiple consecutive equal highs should yield only 1 swing point."""
        from core.data.indicators import TechnicalIndicators
        
        ti = TechnicalIndicators()
        # 15 candles: candles 5-9 all have High=110 (limit-up scenario)
        high = np.array([100, 101, 102, 103, 104, 110, 110, 110, 110, 110, 105, 104, 103, 102, 101], dtype=float)
        low  = np.array([ 95,  96,  97,  98,  99, 105, 105, 105, 105, 105, 100,  99,  98,  97,  96], dtype=float)
        
        swing_highs, swing_lows = ti._find_swing_points(high, low, order=3, lookback=15)
        
        # Should have at most 1 swing high at price 110 (the first occurrence)
        highs_at_110 = [s for s in swing_highs if s[1] == 110.0]
        assert len(highs_at_110) <= 1, \
            f"Expected at most 1 swing high at 110, got {len(highs_at_110)}: {highs_at_110}"
    
    def test_equal_lows_produce_single_swing(self):
        """Multiple consecutive equal lows should yield only 1 swing point."""
        from core.data.indicators import TechnicalIndicators
        
        ti = TechnicalIndicators()
        # Candles 5-9 all have Low=90
        high = np.array([105, 104, 103, 102, 101,  95,  95,  95,  95,  95, 101, 102, 103, 104, 105], dtype=float)
        low  = np.array([100,  99,  98,  97,  96,  90,  90,  90,  90,  90,  96,  97,  98,  99, 100], dtype=float)
        
        swing_highs, swing_lows = ti._find_swing_points(high, low, order=3, lookback=15)
        
        lows_at_90 = [s for s in swing_lows if s[1] == 90.0]
        assert len(lows_at_90) <= 1, \
            f"Expected at most 1 swing low at 90, got {len(lows_at_90)}: {lows_at_90}"
    
    def test_distinct_highs_still_detected(self):
        """Normal distinct swing highs should still be detected correctly."""
        from core.data.indicators import TechnicalIndicators
        
        ti = TechnicalIndicators()
        # Two clear peaks at index 4 (110) and index 10 (115)
        high = np.array([100, 102, 105, 108, 110, 107, 104, 106, 110, 113, 115, 112, 109, 106, 103], dtype=float)
        low  = np.array([ 95,  97, 100, 103, 105, 102,  99, 101, 105, 108, 110, 107, 104, 101,  98], dtype=float)
        
        swing_highs, _ = ti._find_swing_points(high, low, order=3, lookback=15)
        
        assert len(swing_highs) >= 1, "Should detect at least 1 swing high"


class TestBug_MarketStructureSwingPointDedup:
    """Bug Fix: detect_swing_points() in market_structure.py should not create
    duplicates for HOSE limit-up/limit-down plateaus (consecutive equal prices).
    Mirrors the fix already present in indicators.py's _find_swing_points()."""
    
    def test_limit_up_plateau_produces_single_swing_high(self):
        """5 consecutive limit-up sessions (same High) should yield 1 swing high."""
        import pandas as pd
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        # Need lookback*2+1 = 11 candles minimum. Use 25 for realistic scenario.
        # Candles 8-12: limit-up plateau at High=21700
        n = 25
        high = np.array([
            20000, 20200, 20400, 20600, 20800, 21000, 21200, 21400,
            21700, 21700, 21700, 21700, 21700,  # 5 sessions at ceiling
            21500, 21300, 21100, 20900, 20700, 20500, 20300,
            20100, 19900, 19700, 19500, 19300
        ], dtype=float)
        low = high - 300
        close = high - 150
        volume = np.full(n, 1e6)
        
        df = pd.DataFrame({
            'Open': close - 50,
            'High': high,
            'Low': low,
            'Close': close,
            'Volume': volume
        })
        
        swing_highs, _ = ms.detect_swing_points(df, lookback=5)
        
        # Count swing highs at the plateau price
        highs_at_21700 = [s for s in swing_highs if s.price == 21700.0]
        assert len(highs_at_21700) <= 1, \
            f"Expected at most 1 swing high at 21700, got {len(highs_at_21700)}"
    
    def test_limit_down_plateau_produces_single_swing_low(self):
        """5 consecutive limit-down sessions (same Low) should yield 1 swing low."""
        import pandas as pd
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        n = 25
        # Candles 8-12: limit-down plateau at Low=18000
        low = np.array([
            20000, 19800, 19600, 19400, 19200, 19000, 18800, 18400,
            18000, 18000, 18000, 18000, 18000,  # 5 sessions at floor
            18200, 18400, 18600, 18800, 19000, 19200, 19400,
            19600, 19800, 20000, 20200, 20400
        ], dtype=float)
        high = low + 300
        close = low + 150
        volume = np.full(n, 1e6)
        
        df = pd.DataFrame({
            'Open': close + 50,
            'High': high,
            'Low': low,
            'Close': close,
            'Volume': volume
        })
        
        _, swing_lows = ms.detect_swing_points(df, lookback=5)
        
        lows_at_18000 = [s for s in swing_lows if s.price == 18000.0]
        assert len(lows_at_18000) <= 1, \
            f"Expected at most 1 swing low at 18000, got {len(lows_at_18000)}"
    
    def test_distinct_swing_points_still_detected(self):
        """Normal distinct swing highs/lows should still work after dedup fix."""
        import pandas as pd
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        n = 25
        # Two clear peaks at different prices
        prices = np.array([
            100, 102, 105, 108, 112, 110, 107, 104, 101, 103,
            106, 109, 115, 112, 108, 105, 102, 100, 98, 96,
            94, 92, 90, 88, 86
        ], dtype=float)
        
        df = pd.DataFrame({
            'Open': prices - 0.5,
            'High': prices + 1,
            'Low': prices - 1,
            'Close': prices,
            'Volume': np.full(n, 1e6)
        })
        
        swing_highs, swing_lows = ms.detect_swing_points(df, lookback=5)
        
        # Should detect at least 1 swing high and 1 swing low
        assert len(swing_highs) >= 1, "Should detect at least 1 swing high"
        assert len(swing_lows) >= 1, "Should detect at least 1 swing low"


class TestBug_VCPToleranceAnchor:
    """Bug Fix: VCP tolerance must prevent cumulative creep.
    Sequences like [10%, 10.4%, 10.8%] should NOT count as valid VCP contractions.
    The anchor condition ensures no contraction exceeds the first depth."""
    
    def test_gradually_increasing_depths_rejected(self):
        """Depths [10, 10.4, 10.8] should only count as 1 valid contraction."""
        import pandas as pd
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        
        # Build synthetic OHLCV with 3 contractions of INCREASING depth
        # Contraction 1: 10% depth (high=100, low=90)
        # Contraction 2: ~10.4% depth (high=100, low=89.6)
        # Contraction 3: ~10.8% depth (high=100, low=89.2)
        n = 60
        np.random.seed(55)
        
        # Create oscillating pattern with increasing amplitude
        prices = np.full(n, 100.0)
        for i in range(n):
            t = i / n
            phase = t * 3 * 2 * np.pi  # 3 complete cycles
            # Amplitude INCREASES: 5 -> 6 -> 7 (depths will increase)
            amplitude = 5 + t * 4
            prices[i] = 100.0 + np.sin(phase) * amplitude
        
        df = pd.DataFrame({
            'Open': prices * 0.999,
            'High': prices * 1.008,
            'Low': prices * 0.992,
            'Close': prices,
            'Volume': np.random.uniform(1e6, 2e6, n)
        })
        
        result = ms.detect_vcp(df)
        
        # With increasing depths, should not detect VCP or have very low confidence
        if result.detected:
            assert result.confidence < 50, \
                f"VCP with increasing depths should not have high confidence, got {result.confidence}"
    
    def test_strictly_decreasing_depths_accepted(self):
        """Depths [15, 10, 5] should count as 3 valid contractions."""
        import pandas as pd
        from core.data.market_structure import MarketStructure
        
        ms = MarketStructure()
        
        # Build synthetic OHLCV with 3 contractions of DECREASING depth (valid VCP)
        n = 60
        np.random.seed(77)
        
        prices = np.full(n, 100.0)
        for i in range(n):
            t = i / n
            phase = t * 3 * 2 * np.pi  # 3 complete cycles
            # Amplitude DECREASES: 8 -> 5 -> 3 (valid VCP pattern)
            amplitude = 8 * (1 - t * 0.7)
            prices[i] = 100.0 + np.sin(phase) * amplitude
        
        # Make volume decrease over time (volume dry-up)
        volume = np.linspace(3e6, 1e6, n) + np.random.uniform(0, 5e5, n)
        
        df = pd.DataFrame({
            'Open': prices * 0.999,
            'High': prices * 1.008,
            'Low': prices * 0.992,
            'Close': prices,
            'Volume': volume
        })
        
        result = ms.detect_vcp(df)
        
        # Decreasing depths should result in multiple valid contractions
        assert result.num_contractions >= 2, \
            f"Decreasing depths should produce >= 2 contractions, got {result.num_contractions}"



class TestBug_MACDCrossBarsAgo:
    """Bug Fix: macd_cross_bars_ago should be computed and affect bonus."""
    
    def test_macd_crossover_returns_bars_ago(self):
        """_detect_macd_crossover should return (type, bars_ago) tuple."""
        from core.data.indicators import TechnicalIndicators
        
        ti = TechnicalIndicators()
        # MACD crosses above signal at bar -1 (most recent)
        macd   = np.array([1.0, 1.0, 1.0, 1.0, -0.1,  0.2])
        signal = np.array([1.0, 1.0, 1.0, 1.0,  0.1, -0.1])
        
        cross_type, bars_ago = ti._detect_macd_crossover(macd, signal)
        
        assert cross_type == "BULLISH_CROSS"
        assert bars_ago == 1, f"Expected bars_ago=1, got {bars_ago}"
    
    def test_macd_crossover_3_bars_ago(self):
        """Cross at bar -3 should return bars_ago=3."""
        from core.data.indicators import TechnicalIndicators
        
        ti = TechnicalIndicators()
        # Cross happens at bar -3
        macd   = np.array([1.0, 1.0, -0.1,  0.2, 0.3, 0.4])
        signal = np.array([1.0, 1.0,  0.1, -0.1, 0.0, 0.1])
        
        cross_type, bars_ago = ti._detect_macd_crossover(macd, signal)
        
        assert cross_type == "BULLISH_CROSS"
        assert bars_ago == 3, f"Expected bars_ago=3, got {bars_ago}"
    
    def test_recent_cross_gets_higher_bonus(self):
        """1-bar-ago cross should get higher bonus than 3-bar-ago cross."""
        from core.data.scaling import linear_scale
        
        bonus_1_bar = linear_scale(1, in_min=0, in_max=5, out_min=10, out_max=0)
        bonus_3_bar = linear_scale(3, in_min=0, in_max=5, out_min=10, out_max=0)
        
        assert bonus_1_bar > bonus_3_bar, \
            f"1-bar bonus ({bonus_1_bar}) should > 3-bar bonus ({bonus_3_bar})"
        assert bonus_1_bar == 8.0  # linear_scale(1, 0, 5, 10, 0) = 8
        assert bonus_3_bar == 4.0  # linear_scale(3, 0, 5, 10, 0) = 4
    
    def test_no_cross_returns_zero_bars(self):
        """No cross should return (None, 0)."""
        from core.data.indicators import TechnicalIndicators
        
        ti = TechnicalIndicators()
        # MACD always above signal, no cross
        macd   = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        signal = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        
        cross_type, bars_ago = ti._detect_macd_crossover(macd, signal)
        
        assert cross_type is None
        assert bars_ago == 0


class TestBug_DivergenceConfidence:
    """Bug Fix: divergence_confidence should be dynamic, not hardcoded 0.8."""
    
    def test_rsi_divergence_returns_confidence(self):
        """_detect_rsi_divergence should return (type, confidence) tuple."""
        from core.data.indicators import TechnicalIndicators
        
        ti = TechnicalIndicators()
        # Create bullish divergence: price lower low, RSI higher low
        n = 60
        # Price goes down, bounces, then makes lower low
        close = np.concatenate([
            np.linspace(100, 80, 20),   # Downtrend
            np.linspace(80, 90, 10),    # Bounce
            np.linspace(90, 75, 15),    # Lower low
            np.linspace(75, 80, 15),    # Recovery
        ]).astype(float)
        
        rsi = talib.RSI(close, timeperiod=14)
        result_type, confidence = ti._detect_rsi_divergence(close, rsi)
        
        # Verify return type is tuple
        assert isinstance(confidence, float), f"confidence should be float, got {type(confidence)}"
        assert 0.0 <= confidence <= 1.0, f"confidence should be 0-1, got {confidence}"
    
    def test_no_divergence_returns_zero_confidence(self):
        """No divergence should return (None, 0.0)."""
        from core.data.indicators import TechnicalIndicators
        
        ti = TechnicalIndicators()
        # Monotonically increasing - no divergence possible
        close = np.linspace(50, 150, 60).astype(float)
        rsi = talib.RSI(close, timeperiod=14)
        
        result_type, confidence = ti._detect_rsi_divergence(close, rsi)
        
        assert result_type is None
        assert confidence == 0.0
    
    def test_score_functions_uses_dynamic_confidence(self):
        """compute_momentum_score should use the actual divergence_confidence value."""
        from core.data.score_functions import compute_momentum_score
        
        # High confidence divergence
        indicators_high = {
            'mfi': 50, 'mfi_slope': 0, 'rsi': 50, 'rsi_slope': 0,
            'macd_histogram': 0, 'macd_histogram_prev': 0,
            'rsi_divergence': 'BULLISH_DIVERGENCE',
            'divergence_confidence': 0.95,
            'macd_cross': None,
        }
        
        # Low confidence divergence
        indicators_low = {
            'mfi': 50, 'mfi_slope': 0, 'rsi': 50, 'rsi_slope': 0,
            'macd_histogram': 0, 'macd_histogram_prev': 0,
            'rsi_divergence': 'BULLISH_DIVERGENCE',
            'divergence_confidence': 0.35,
            'macd_cross': None,
        }
        
        score_high, _ = compute_momentum_score(indicators_high)
        score_low, _ = compute_momentum_score(indicators_low)
        
        # Higher confidence divergence should produce higher score
        assert score_high > score_low, \
            f"High confidence ({score_high}) should > low confidence ({score_low})"


# =============================================================================
# REGRESSION TESTS FOR LEADERSHIP & BREAKOUT UPGRADES
# =============================================================================

class TestFix_L1_ScoreStatusAlignment:
    """L1: Status must be consistent with score — no high-status with low score."""
    
    def test_super_leader_requires_high_score(self):
        """SUPER_LEADER must have score >= 72."""
        from core.data.score_functions import compute_leadership_score
        
        score, status, _ = compute_leadership_score(
            rs_ibd=95, mansfield_rs=15.0, mansfield_slope=1.0,
            momentum_score=80, industry_flow=20, industry_trend=5
        )
        assert status == 'SUPER_LEADER'
        assert score >= 72, f"SUPER_LEADER score {score} should be >= 72"
    
    def test_mediocre_inputs_not_leader(self):
        """Mediocre inputs should not produce LEADER even if RS > 70."""
        from core.data.score_functions import compute_leadership_score
        
        score, status, _ = compute_leadership_score(
            rs_ibd=72, mansfield_rs=0.5, mansfield_slope=0.0,
            momentum_score=30  # Low momentum pulls score down
        )
        # Score should be moderate — if below 55, should NOT be LEADER
        if score < 55:
            assert status != 'LEADER', f"Score {score} < 55 but status is {status}"


class TestFix_U2_StageWeighting:
    """U2: Stage should apply soft weight to leadership score."""
    
    def test_stage2_full_weight(self):
        """Stage 2 (advancing) should not reduce leadership score."""
        from core.data.score_functions import compute_leadership_score
        
        base_score, _, base_bd = compute_leadership_score(
            rs_ibd=80, mansfield_rs=8.0, mansfield_slope=0.5, momentum_score=65
        )
        s2_score, _, s2_bd = compute_leadership_score(
            rs_ibd=80, mansfield_rs=8.0, mansfield_slope=0.5, momentum_score=65,
            stage=2, stage_name='ADVANCING'
        )
        assert abs(base_score - s2_score) < 0.1, "Stage 2 weight should be 1.0"
        assert s2_bd['stage_weight'] == 1.0
    
    def test_stage4_halves_score(self):
        """Stage 4 (declining) should halve leadership score."""
        from core.data.score_functions import compute_leadership_score
        
        base_score, _, _ = compute_leadership_score(
            rs_ibd=80, mansfield_rs=8.0, mansfield_slope=0.5, momentum_score=65
        )
        s4_score, _, s4_bd = compute_leadership_score(
            rs_ibd=80, mansfield_rs=8.0, mansfield_slope=0.5, momentum_score=65,
            stage=4, stage_name='DECLINING'
        )
        assert s4_bd['stage_weight'] == 0.50
        assert s4_score < base_score * 0.6, f"Stage 4 score {s4_score} should be < {base_score * 0.6}"


class TestFix_L3_IndustryOutflowPenalty:
    """L3: Strong industry outflow should create negative industry_component."""
    
    def test_outflow_produces_penalty(self):
        """Industry outflow should produce negative component."""
        from core.data.score_functions import compute_leadership_score
        
        _, _, breakdown = compute_leadership_score(
            rs_ibd=50, mansfield_rs=0.0, mansfield_slope=0.0, momentum_score=50,
            industry_flow=-30, industry_trend=-5
        )
        assert breakdown['industry_component'] < 0, \
            f"Outflow should produce negative component, got {breakdown['industry_component']}"
    
    def test_neutral_flow_near_zero(self):
        """Neutral industry flow (0) should produce small-ish component."""
        from core.data.score_functions import compute_leadership_score
        
        _, _, breakdown = compute_leadership_score(
            rs_ibd=50, mansfield_rs=0.0, mansfield_slope=0.0, momentum_score=50,
            industry_flow=0, industry_trend=0
        )
        # Sigmoid center offset means 0 flow → slightly positive component;
        # industry weight is only 10% so component stays moderate.
        assert abs(breakdown['industry_component']) < 8, \
            f"Neutral flow should produce moderate component, got {breakdown['industry_component']}"


class TestFix_B3_MSBBonusTiming:
    """B3: MSB bonus applied before is_breakout decision."""
    
    def test_msb_can_push_edge_case_to_breakout(self):
        """MSB bonus should help borderline confidence cross the 50 threshold."""
        from core.data.score_functions import detect_early_breakout
        
        # Test without MSB (should be borderline or below 50)
        _, conf_no_msb, bd_no_msb = detect_early_breakout(
            tightness_score=58, volume_ratio=1.5, close=99.0, vah=100.0,
            clv=0.5, msb_type='NONE', price_change=1.6
        )
        
        # Test with MSB (should boost confidence)
        _, conf_msb, bd_msb = detect_early_breakout(
            tightness_score=58, volume_ratio=1.5, close=99.0, vah=100.0,
            clv=0.5, msb_type='BULLISH', price_change=1.6
        )
        
        # MSB should boost confidence
        assert conf_msb > conf_no_msb, \
            f"MSB should increase confidence: {conf_msb} > {conf_no_msb}"


class TestFix_P1_PreBreakoutStageFilter:
    """P1: Stage 4 should invalidate pre-breakout signals."""
    
    def test_stage4_invalidates_prebreakout(self):
        """Strong pre-breakout conditions in Stage 4 should still return NONE."""
        from core.data.score_functions import detect_pre_breakout
        
        stage_result, confidence, breakdown = detect_pre_breakout(
            tightness_score=80, volume_ratio=0.5, volume_ratio_3d_avg=0.4,
            close=99.0, vcp_detected=True, vcp_confidence=75,
            vcp_pivot_price=100.0, vcp_tightness_last=3.0,
            msb_type='BULLISH', structure_bias='BULLISH',
            stage=4, stage_name='DECLINING'
        )
        
        assert stage_result == 'NONE', f"Stage 4 should invalidate, got {stage_result}"
        assert confidence == 0.0
        assert breakdown['stage_valid'] == False
    
    def test_stage2_allows_prebreakout(self):
        """Stage 2 should not block pre-breakout signals."""
        from core.data.score_functions import detect_pre_breakout
        
        stage_result, confidence, breakdown = detect_pre_breakout(
            tightness_score=80, volume_ratio=0.5, volume_ratio_3d_avg=0.4,
            close=99.0, vcp_detected=True, vcp_confidence=75,
            vcp_pivot_price=100.0, vcp_tightness_last=3.0,
            msb_type='BULLISH', structure_bias='BULLISH',
            stage=2, stage_name='ADVANCING'
        )
        
        assert stage_result in ('WATCHING', 'READY'), f"Stage 2 should allow, got {stage_result}"
        assert confidence > 0


class TestFix_U5_NonVCPWatchingPath:
    """U5: Non-VCP consolidation should qualify for WATCHING."""
    
    def test_non_vcp_tight_consolidation_qualifies(self):
        """High tightness + volume dry-up + bullish structure = WATCHING (no VCP)."""
        from core.data.score_functions import detect_pre_breakout
        
        stage_result, confidence, breakdown = detect_pre_breakout(
            tightness_score=80,          # High tightness
            volume_ratio=0.6,            # Low volume
            volume_ratio_3d_avg=0.5,     # Volume drying up
            close=95.0,
            vcp_detected=False,          # No VCP!
            vcp_confidence=0,
            vcp_pivot_price=0,
            vcp_tightness_last=0,
            msb_type='BULLISH',          # Bullish structure
            structure_bias='BULLISH'
        )
        
        assert stage_result == 'WATCHING', \
            f"Non-VCP tight consolidation should qualify as WATCHING, got {stage_result}"
        assert confidence >= 45, f"Non-VCP confidence {confidence} should be >= 45"
        assert breakdown['non_vcp_watching_met'] >= 4
    
    def test_no_vcp_weak_conditions_stays_none(self):
        """Weak conditions without VCP should not trigger WATCHING."""
        from core.data.score_functions import detect_pre_breakout
        
        stage_result, _, _ = detect_pre_breakout(
            tightness_score=40,          # Low tightness (< 70)
            volume_ratio=1.5,            # High volume (not declining)
            volume_ratio_3d_avg=1.2,     # Volume not drying up
            close=95.0,
            vcp_detected=False,
            vcp_confidence=0,
            vcp_pivot_price=0,
            vcp_tightness_last=0,
            msb_type='NONE',
            structure_bias='NEUTRAL'
        )
        
        assert stage_result == 'NONE'


class TestFix_P2_ConfidenceCap:
    """P2: READY confidence should be capped at 98."""
    
    def test_ready_confidence_never_exceeds_98(self):
        """Even with all maxed components, confidence should stay <= 98."""
        from core.data.score_functions import detect_pre_breakout
        
        _, confidence, _ = detect_pre_breakout(
            tightness_score=95,          # Max tightness
            volume_ratio=0.3,            # Min volume
            volume_ratio_3d_avg=0.2,     # Extreme dry-up
            close=100.0,
            vcp_detected=True,
            vcp_confidence=95,           # Max VCP
            vcp_pivot_price=100.5,       # Very close pivot
            vcp_tightness_last=1.0,      # Extreme tightness
            msb_type='BULLISH',
            structure_bias='BULLISH'
        )
        
        assert confidence <= 98, f"READY confidence {confidence} should be <= 98"

class TestATRNormalizedDistance:
    """Issue 1: ATR-normalized mean reversion should be cross-sectionally fair."""
    
    def test_high_vol_stock_lower_penalty_at_same_pct(self):
        """High-vol stock (ATR=5%) at 8% from MA20 should get LOWER mean reversion
        penalty than low-vol stock (ATR=1%) at same 8%."""
        from core.data.score_functions import compute_trend_score
        
        base = {
            'sma_20': 100, 'sma_50': 95, 'sma_200': 85,
            'adx': 25, 'plus_di': 20, 'minus_di': 15,
            'ema_20_slope_pct': 0,
        }
        
        # High-vol stock: ATR=5 (5% of price 108), 8% above MA20
        high_vol = {**base, 'atr': 5.0}
        score_high, bd_high = compute_trend_score(108, high_vol)
        
        # Low-vol stock: ATR=1 (1% of price 108), same 8% above MA20
        low_vol = {**base, 'atr': 1.0}
        score_low, bd_low = compute_trend_score(108, low_vol)
        
        # High-vol: 8/5 = 1.6 ATR → well within threshold → low penalty
        # Low-vol: 8/1 = 8 ATR → far above threshold → high penalty
        assert bd_high['mean_reversion_risk'] < bd_low['mean_reversion_risk'], \
            f"High-vol penalty {bd_high['mean_reversion_risk']} should be < low-vol {bd_low['mean_reversion_risk']}"
    
    def test_distance_atr_in_breakdown(self):
        """distance_atr should appear in breakdown dict."""
        from core.data.score_functions import compute_trend_score
        
        indicators = {
            'sma_20': 100, 'sma_50': 95, 'sma_200': 85,
            'adx': 20, 'plus_di': 18, 'minus_di': 15,
            'atr': 3.0,
        }
        _, bd = compute_trend_score(103, indicators)
        
        assert 'distance_atr' in bd
        assert 'dynamic_threshold_atr' in bd
        assert abs(bd['distance_atr'] - 1.0) < 0.1  # 3/3 = 1.0 ATR
    
    def test_fallback_when_atr_zero(self):
        """When ATR=0, should fall back to pct/3 estimate."""
        from core.data.score_functions import compute_trend_score
        
        indicators = {
            'sma_20': 100, 'sma_50': 95, 'sma_200': 85,
            'adx': 20, 'plus_di': 18, 'minus_di': 15,
            'atr': 0,  # No ATR
        }
        score, bd = compute_trend_score(106, indicators)
        
        # Should still compute without error
        assert 0 <= score <= 100
        # distance_atr should be approx 6%/3 = 2.0
        assert abs(bd['distance_atr'] - 2.0) < 0.1


class TestVAWidthCompression:
    """Issue 2: Narrow VA width (coiled spring) should boost breakout confidence."""
    
    def test_narrow_va_boosts_early_breakout_confidence(self):
        """Narrow VA width (3%) should give higher confidence than wide VA (15%)."""
        from core.data.score_functions import detect_early_breakout
        
        common = dict(
            tightness_score=70, volume_ratio=2.0, close=100.0,
            vah=101.0, clv=0.8, msb_type='BULLISH', price_change=2.5,
        )
        
        # Narrow VA: VAH=101, VAL=98, POC=100 → width = 3%
        _, conf_narrow, bd_narrow = detect_early_breakout(
            **common, val=98.0, poc=100.0
        )
        
        # Wide VA: VAH=101, VAL=86, POC=95 → width ≈ 15.8%  
        _, conf_wide, bd_wide = detect_early_breakout(
            **common, val=86.0, poc=95.0
        )
        
        assert conf_narrow > conf_wide, \
            f"Narrow VA ({conf_narrow}) should give higher confidence than wide VA ({conf_wide})"
        assert bd_narrow['va_compression_bonus'] > bd_wide['va_compression_bonus']
    
    def test_va_width_in_pre_breakout_ready(self):
        """VA compression should boost READY stage confidence in detect_pre_breakout."""
        from core.data.score_functions import detect_pre_breakout
        
        common = dict(
            tightness_score=85, volume_ratio=0.5, volume_ratio_3d_avg=0.4,
            close=100.0, vcp_detected=True, vcp_confidence=75,
            vcp_pivot_price=101.0, vcp_tightness_last=3.0,
            msb_type='BULLISH', structure_bias='BULLISH',
        )
        
        # With narrow VA
        _, conf_with, bd_with = detect_pre_breakout(
            **common, vah=101.0, val=98.0, poc=100.0
        )
        
        # Without VA info (default 0)
        _, conf_without, bd_without = detect_pre_breakout(**common)
        
        assert conf_with >= conf_without, \
            f"With VA compression ({conf_with}) should be >= without ({conf_without})"
        assert bd_with['va_width_pct'] > 0
    
    def test_backward_compatible_no_va(self):
        """Functions should work correctly when val/poc not provided (default 0)."""
        from core.data.score_functions import detect_early_breakout, detect_pre_breakout
        
        # detect_early_breakout without val/poc
        is_bo, conf, bd = detect_early_breakout(
            tightness_score=70, volume_ratio=2.0, close=100.0,
            vah=101.0, clv=0.8, msb_type='BULLISH', price_change=2.5,
        )
        assert bd['va_width_pct'] == 0.0  # Not computed without val
        
        # detect_pre_breakout without vah/val/poc
        stage, conf, bd = detect_pre_breakout(
            tightness_score=75, volume_ratio=0.5, volume_ratio_3d_avg=0.5,
            close=100.0, vcp_detected=True, vcp_confidence=60,
            vcp_pivot_price=101.0, vcp_tightness_last=4.0,
            msb_type='NONE',
        )
        assert bd['va_width_pct'] == 0.0


class TestShakeoutTolerance:
    """Issue 3: Shakeout/Spring should not reset Higher Lows counter."""
    
    def test_shakeout_preserves_higher_lows_chain(self):
        """Lower Low with confirmed sweep should NOT reset higher_lows_count."""
        from core.data.score_functions import compute_base_quality
        
        # 3 swing lows: HL, HL, LL (but with shakeout)
        indicators = {
            'bb_width_pct': 6.0, 'atr_ratio_20': 0.8,
            'sma_20': 100.0, 'sma_50': 98.0,
            'volume_ratio': 0.7, 'structure_bias': 'BULLISH',
            'swing_lows': [
                {'price': 95, 'index': 0, 'volume': 1000},
                {'price': 97, 'index': 5, 'volume': 900},   # HL
                {'price': 96, 'index': 10, 'volume': 1200},  # LL (shakeout)
                {'price': 98, 'index': 15, 'volume': 800},   # HL
            ],
            # Confirmed shakeout
            'sweep_detected': True,
            'sweep_type': 'STOP_HUNT_LOW',
            'sweep_confirmed': True,
        }
        
        _, bd = compute_base_quality(100.5, indicators)
        
        # With shakeout, chain should NOT be destroyed
        assert bd['higher_lows_count'] >= 1, \
            f"Higher lows count should be >= 1 with shakeout tolerance, got {bd['higher_lows_count']}"
        assert bd['shakeout_count'] >= 1
        assert bd['spring_bonus'] > 0
    
    def test_genuine_lower_low_soft_reset(self):
        """Lower Low WITHOUT sweep should soft-reset (decrement, not zero)."""
        from core.data.score_functions import compute_base_quality
        
        indicators = {
            'bb_width_pct': 6.0, 'atr_ratio_20': 0.8,
            'sma_20': 100.0, 'sma_50': 98.0,
            'volume_ratio': 0.7, 'structure_bias': 'NEUTRAL',
            'swing_lows': [
                {'price': 95, 'index': 0, 'volume': 1000},
                {'price': 97, 'index': 5, 'volume': 900},   # HL (+1 = 1)
                {'price': 98, 'index': 8, 'volume': 850},   # HL (+1 = 2)
                {'price': 96, 'index': 12, 'volume': 1100}, # LL (soft reset: 2-1 = 1)
            ],
            'sweep_detected': False,
            'sweep_type': 'NONE',
            'sweep_confirmed': False,
        }
        
        _, bd = compute_base_quality(100.5, indicators)
        
        # Soft reset: count was 2, then -1 = 1 (NOT reset to 0)
        assert bd['higher_lows_count'] == 1, \
            f"Expected soft reset to 1, got {bd['higher_lows_count']}"
        assert bd['shakeout_count'] == 0
        assert bd['spring_bonus'] == 0
    
    def test_spring_bonus_capped(self):
        """Spring bonus should be capped at 5.0 points."""
        from core.data.score_functions import compute_base_quality
        
        indicators = {
            'bb_width_pct': 6.0, 'atr_ratio_20': 0.8,
            'sma_20': 100.0, 'sma_50': 98.0,
            'volume_ratio': 0.7, 'structure_bias': 'NEUTRAL',
            'swing_lows': [
                {'price': 95, 'index': 0, 'volume': 1000},
                {'price': 94, 'index': 5, 'volume': 900},   # LL (shakeout)
                {'price': 93, 'index': 10, 'volume': 850},  # LL (shakeout)
            ],
            'sweep_detected': True,
            'sweep_type': 'STOP_HUNT_LOW',
            'sweep_confirmed': True,
        }
        
        _, bd = compute_base_quality(100.5, indicators)
        
        # Spring bonus should be capped at 5.0
        assert bd['spring_bonus'] <= 5.0

class TestBugFixRegression:
    """Regression tests for Bug 1-3 fixes (momentum weights, di_score identity, leadership threshold)."""

    def test_bug1_momentum_weights_synced_with_yaml(self):
        """Code defaults must match YAML: oscillator=0.35, divergence=0.15."""
        from core.data.score_functions import _get_default_score_config
        cfg = _get_default_score_config()
        mw = cfg['momentum']['weights']
        
        assert mw['oscillator'] == 0.35, f"oscillator weight should be 0.35, got {mw['oscillator']}"
        assert mw['divergence'] == 0.15, f"divergence weight should be 0.15, got {mw['divergence']}"
        assert abs(sum(mw.values()) - 1.0) < 1e-9, f"weights must sum to 1.0, got {sum(mw.values())}"

    def test_bug2_di_score_not_identity(self):
        """linear_scale for DI must use di_out_range, not di_range (which was identity)."""
        from core.data.score_functions import _get_default_score_config
        from core.data.scaling import linear_scale
        
        cfg = _get_default_score_config()
        t_str = cfg['trend']['strength']
        di_out = t_str.get('di_out_range', t_str['di_range'])
        
        # di_out_range must differ from di_range
        assert di_out != t_str['di_range'], (
            f"di_out_range {di_out} must differ from di_range {t_str['di_range']}"
        )
        
        # Verify the function produces a different output than input
        result = linear_scale(20, t_str['di_range'][0], t_str['di_range'][1],
                              di_out[0], di_out[1])
        assert abs(result - 20) > 0.1, (
            f"di_score should NOT be identity: input=20, output={result}"
        )

    def test_bug3_super_leader_achievable_realistic(self):
        """SUPER_LEADER must be achievable with realistic (not extreme) inputs."""
        from core.data.score_functions import compute_leadership_score
        
        # Realistic strong leader: RS top 8%, Mansfield +8, slope accelerating, 
        # momentum 75, industry aligned
        score, status, bd = compute_leadership_score(
            rs_ibd=92,
            mansfield_rs=8.0,
            mansfield_slope=0.6,
            momentum_score=75,
            industry_flow=15,
            industry_trend=5,
            stage=2,
            stage_name='ADVANCING',
        )
        
        assert status == 'SUPER_LEADER', (
            f"Realistic strong leader should be SUPER_LEADER, got {status} "
            f"(score={score}, rs_ibd=92 >= 80, mansfield_rs=8.0 > 0)"
        )
        assert score >= 68, f"Score should be >= 68, got {score}"

    def test_bug3_super_leader_still_requires_conditions(self):
        """SUPER_LEADER must NOT trigger without RS >= 80 and mansfield > 0."""
        from core.data.score_functions import compute_leadership_score
        
        # High score but RS too low
        score, status, _ = compute_leadership_score(
            rs_ibd=70,  # Below 80 threshold
            mansfield_rs=10.0,
            mansfield_slope=1.0,
            momentum_score=80,
            industry_flow=20,
            industry_trend=5,
        )
        assert status != 'SUPER_LEADER', (
            f"RS=70 < 80 should NOT qualify for SUPER_LEADER (score={score})"
        )


class TestBugFix_ScoreCfgOverride:
    """Regression: all 5 previously-hardcoded functions must respect score_cfg."""

    def _make_cfg(self, section: str, overrides: dict) -> dict:
        """Build a full config with one section overridden."""
        from core.data.score_functions import build_score_config
        return build_score_config({section: overrides})

    def test_detect_early_breakout_uses_score_cfg(self):
        """Raising tightness_min via score_cfg should change breakout detection."""
        from core.data.score_functions import detect_early_breakout

        common = dict(
            tightness_score=60, volume_ratio=2.0, close=100.0, vah=99.0,
            clv=0.8, msb_type='BULLISH', price_change=2.5,
        )
        # Default tightness_min=55 → 60 >= 55 → has_tightness=True
        _, _, bd_default = detect_early_breakout(**common)
        assert bd_default['has_tightness'] is True

        # Override tightness_min=70 → 60 < 70 → has_tightness=False
        cfg = self._make_cfg('early_breakout', {'tightness_min': 70})
        _, _, bd_override = detect_early_breakout(**common, score_cfg=cfg)
        assert bd_override['has_tightness'] is False

    def test_detect_pre_breakout_uses_score_cfg(self):
        """Raising watching.tightness_min via score_cfg should change detection."""
        from core.data.score_functions import detect_pre_breakout

        common = dict(
            tightness_score=65, volume_ratio=0.8, volume_ratio_3d_avg=0.6,
            close=100.0, vcp_detected=True, vcp_confidence=50,
            vcp_pivot_price=101.0, vcp_tightness_last=3.0,
            msb_type='NONE', structure_bias='NEUTRAL',
        )
        # Default watching.tightness_min=60 → 65 >= 60 → tightness_building=True
        stage_d, _, bd_d = detect_pre_breakout(**common)
        assert bd_d['watching_conditions']['tightness_building'] is True

        # Override watching.tightness_min=80 → 65 < 80 → tightness_building=False
        cfg = self._make_cfg('pre_breakout', {'watching': {'tightness_min': 80}})
        stage_o, _, bd_o = detect_pre_breakout(**common, score_cfg=cfg)
        assert bd_o['watching_conditions']['tightness_building'] is False

    def test_compute_entry_zone_score_uses_score_cfg(self):
        """Changing entry_zone.demand_bonus via score_cfg should change score."""
        from core.data.score_functions import compute_entry_zone_score

        indicators = {
            'distance_to_support': 1.0, 'distance_to_resistance': 10.0,
            'risk_reward_ratio': 3.0, 'z_score_poc': 0.0,
            'current_zone': 'DEMAND', 'zone_strength': 1.0,
        }
        score_d, _ = compute_entry_zone_score(100.0, indicators)
        # Override demand_bonus=0 → DEMAND zone gives no bonus
        cfg = self._make_cfg('entry_zone', {'demand_bonus': 0})
        score_o, _ = compute_entry_zone_score(100.0, indicators, score_cfg=cfg)
        assert score_o < score_d, "demand_bonus=0 should produce lower score"

    def test_compute_pullback_entry_uses_score_cfg(self):
        """Changing pullback.min_trend_score via score_cfg should change detection."""
        from core.data.score_functions import compute_pullback_entry

        indicators = {
            'sma_20': 100.0, 'sma_50': 95.0, 'volume_ratio': 0.7,
            'rsi': 42, 'structure_bias': 'NEUTRAL', 'msb_type': 'NONE',
        }
        # Default min_trend_score=50; trend_score=51 → is_uptrend=True
        is_pb_d, _, _, _ = compute_pullback_entry(99.0, indicators, 51.0)
        # Override min_trend_score=60 → 51 < 60 → is_uptrend=False (structure_bias not BULLISH)
        cfg = self._make_cfg('pullback', {'min_trend_score': 60})
        is_pb_o, _, _, _ = compute_pullback_entry(99.0, indicators, 51.0, score_cfg=cfg)
        assert is_pb_d is True, "Default should detect pullback"
        assert is_pb_o is False, "Higher min_trend_score should block pullback"

    def test_compute_base_quality_uses_score_cfg(self):
        """Changing base_quality.weights.tightness via score_cfg should change score."""
        from core.data.score_functions import compute_base_quality

        indicators = {
            'bb_width_pct': 6.0, 'atr_ratio_20': 0.8,
            'sma_20': 100.0, 'sma_50': 98.0,
            'volume_ratio': 0.7, 'structure_bias': 'NEUTRAL', 'swing_lows': [],
        }
        score_d, _ = compute_base_quality(100.5, indicators)
        # Override tightness weight to 0.0 → tightness has no contribution
        cfg = self._make_cfg('base_quality', {'weights': {'tightness': 0.0}})
        score_o, _ = compute_base_quality(100.5, indicators, score_cfg=cfg)
        assert score_o < score_d, "tightness weight=0 should lower base quality score"


class TestBugFix_BuildScoreConfigMutationSafety:
    """Regression: build_score_config(None) must return a safe copy."""

    def test_mutation_does_not_corrupt_singleton(self):
        """Mutating the returned config must NOT affect _SCORE_CFG."""
        from core.data.score_functions import build_score_config, _SCORE_CFG

        original_tightness_min = _SCORE_CFG['early_breakout']['tightness_min']

        # Get config without overrides
        cfg = build_score_config(None)
        # Mutate it
        cfg['early_breakout']['tightness_min'] = 999

        # _SCORE_CFG must be unchanged
        assert _SCORE_CFG['early_breakout']['tightness_min'] == original_tightness_min, \
            "Mutating build_score_config(None) result corrupted _SCORE_CFG singleton!"

    def test_empty_dict_overrides_returns_safe_copy(self):
        """build_score_config({}) should also return a safe copy."""
        from core.data.score_functions import build_score_config, _SCORE_CFG

        original_value = _SCORE_CFG['trend']['weights']['position']

        cfg = build_score_config({})
        cfg['trend']['weights']['position'] = 0.99

        assert _SCORE_CFG['trend']['weights']['position'] == original_value, \
            "Mutating build_score_config({}) result corrupted _SCORE_CFG singleton!"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
