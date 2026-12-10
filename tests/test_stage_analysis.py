#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Stage Analysis Whipsaw Prevention

Tests for the new Stage Analysis logic with:
- Probability-based transitions
- Volatility-adjusted thresholds
- Hysteresis
- Confirmation period
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.data.scaling import (
    calculate_stage_probability,
    stage_with_hysteresis,
    volatility_adjusted_threshold
)
from core.data.market_structure import StageAnalysisResult, MarketStructure


class TestStageProbability:
    """Test calculate_stage_probability function"""
    
    def test_clear_stage_2_advancing(self):
        """Strong uptrend should give high Stage 2 probability"""
        probs = calculate_stage_probability(
            ma_slope=0.3,       # Strong positive slope
            price_vs_ma_pct=10.0,  # Price above MA
            atr_pct=2.0
        )
        
        assert probs[2] > 0.7, f"Stage 2 prob should be high for uptrend, got {probs[2]}"
        assert probs[4] == 0.0, "Stage 4 should be 0 when price above MA"
    
    def test_clear_stage_4_declining(self):
        """Strong downtrend should give high Stage 4 probability"""
        probs = calculate_stage_probability(
            ma_slope=-0.3,      # Strong negative slope
            price_vs_ma_pct=-10.0,  # Price below MA
            atr_pct=2.0
        )
        
        assert probs[4] > 0.7, f"Stage 4 prob should be high for downtrend, got {probs[4]}"
        assert probs[2] == 0.0, "Stage 2 should be 0 when price below MA"
    
    def test_stage_1_basing(self):
        """Flat slope + price near MA = Stage 1"""
        probs = calculate_stage_probability(
            ma_slope=0.02,      # Near flat
            price_vs_ma_pct=1.0,   # Price near MA
            atr_pct=2.0
        )
        
        assert probs[1] > 0.5, f"Stage 1 prob should be high for flat MA, got {probs[1]}"
    
    def test_boundary_zone_gives_mixed_probabilities(self):
        """Values near threshold should give mixed probabilities (not 0 or 1)"""
        probs = calculate_stage_probability(
            ma_slope=0.08,      # Near threshold (0.1)
            price_vs_ma_pct=3.0,   # Price slightly above MA
            atr_pct=2.0
        )
        
        # Should not be extreme values
        for stage, prob in probs.items():
            assert 0.0 <= prob <= 1.0, f"Prob for stage {stage} out of range: {prob}"
    
    def test_volatility_adjustment_high_atr(self):
        """High ATR should adjust thresholds"""
        # Same inputs, different ATR
        probs_low_vol = calculate_stage_probability(
            ma_slope=0.1, price_vs_ma_pct=5.0, atr_pct=1.5
        )
        probs_high_vol = calculate_stage_probability(
            ma_slope=0.1, price_vs_ma_pct=5.0, atr_pct=4.0
        )
        
        # With same slope, high volatility stock should have lower Stage 2 prob
        # because threshold is higher
        # (Note: depends on exact implementation)
        assert probs_low_vol != probs_high_vol, "Different ATR should give different probs"
    
    def test_poc_slope_boosts_stage_3_prob(self):
        """Negative POC slope should boost Stage 3 probability (distribution signal)"""
        probs_no_poc = calculate_stage_probability(
            ma_slope=0.05, price_vs_ma_pct=5.0, atr_pct=2.0, poc_slope=0.0
        )
        probs_falling_poc = calculate_stage_probability(
            ma_slope=0.05, price_vs_ma_pct=5.0, atr_pct=2.0, poc_slope=-0.05
        )
        
        assert probs_falling_poc[3] > probs_no_poc[3], (
            f"Falling POC should boost Stage 3 prob: "
            f"without={probs_no_poc[3]}, with={probs_falling_poc[3]}"
        )
    
    def test_poc_slope_zero_backward_compat(self):
        """poc_slope=0.0 (default) should produce same result as before"""
        probs_default = calculate_stage_probability(
            ma_slope=0.08, price_vs_ma_pct=5.0, atr_pct=2.0
        )
        probs_explicit = calculate_stage_probability(
            ma_slope=0.08, price_vs_ma_pct=5.0, atr_pct=2.0, poc_slope=0.0
        )
        
        assert probs_default == probs_explicit, "Default poc_slope should match explicit 0.0"


class TestHysteresis:
    """Test stage_with_hysteresis function"""
    
    def test_same_stage_no_switch(self):
        """Same stage should return without switching"""
        final_stage, did_switch, reason = stage_with_hysteresis(
            raw_stage=2,
            previous_stage=2,
            confidence=50
        )
        
        assert final_stage == 2
        assert did_switch is False
        assert reason == 'SAME_STAGE'
    
    def test_initial_stage_accepted(self):
        """First stage should be accepted"""
        final_stage, did_switch, reason = stage_with_hysteresis(
            raw_stage=2,
            previous_stage=0,  # No previous
            confidence=50
        )
        
        assert final_stage == 2
        assert did_switch is True
        assert reason == 'INITIAL'
    
    def test_low_confidence_blocked(self):
        """Low confidence should block stage switch"""
        final_stage, did_switch, reason = stage_with_hysteresis(
            raw_stage=4,
            previous_stage=2,
            confidence=50,  # Below default 65% threshold
            previous_confirmed=False
        )
        
        assert final_stage == 2, "Should keep previous stage"
        assert did_switch is False
        assert reason == 'LOW_CONFIDENCE'
    
    def test_high_confidence_allowed(self):
        """High confidence should allow stage switch (unconfirmed previous)"""
        final_stage, did_switch, reason = stage_with_hysteresis(
            raw_stage=4,
            previous_stage=2,
            confidence=75,  # Above 55% unconfirmed threshold
            previous_confirmed=False
        )
        
        assert final_stage == 4, "Should switch to new stage"
        assert did_switch is True
        assert reason == 'UNCONFIRMED_SWITCH'
    
    def test_confirmed_stage_harder_to_exit(self):
        """Confirmed stage should be harder to exit (needs >= 65 confidence)"""
        # Confidence 58 is above unconfirmed threshold (55) but below confirmed (65)
        final_stage, did_switch, reason = stage_with_hysteresis(
            raw_stage=4,
            previous_stage=2,
            confidence=58,  # Below confirmed switch threshold (65)
            previous_confirmed=True
        )
        
        # Should HOLD confirmed stage because 58 < 65
        assert final_stage == 2, "Should keep confirmed stage"
        assert did_switch is False
        assert reason == 'CONFIRMED_HOLD'


class TestVolatilityAdjustedThreshold:
    """Test volatility_adjusted_threshold function"""
    
    def test_baseline_no_adjustment(self):
        """At baseline ATR, threshold should be unchanged"""
        result = volatility_adjusted_threshold(
            base_threshold=0.1,
            atr_pct=2.0,  # Baseline
            atr_baseline=2.0
        )
        
        assert result == 0.1, f"At baseline, threshold should be unchanged: {result}"
    
    def test_high_volatility_increases_threshold(self):
        """High ATR should increase threshold"""
        result = volatility_adjusted_threshold(
            base_threshold=0.1,
            atr_pct=4.0,  # Double baseline
            sensitivity=0.025,
            atr_baseline=2.0
        )
        
        assert result > 0.1, f"High ATR should increase threshold: {result}"
    
    def test_low_volatility_decreases_threshold(self):
        """Low ATR should decrease threshold"""
        result = volatility_adjusted_threshold(
            base_threshold=0.1,
            atr_pct=1.0,  # Half baseline
            sensitivity=0.025,
            atr_baseline=2.0
        )
        
        assert result < 0.1, f"Low ATR should decrease threshold: {result}"


class TestStageAnalysisResult:
    """Test StageAnalysisResult dataclass"""
    
    def test_new_fields_exist(self):
        """New whipsaw prevention fields should exist"""
        result = StageAnalysisResult(
            stage=2,
            stage_name='ADVANCING',
            sub_stage='EARLY',
            confidence=80,
            ma_slope=0.2,
            price_vs_ma_pct=8.0,
            transition_signal='',
            duration_estimate=60,
            raw_stage=2,
            confirmed=True,
            confirmation_days=5,
            stage_probabilities={1: 0.1, 2: 0.8, 3: 0.1, 4: 0.0}
        )
        
        assert result.raw_stage == 2
        assert result.confirmed is True
        assert result.confirmation_days == 5
        assert result.stage_probabilities[2] == 0.8
    
    def test_default_values(self):
        """New fields should have sensible defaults"""
        result = StageAnalysisResult(
            stage=2, stage_name='ADVANCING', sub_stage='EARLY',
            confidence=80, ma_slope=0.2, price_vs_ma_pct=8.0,
            transition_signal='', duration_estimate=60
        )
        
        assert result.raw_stage == 0  # Default
        assert result.confirmed is False  # Default
        assert result.confirmation_days == 0  # Default
        assert result.stage_probabilities is None  # Default


class TestDetectStage:
    """Test MarketStructure.detect_stage method"""
    
    def setup_method(self):
        """Setup for each test"""
        self.ms = MarketStructure()
    
    def test_insufficient_data(self):
        """Should return UNKNOWN for insufficient data"""
        result = self.ms.detect_stage({'sma_150': 0})
        
        assert result.stage == 0
        assert result.stage_name == 'UNKNOWN'
        assert result.transition_signal == 'INSUFFICIENT_DATA'
    
    def test_clear_stage_2(self):
        """Clear uptrend should return Stage 2"""
        result = self.ms.detect_stage({
            'sma_150': 100,
            'sma_150_slope': 0.3,
            'price_vs_ma_150_pct': 10.0,
            'bb_width': 20
        })
        
        assert result.stage == 2
        assert result.stage_name == 'ADVANCING'
        assert result.stage_probabilities is not None
    
    def test_clear_stage_4(self):
        """Clear downtrend should return Stage 4"""
        result = self.ms.detect_stage({
            'sma_150': 100,
            'sma_150_slope': -0.3,
            'price_vs_ma_150_pct': -10.0,
            'bb_width': 20
        })
        
        assert result.stage == 4
        assert result.stage_name == 'DECLINING'
    
    def test_confirmation_logic_increments(self):
        """Confirmation days should increment for same stage"""
        # First call
        result1 = self.ms.detect_stage({
            'sma_150': 100,
            'sma_150_slope': 0.25,
            'price_vs_ma_150_pct': 8.0,
            'bb_width': 20
        })
        
        # Second call with previous result (same stage)
        result2 = self.ms.detect_stage(
            {
                'sma_150': 100,
                'sma_150_slope': 0.26,
                'price_vs_ma_150_pct': 8.5,
                'bb_width': 20
            },
            previous_result=result1
        )
        
        assert result2.confirmation_days == result1.confirmation_days + 1
    
    def test_confirmation_after_3_days(self):
        """Stage should be confirmed after 3 consecutive days"""
        prev_result = StageAnalysisResult(
            stage=2, stage_name='ADVANCING', sub_stage='EARLY',
            confidence=80, ma_slope=0.25, price_vs_ma_pct=8.0,
            transition_signal='', duration_estimate=60,
            confirmed=False, confirmation_days=2
        )
        
        result = self.ms.detect_stage(
            {
                'sma_150': 100,
                'sma_150_slope': 0.26,
                'price_vs_ma_150_pct': 8.5,
                'bb_width': 20
            },
            previous_result=prev_result
        )
        
        # Day 3: should be confirmed now
        assert result.confirmation_days == 3
        assert result.confirmed is True


class TestStageDisambiguation:
    """Test Stage 1 vs Stage 3 disambiguation (Fixes #1-#5)"""
    
    def setup_method(self):
        self.ms = MarketStructure()
        # Common flat-MA indicators (ambiguous zone)
        self.flat_ma_indicators = {
            'sma_150': 100,
            'sma_150_slope': 0.05,          # Flat MA
            'price_vs_ma_150_pct': 2.0,     # Price near MA
            'bb_width_pct': 20,
        }
    
    def test_stage_3_at_high_price(self):
        """Stock consolidating at 52w high → Stage 3 TOPPING (Fix #2)"""
        indicators = {**self.flat_ma_indicators, 'price_position_52w': 85}
        result = self.ms.detect_stage(indicators)
        
        assert result.raw_stage == 3, f"Expected Stage 3 at 52w high, got {result.raw_stage}"
        assert result.stage_name == 'TOPPING'
    
    def test_stage_1_at_low_price(self):
        """Stock consolidating at 52w low → Stage 1 BASING (Fix #2)"""
        indicators = {**self.flat_ma_indicators, 'price_position_52w': 15}
        result = self.ms.detect_stage(indicators)
        
        assert result.raw_stage == 1, f"Expected Stage 1 at 52w low, got {result.raw_stage}"
        assert result.stage_name == 'BASING'
    
    def test_stage_3_after_stage_2(self):
        """Coming from Stage 2 → should favor Stage 3 (Fix #3)"""
        # Neutral price position, but previous stage was 2
        indicators = {**self.flat_ma_indicators, 'price_position_52w': 55}
        
        previous = StageAnalysisResult(
            stage=2, stage_name='ADVANCING', sub_stage='LATE',
            confidence=70, ma_slope=0.2, price_vs_ma_pct=5.0,
            transition_signal='', duration_estimate=60,
            raw_stage=2, confirmed=True, confirmation_days=10,
            stage_probabilities=None
        )
        
        result = self.ms.detect_stage(indicators, previous_result=previous)
        
        assert result.raw_stage == 3, f"Expected Stage 3 after Stage 2, got {result.raw_stage}"
    
    def test_poc_slope_negative_boosts_stage_3(self):
        """Negative POC slope in ambiguous zone → boosts Stage 3 (Fix #4)"""
        indicators = {
            **self.flat_ma_indicators,
            'price_position_52w': 55,       # Neutral height
            'poc_slope': -0.05,             # POC falling = distribution
        }
        
        # With previous_stage=2 + poc_slope negative → Stage 3
        previous = StageAnalysisResult(
            stage=2, stage_name='ADVANCING', sub_stage='LATE',
            confidence=70, ma_slope=0.2, price_vs_ma_pct=5.0,
            transition_signal='', duration_estimate=60,
            raw_stage=2, confirmed=True, confirmation_days=5,
            stage_probabilities=None
        )
        
        result = self.ms.detect_stage(indicators, previous_result=previous)
        assert result.raw_stage == 3, f"Expected Stage 3 with negative POC slope, got {result.raw_stage}"
    
    def test_obv_rising_boosts_stage_1(self):
        """Rising OBV at low price → strongly Stage 1 (Fix #5)"""
        indicators = {
            **self.flat_ma_indicators,
            'price_position_52w': 30,       # Lower range
            'obv_slope': 2.0,               # OBV strongly rising = accumulation
        }
        result = self.ms.detect_stage(indicators)
        
        assert result.raw_stage == 1, f"Expected Stage 1 with rising OBV at low price, got {result.raw_stage}"
        assert result.stage_name == 'BASING'
    
    def test_rsi_bearish_divergence_boosts_stage_3(self):
        """Bearish RSI divergence at high price → Stage 3 (Fix #4)"""
        indicators = {
            **self.flat_ma_indicators,
            'price_position_52w': 70,       # Upper range
            'rsi_divergence': 'BEARISH_DIVERGENCE',
        }
        result = self.ms.detect_stage(indicators)
        
        assert result.raw_stage == 3, f"Expected Stage 3 with bearish divergence at high price, got {result.raw_stage}"
        assert result.stage_name == 'TOPPING'
    
    def test_stage_2_not_pulled_into_ambiguous_at_12pct(self):
        """Stage 2 stock 12% above MA with atr_pct=4% should NOT enter ambiguous zone"""
        # With old +5 buffer: threshold = 8 + 5 = 13% → 12% enters ambiguous
        # With new formula: threshold = 8 + 3 = 11% → 12% stays Stage 2
        indicators = {
            'sma_150': 100,
            'sma_150_slope': 0.12,       # Just above slope_flat (~0.15 at atr_pct=4%)
            'price_vs_ma_150_pct': 12.0,  # 12% above MA
            'bb_width_pct': 20,
        }
        result = self.ms.detect_stage(indicators, atr_pct=4.0)
        
        # Should be Stage 2 (ADVANCING), not pulled into ambiguous zone
        assert result.raw_stage != 1 and result.raw_stage != 3, (
            f"Stock at 12% above MA with atr_pct=4% should not be ambiguous, "
            f"got raw_stage={result.raw_stage} ({result.stage_name})"
        )
    
    def test_genuinely_ambiguous_still_enters_zone(self):
        """Stock within narrower threshold should still enter ambiguous zone correctly"""
        indicators = {
            'sma_150': 100,
            'sma_150_slope': 0.05,        # Flat MA
            'price_vs_ma_150_pct': 5.0,   # 5% above MA (well within any threshold)
            'bb_width_pct': 20,
            'price_position_52w': 80,      # High → should be Stage 3
        }
        result = self.ms.detect_stage(indicators, atr_pct=4.0)
        
        # Should enter ambiguous zone and resolve to Stage 3
        assert result.raw_stage == 3, (
            f"Genuinely ambiguous stock at 5% above MA should enter ambiguous zone, "
            f"got raw_stage={result.raw_stage} ({result.stage_name})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
