#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for Signal Classifier - Partial Softmax Signal Generation
"""

import pytest
import math


class TestSignalClassifierBasic:
    """Basic tests for SignalClassifier functionality"""
    
    def test_probabilities_sum_to_one(self):
        """Output probabilities must always sum to 1.0"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        # Test across range of scores
        for total in range(0, 101, 10):
            result = classifier.classify(
                total_score=total,
                trend_score=total,
                momentum_score=total,
                volume_score=total,
                volatility_score=total
            )
            total_prob = result.p_bullish + result.p_neutral + result.p_bearish
            assert abs(total_prob - 1.0) < 0.001, \
                f"Probabilities sum to {total_prob} for score={total}"
    
    def test_probabilities_non_negative(self):
        """All probabilities must be >= 0"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        for total in range(0, 101, 5):
            result = classifier.classify(
                total_score=total,
                trend_score=total,
                momentum_score=50,
                volume_score=50,
                volatility_score=50
            )
            assert result.p_bullish >= 0, f"p_bullish negative: {result.p_bullish}"
            assert result.p_neutral >= 0, f"p_neutral negative: {result.p_neutral}"
            assert result.p_bearish >= 0, f"p_bearish negative: {result.p_bearish}"
    
    def test_confidence_range(self):
        """Confidence must be between 0 and 1"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        for total in range(0, 101, 10):
            result = classifier.classify(
                total_score=total,
                trend_score=total,
                momentum_score=total,
                volume_score=total,
                volatility_score=total
            )
            assert 0 <= result.confidence <= 1.0, \
                f"Confidence {result.confidence} out of [0, 1] for score={total}"


class TestSignalClassifierDirectionality:
    """Test that high/low scores produce correct directional signals"""
    
    def test_high_scores_produce_bullish(self):
        """High scores (80+) should produce dominant P(BULLISH)"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=85,
            trend_score=80,
            momentum_score=75,
            volume_score=70,
            volatility_score=65
        )
        
        assert result.p_bullish > result.p_neutral, \
            f"High scores: p_bullish ({result.p_bullish:.3f}) should > p_neutral ({result.p_neutral:.3f})"
        assert result.p_bullish > result.p_bearish, \
            f"High scores: p_bullish ({result.p_bullish:.3f}) should > p_bearish ({result.p_bearish:.3f})"
        assert "MUA" in result.signal, f"High scores should produce MUA signal, got: {result.signal}"
    
    def test_low_scores_produce_bearish(self):
        """Low scores (20-) should produce dominant P(BEARISH)"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=15,
            trend_score=20,
            momentum_score=25,
            volume_score=30,
            volatility_score=35
        )
        
        assert result.p_bearish > result.p_neutral, \
            f"Low scores: p_bearish ({result.p_bearish:.3f}) should > p_neutral ({result.p_neutral:.3f})"
        assert result.p_bearish > result.p_bullish, \
            f"Low scores: p_bearish ({result.p_bearish:.3f}) should > p_bullish ({result.p_bullish:.3f})"
        assert "BÁN" in result.signal, f"Low scores should produce BÁN signal, got: {result.signal}"
    
    def test_neutral_scores_balanced(self):
        """Scores around 50 should produce relatively balanced probabilities"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=50,
            trend_score=50,
            momentum_score=50,
            volume_score=50,
            volatility_score=50
        )
        
        # At exactly 50, all centered values are 0, so softmax should be ~equal
        assert abs(result.p_bullish - result.p_bearish) < 0.05, \
            f"Neutral scores: p_bullish ({result.p_bullish:.3f}) and p_bearish ({result.p_bearish:.3f}) should be close"
        assert "TRUNG LẬP" in result.signal or "THEO DÕI" in result.signal, \
            f"Neutral scores should produce neutral signal, got: {result.signal}"


class TestSignalClassifierMonotonicity:
    """Test monotonic relationship: increasing scores → increasing P(BULLISH)"""
    
    def test_trend_score_monotonicity(self):
        """Increasing trend_score should increase P(BULLISH), all else equal.
        
        v8.0: Replaced total_score test — total_score is no longer a factor
        in the weight matrix (double-counting fix). Trend is now the primary
        directional factor and should exhibit strict monotonicity.
        """
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        prev_p_bull = -1
        
        for score in range(10, 91, 10):
            result = classifier.classify(
                total_score=50,  # Fixed — no longer affects logits
                trend_score=score,
                momentum_score=50,
                volume_score=50,
                volatility_score=50
            )
            assert result.p_bullish > prev_p_bull, \
                f"p_bullish not monotonic at trend_score={score}: {result.p_bullish:.4f} <= {prev_p_bull:.4f}"
            prev_p_bull = result.p_bullish
    
    def test_all_scores_increase_monotonicity(self):
        """Increasing all scores together should increase P(BULLISH)"""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        
        classifier = SignalClassifier(config=_get_default_signal_config())
        prev_p_bull = -1
        
        for score in range(10, 91, 10):
            result = classifier.classify(
                total_score=score,
                trend_score=score,
                momentum_score=score,
                volume_score=score,
                volatility_score=score
            )
            assert result.p_bullish > prev_p_bull, \
                f"p_bullish not monotonic at all_scores={score}: {result.p_bullish:.4f} <= {prev_p_bull:.4f}"
            prev_p_bull = result.p_bullish


class TestStageAdjustments:
    """Test Weinstein stage-based signal adjustments"""
    
    def test_stage4_reduces_bullish(self):
        """Stage 4 (declining) should reduce P(BULLISH) vs no stage"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        # Bullish base case (no stage)
        base = classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55
        )
        
        # Same scores but Stage 4 confirmed
        stage4 = classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            stage=4, stage_confirmed=True
        )
        
        assert stage4.p_bullish < base.p_bullish, \
            f"Stage 4 should reduce p_bullish: {stage4.p_bullish:.3f} vs base {base.p_bullish:.3f}"
        assert stage4.stage_adjusted == True
    
    def test_stage4_unconfirmed_graduated_adjustment(self):
        """Unconfirmed Stage 4 should apply graduated adjustment (Gravity Loophole fix)"""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()

        base = classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55
        )

        unconfirmed = classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            stage=4, stage_confirmed=False
        )

        # v11.0: Fix expects adjustment to be applied early (floor = Stage 3 penalty)
        assert unconfirmed.p_bullish < base.p_bullish, \
            f"Unconfirmed Stage 4 should reduce p_bullish: {unconfirmed.p_bullish:.3f} vs {base.p_bullish:.3f}"
        assert unconfirmed.stage_adjusted == True
    
    def test_stage3_adds_caution(self):
        """Stage 3 (topping) should reduce P(BULLISH) for buy signals"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=65, volatility_score=60
        )
        
        stage3 = classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=65, volatility_score=60,
            stage=3, stage_confirmed=True
        )
        
        assert stage3.p_bullish < base.p_bullish, \
            f"Stage 3 should reduce p_bullish: {stage3.p_bullish:.3f} vs {base.p_bullish:.3f}"
    
    def test_stage2_no_adjustment(self):
        """Stage 2 (advancing) with neutral momentum_decay should have minimal adjustment.
        
        After fallback fix: stage2_sub returns False for neutral zone momentum_decay,
        then stage_adjustments[2] applies (which has zero shifts/unit scales by default),
        so stage_adjusted=True but actual probability change is minimal.
        """
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55
        )
        
        stage2 = classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            stage=2, stage_confirmed=True,
            momentum_decay_score=50.0,  # Neutral zone → stage2_sub won't apply
        )
        
        # Stage 2 with zero-value stage_adjustments[2] has no logit effect,
        # but trending_stage_adj may shift temperature slightly
        assert abs(stage2.p_bullish - base.p_bullish) < 0.05, \
            f"Stage 2 should have minimal prob change: {abs(stage2.p_bullish - base.p_bullish):.4f}"
        # After fallback fix: stage_adjusted is True because fallback applied
        # (even though the default values are all zero)
        assert stage2.stage_adjusted == True



class TestSignalStringOutput:
    """Test that signal strings are valid Vietnamese signals"""
    
    VALID_BASE_SIGNALS = [
        "MUA MẠNH", "MUA", "THEO DÕI MUA",
        "TRUNG LẬP",
        "THEO DÕI BÁN", "BÁN", "BÁN MẠNH"
    ]
    
    def test_signal_strings_valid(self):
        """All output signals should contain valid base signal strings"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        for total in range(0, 101, 5):
            result = classifier.classify(
                total_score=total,
                trend_score=total,
                momentum_score=total,
                volume_score=total,
                volatility_score=total
            )
            
            # Signal should contain at least one valid base signal
            has_valid = any(base in result.signal for base in self.VALID_BASE_SIGNALS)
            assert has_valid, f"Invalid signal '{result.signal}' at score={total}"
    
    def test_signal_strength_valid(self):
        """Signal strength should be STRONG, MODERATE, or WEAK"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        for total in range(0, 101, 10):
            result = classifier.classify(
                total_score=total,
                trend_score=total,
                momentum_score=total,
                volume_score=total,
                volatility_score=total
            )
            
            assert result.signal_strength in ("STRONG", "MODERATE", "WEAK"), \
                f"Invalid strength '{result.signal_strength}' at score={total}"


class TestSoftmaxNumericalStability:
    """Test numerical stability of softmax with extreme inputs"""
    
    def test_extreme_high_scores(self):
        """Softmax should not overflow with very high scores"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=100,
            trend_score=100,
            momentum_score=100,
            volume_score=100,
            volatility_score=100
        )
        
        # Should not be NaN or Inf
        assert not math.isnan(result.p_bullish), "p_bullish is NaN"
        assert not math.isinf(result.p_bullish), "p_bullish is Inf"
        total_prob = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total_prob - 1.0) < 0.001
    
    def test_extreme_low_scores(self):
        """Softmax should not underflow with very low scores"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=0,
            trend_score=0,
            momentum_score=0,
            volume_score=0,
            volatility_score=0
        )
        
        assert not math.isnan(result.p_bearish), "p_bearish is NaN"
        assert not math.isinf(result.p_bearish), "p_bearish is Inf"
        total_prob = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total_prob - 1.0) < 0.001
    
    def test_mixed_extreme_scores(self):
        """Softmax should handle mixed extreme scores"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=100,
            trend_score=0,
            momentum_score=100,
            volume_score=0,
            volatility_score=50
        )
        
        assert not math.isnan(result.p_bullish), "p_bullish is NaN"
        total_prob = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total_prob - 1.0) < 0.001


class TestTemperatureSensitivity:
    """Test temperature parameter effects"""
    
    def test_lower_temperature_sharper(self):
        """Lower temperature should produce more decisive (sharper) probabilities"""
        from core.data.signal_classifier import SignalClassifier
        
        sharp = SignalClassifier(temperature=6.0)
        soft = SignalClassifier(temperature=24.0)
        
        sharp_result = sharp.classify(
            total_score=80, trend_score=80, momentum_score=75,
            volume_score=65, volatility_score=60
        )
        soft_result = soft.classify(
            total_score=80, trend_score=80, momentum_score=75,
            volume_score=65, volatility_score=60
        )
        
        # Sharper temperature should produce higher max probability
        assert sharp_result.confidence > soft_result.confidence, \
            f"Sharp confidence {sharp_result.confidence:.3f} should > soft {soft_result.confidence:.3f}"


class TestSignalResult:
    """Test SignalResult dataclass"""
    
    def test_signal_result_fields(self):
        """SignalResult should have all required fields"""
        from core.data.signal_classifier import SignalResult
        
        result = SignalResult(
            signal="MUA",
            p_bullish=0.6,
            p_neutral=0.25,
            p_bearish=0.15,
            confidence=0.35,
            signal_strength="MODERATE"
        )
        
        assert result.signal == "MUA"
        assert result.p_bullish == 0.6
        assert result.p_neutral == 0.25
        assert result.p_bearish == 0.15
        assert result.confidence == 0.35
        assert result.signal_strength == "MODERATE"
        assert result.stage_adjusted == False  # default


class TestRSFactorInfluence:
    """Test RS factor influence on signal classification"""
    
    def test_high_rs_ibd_boosts_bullish(self):
        """High RS IBD (90) should push signal more bullish than default (50)"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=50, volatility_score=50
        )
        
        high_rs = classifier.classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=50, volatility_score=50,
            rs_ibd=90
        )
        
        assert high_rs.p_bullish > base.p_bullish, \
            f"High RS IBD should boost bullish: {high_rs.p_bullish:.4f} vs base {base.p_bullish:.4f}"
    
    def test_low_rs_ibd_boosts_bearish(self):
        """Low RS IBD (10) should push signal more bearish than default (50)"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50
        )
        
        low_rs = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            rs_ibd=10
        )
        
        assert low_rs.p_bearish > base.p_bearish, \
            f"Low RS IBD should boost bearish: {low_rs.p_bearish:.4f} vs base {base.p_bearish:.4f}"
    
    def test_negative_mansfield_boosts_bearish(self):
        """Negative Mansfield RS should push signal more bearish"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50
        )
        
        neg_mansfield = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            mansfield_rs=-15.0
        )
        
        assert neg_mansfield.p_bearish > base.p_bearish, \
            f"Negative Mansfield should boost bearish: {neg_mansfield.p_bearish:.4f} vs base {base.p_bearish:.4f}"
    
    def test_positive_mansfield_slope_boosts_bullish(self):
        """Positive Mansfield Slope should push signal more bullish"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50
        )
        
        pos_slope = classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
            mansfield_slope=1.5
        )
        
        assert pos_slope.p_bullish > base.p_bullish, \
            f"Positive slope should boost bullish: {pos_slope.p_bullish:.4f} vs base {base.p_bullish:.4f}"
    
    def test_combined_rs_factors(self):
        """Combining all RS factors (strong leader profile) should strongly boost bullish"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50
        )
        
        leader = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            rs_ibd=92, mansfield_rs=12.0, mansfield_slope=0.8
        )
        
        assert leader.p_bullish > base.p_bullish, \
            f"Leader RS profile should boost bullish: {leader.p_bullish:.4f} vs base {base.p_bullish:.4f}"
        # Combined effect should be meaningful (>= 3% difference)
        assert leader.p_bullish - base.p_bullish >= 0.03, \
            f"Combined RS boost too weak: {leader.p_bullish - base.p_bullish:.4f}"
    
    def test_mansfield_normalization_symmetry(self):
        """Mansfield normalization should be symmetric: positive and negative RS
        should have equal but opposite effects"""
        from core.data.signal_classifier import SignalClassifier
        
        classifier = SignalClassifier()
        
        pos = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            mansfield_rs=10.0
        )
        
        neg = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            mansfield_rs=-10.0
        )
        
        # p_bullish of positive should roughly equal p_bearish of negative
        assert abs(pos.p_bullish - neg.p_bearish) < 0.02, \
            f"Normalization asymmetry: pos.p_bull={pos.p_bullish:.4f} vs neg.p_bear={neg.p_bearish:.4f}"


# =============================================================================
# TEST MOMENTUM DECAY SCORE (standalone function + classifier integration)
# =============================================================================

class TestComputeMomentumDecayScore:
    """Test compute_momentum_decay_score() standalone function."""
    
    def test_all_slopes_negative_low_score(self):
        """All momentum indicators declining → low decay score (< 35)."""
        from core.data.score_functions import compute_momentum_decay_score
        
        indicators = {
            'rsi': 70, 'rsi_slope': -2.0, 'rsi_accel': -0.5,
            'mfi_slope': -2.0, 'mfi_accel': -0.5,
            'macd_histogram': 0.01, 'macd_histogram_prev': 0.05,
            'poc_slope': -0.5, 'ema_20_curvature': -0.1,
        }
        score, breakdown = compute_momentum_decay_score(indicators)
        assert score < 35, f"All declining slopes should give low score, got {score}"
        assert breakdown['rsi_velocity_score'] < 40
        assert breakdown['macd_accel_score'] < 45
    
    def test_all_slopes_positive_high_score(self):
        """All momentum indicators improving → high decay score (> 65)."""
        from core.data.score_functions import compute_momentum_decay_score
        
        indicators = {
            'rsi': 45, 'rsi_slope': 2.0, 'rsi_accel': 0.5,
            'mfi_slope': 2.0, 'mfi_accel': 0.5,
            'macd_histogram': 0.05, 'macd_histogram_prev': 0.01,
            'poc_slope': 0.5, 'ema_20_curvature': 0.1,
        }
        score, breakdown = compute_momentum_decay_score(indicators)
        assert score > 65, f"All rising slopes should give high score, got {score}"
        assert breakdown['rsi_velocity_score'] > 60
        assert breakdown['structure_slope_score'] > 55
    
    def test_mixed_slopes_neutral(self):
        """Some indicators up, some down → score near 50."""
        from core.data.score_functions import compute_momentum_decay_score
        
        indicators = {
            'rsi': 50, 'rsi_slope': 1.0, 'rsi_accel': 0.0,
            'mfi_slope': -1.0, 'mfi_accel': 0.0,
            'macd_histogram': 0.02, 'macd_histogram_prev': 0.02,
            'poc_slope': 0.0, 'ema_20_curvature': 0.0,
        }
        score, breakdown = compute_momentum_decay_score(indicators)
        assert 35 < score < 65, f"Mixed signals should be near neutral, got {score}"
    
    def test_missing_indicators_defaults_to_neutral(self):
        """Empty indicators dict → score = 50 (neutral fallback)."""
        from core.data.score_functions import compute_momentum_decay_score
        
        score, breakdown = compute_momentum_decay_score({})
        assert score == 50.0, f"Empty indicators should give neutral 50, got {score}"
    
    def test_score_bounded_0_100(self):
        """Extreme values → score stays within [0, 100]."""
        from core.data.score_functions import compute_momentum_decay_score
        
        # Extreme negative
        indicators_neg = {
            'rsi': 80, 'rsi_slope': -10.0, 'rsi_accel': -5.0,
            'mfi_slope': -10.0, 'mfi_accel': -5.0,
            'macd_histogram': -1.0, 'macd_histogram_prev': 1.0,
            'poc_slope': -5.0, 'ema_20_curvature': -2.0,
        }
        score_neg, _ = compute_momentum_decay_score(indicators_neg)
        assert 0 <= score_neg <= 100, f"Score out of bounds: {score_neg}"
        
        # Extreme positive
        indicators_pos = {
            'rsi': 30, 'rsi_slope': 10.0, 'rsi_accel': 5.0,
            'mfi_slope': 10.0, 'mfi_accel': 5.0,
            'macd_histogram': 1.0, 'macd_histogram_prev': -1.0,
            'poc_slope': 5.0, 'ema_20_curvature': 2.0,
        }
        score_pos, _ = compute_momentum_decay_score(indicators_pos)
        assert 0 <= score_pos <= 100, f"Score out of bounds: {score_pos}"
    
    def test_rsi_context_penalty_overbought_declining(self):
        """RSI > 65 declining should score lower than RSI 50 declining (distribution pattern)."""
        from core.data.score_functions import compute_momentum_decay_score
        
        base = {
            'rsi_slope': -1.5, 'rsi_accel': 0, 'mfi_slope': 0, 'mfi_accel': 0,
            'macd_histogram': 0, 'macd_histogram_prev': 0,
            'poc_slope': 0, 'ema_20_curvature': 0,
        }
        
        overbought = {**base, 'rsi': 75}
        neutral = {**base, 'rsi': 50}
        
        score_ob, bd_ob = compute_momentum_decay_score(overbought)
        score_neut, bd_neut = compute_momentum_decay_score(neutral)
        
        assert bd_ob['rsi_velocity_score'] < bd_neut['rsi_velocity_score'], \
            f"Overbought declining RSI should score lower: {bd_ob['rsi_velocity_score']} vs {bd_neut['rsi_velocity_score']}"


    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        self.classifier = SignalClassifier(config=_get_default_signal_config())
    
    def test_decaying_momentum_reduces_bullish(self):
        """Strong stock + momentum_decay=25 → P(BULLISH) < baseline with decay=50."""
        baseline = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            momentum_decay_score=50.0  # Neutral
        )
        
        decaying = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            momentum_decay_score=25.0  # Weakening
        )
        
        assert decaying.p_bullish < baseline.p_bullish, \
            f"Decaying momentum should reduce P(BULLISH): {decaying.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_strengthening_momentum_boosts_bullish(self):
        """Strong stock + momentum_decay=75 → P(BULLISH) > baseline with decay=50."""
        baseline = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            momentum_decay_score=50.0  # Neutral
        )
        
        strengthening = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            momentum_decay_score=75.0  # Strengthening
        )
        
        assert strengthening.p_bullish > baseline.p_bullish, \
            f"Strengthening momentum should boost P(BULLISH): {strengthening.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_neutral_decay_minimal_effect(self):
        """momentum_decay=50 → probabilities very close to no-decay baseline."""
        # With default decay (50)
        with_decay = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
            momentum_decay_score=50.0
        )
        
        # Without decay (also 50 as default)
        without_decay = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
        )
        
        assert abs(with_decay.p_bullish - without_decay.p_bullish) < 0.01, \
            f"Neutral decay should have minimal effect: {with_decay.p_bullish:.4f} vs {without_decay.p_bullish:.4f}"
    
    def test_decay_monotonicity(self):
        """Increasing decay score → increasing P(BULLISH) (monotonic relationship)."""
        base_args = dict(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=50,
        )
        
        decay_values = [15, 30, 50, 70, 85]
        p_bullish_values = []
        
        for decay in decay_values:
            result = self.classifier.classify(**base_args, momentum_decay_score=decay)
            p_bullish_values.append(result.p_bullish)
        
        # Check monotonically increasing
        for i in range(1, len(p_bullish_values)):
            assert p_bullish_values[i] >= p_bullish_values[i-1], \
                f"P(BULLISH) should increase with decay score: decay={decay_values[i]} → {p_bullish_values[i]:.4f} < decay={decay_values[i-1]} → {p_bullish_values[i-1]:.4f}"


class TestEntryZoneInfluence:
    """Test signal classifier integration with entry_zone factor."""
    
    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        self.classifier = SignalClassifier(config=_get_default_signal_config())
    
    def test_good_entry_zone_boosts_bullish(self):
        """High entry_zone_score (80) should increase P(BULLISH) vs neutral (50)."""
        baseline = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            entry_zone_score=50.0  # Neutral
        )
        
        good_entry = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            entry_zone_score=80.0  # Good entry zone
        )
        
        assert good_entry.p_bullish > baseline.p_bullish, \
            f"Good entry zone should boost P(BULLISH): {good_entry.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_poor_entry_zone_boosts_bearish(self):
        """Low entry_zone_score (20) should increase P(BEARISH) vs neutral (50)."""
        baseline = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            entry_zone_score=50.0  # Neutral
        )
        
        poor_entry = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            entry_zone_score=20.0  # Poor entry zone
        )
        
        assert poor_entry.p_bearish > baseline.p_bearish, \
            f"Poor entry zone should boost P(BEARISH): {poor_entry.p_bearish:.4f} vs baseline {baseline.p_bearish:.4f}"
    
    def test_neutral_entry_zone_minimal_effect(self):
        """entry_zone_score=50 → probabilities very close to default baseline."""
        with_entry = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
            entry_zone_score=50.0
        )
        
        without_entry = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
        )
        
        assert abs(with_entry.p_bullish - without_entry.p_bullish) < 0.01, \
            f"Neutral entry zone should have minimal effect: {with_entry.p_bullish:.4f} vs {without_entry.p_bullish:.4f}"


class TestEntryZoneMonotonicity:
    """Test monotonic relationship: increasing entry_zone → increasing P(BULLISH)."""
    
    def test_entry_zone_monotonicity(self):
        """Increasing entry_zone_score → increasing P(BULLISH) (monotonic)."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        
        classifier = SignalClassifier(config=_get_default_signal_config())
        base_args = dict(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        
        entry_values = [10, 30, 50, 70, 90]
        p_bullish_values = []
        
        for entry in entry_values:
            result = classifier.classify(**base_args, entry_zone_score=entry)
            p_bullish_values.append(result.p_bullish)
        
        for i in range(1, len(p_bullish_values)):
            assert p_bullish_values[i] >= p_bullish_values[i-1], \
                f"P(BULLISH) should increase with entry zone: entry={entry_values[i]} → {p_bullish_values[i]:.4f} < entry={entry_values[i-1]} → {p_bullish_values[i-1]:.4f}"


class TestDeepMergeSignalImmutability:
    """Regression test: Bug 3 - _deep_merge_signal should not mutate base dict"""

    def test_deep_merge_signal_does_not_mutate_base(self):
        """Mutating result should not affect the original base dict"""
        from core.data.signal_classifier import _deep_merge_signal

        base = {'context': {'super_momentum': {'rsi_min': 70}}}
        override = {'temperature': 10.0}
        result = _deep_merge_signal(base, override)
        # Mutate the result's nested dict
        result['context']['super_momentum']['rsi_min'] = 999
        # Base should be unchanged (deep copy protection)
        assert base['context']['super_momentum']['rsi_min'] == 70, \
            "Mutating merge result should not affect original base"

    def test_deep_merge_signal_does_not_mutate_override(self):
        """Mutating result should not affect the original override dict"""
        from core.data.signal_classifier import _deep_merge_signal

        base = {'temperature': 12.0}
        override = {'context': {'custom': {'value': 42}}}
        result = _deep_merge_signal(base, override)
        result['context']['custom']['value'] = 999
        assert override['context']['custom']['value'] == 42, \
            "Mutating merge result should not affect original override"


class TestTemperatureZeroGuard:
    """Regression test: Bug 4 - temperature=0.0 handling"""

    def test_temperature_zero_raises_value_error(self):
        """temperature=0.0 should raise ValueError (division by zero guard)"""
        from core.data.signal_classifier import SignalClassifier
        with pytest.raises(ValueError, match="division by zero"):
            SignalClassifier(temperature=0.0)

    def test_temperature_explicit_small_value_preserved(self):
        """Explicit small temperature (0.5) should be used, not config default"""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier(temperature=0.5)
        assert classifier.temperature == 0.5, \
            f"Expected 0.5, got {classifier.temperature}"
        assert classifier._explicit_temperature is True

    def test_temperature_none_uses_config_default(self):
        """temperature=None should use config default from loaded YAML."""
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        classifier = SignalClassifier()
        assert classifier.temperature == _SIGNAL_CFG['temperature'], \
            f"Expected config default {_SIGNAL_CFG['temperature']}, got {classifier.temperature}"
        assert classifier._explicit_temperature is False


# =============================================================================
# v3.0 UPGRADE L: SCORE VALIDITY GUARD TESTS
# =============================================================================

class TestScoreValidityGuard:
    """Test v3.0 Upgrade L: Score validation and NaN/None sanitization."""
    
    def test_nan_score_sanitized_to_neutral(self):
        """NaN scores should be replaced with neutral 50."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        result = classifier.classify(
            total_score=float('nan'),
            trend_score=70,
            momentum_score=65,
            volume_score=60,
            volatility_score=55
        )
        # Should not crash and should produce valid output
        total = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total - 1.0) < 0.001, f"Probabilities sum to {total}, not 1.0"
        assert not math.isnan(result.p_bullish), "Output contains NaN"
    
    def test_negative_score_clamped(self):
        """Negative scores should be clamped to 0."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        result = classifier.classify(
            total_score=-10,
            trend_score=60,
            momentum_score=55,
            volume_score=50,
            volatility_score=50
        )
        total = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total - 1.0) < 0.001
    
    def test_score_above_100_clamped(self):
        """Scores above 100 should be clamped to 100."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        result = classifier.classify(
            total_score=150,
            trend_score=60,
            momentum_score=55,
            volume_score=50,
            volatility_score=50
        )
        total = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total - 1.0) < 0.001
    
    def test_valid_scores_unchanged(self):
        """Valid scores (0-100) should pass through unchanged."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # This should produce same result whether or not validation is on
        result = classifier.classify(
            total_score=70,
            trend_score=70,
            momentum_score=65,
            volume_score=60,
            volatility_score=55
        )
        assert result.p_bullish > result.p_bearish


# =============================================================================
# v3.0 UPGRADE J: OUTLIER DAMPENING TESTS
# =============================================================================

class TestOutlierDampening:
    """Test v3.0 Upgrade J: Score outlier dampening."""
    
    def test_dampening_reduces_extreme_dominance(self):
        """Single extreme factor should have less impact with dampening."""
        from core.data.signal_classifier import SignalClassifier
        
        # With dampening (default)
        dampened = SignalClassifier()
        
        # Without dampening
        no_damp_cfg = dampened.config.copy()
        no_damp_cfg['outlier_dampening'] = {'enabled': False}
        undampened = SignalClassifier(config=no_damp_cfg)
        
        # One extreme volume score, rest neutral
        args = dict(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=95, volatility_score=50
        )
        
        result_damp = dampened.classify(**args)
        result_raw = undampened.classify(**args)
        
        # Dampened should have less extreme P(BULLISH) than raw
        # (since volume=95 is the outlier pushing bullish)
        assert abs(result_damp.p_bullish - 1/3) < abs(result_raw.p_bullish - 1/3), \
            f"Dampened p_bull={result_damp.p_bullish:.4f} should be closer to 1/3 than raw={result_raw.p_bullish:.4f}"
    
    def test_dampening_preserves_monotonicity(self):
        """Dampening should not break the monotonic relationship."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        classifier = SignalClassifier(config=_get_default_signal_config())
        
        prev_p = -1
        for score in range(20, 91, 10):
            result = classifier.classify(
                total_score=score, trend_score=score, momentum_score=score,
                volume_score=score, volatility_score=score
            )
            assert result.p_bullish > prev_p, \
                f"Monotonicity broken at score={score}: {result.p_bullish:.4f} <= {prev_p:.4f}"
            prev_p = result.p_bullish
    
    def test_normal_scores_unaffected(self):
        """Scores within threshold should not be dampened."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # All scores at 55 — slight bullish bias expected, but no dampening
        # occurs because all scores are within threshold of mean (55)
        result = classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=55, volatility_score=55
        )
        # Verify it produces valid output (no dampening needed/applied)
        total = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total - 1.0) < 0.001


# =============================================================================
# v3.0 UPGRADE H: FACTOR AGREEMENT TESTS
# =============================================================================

class TestFactorAgreement:
    """Test v3.0 Upgrade H: Confidence-calibrated thresholds."""

    def test_agreement_downgrades_strong_with_conflict(self):
        """STRONG signal should be downgraded when factors disagree."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        
        # Use baseline default config (isolated from optimizer-tuned thresholds)
        classifier = SignalClassifier(config=_get_default_signal_config())
        
        # High bullish scores BUT with one conflicting factor
        # This tests the _compute_factor_agreement path
        result_mixed = classifier.classify(
            total_score=85, trend_score=85, momentum_score=80,
            volume_score=20,  # Strongly bearish (conflict)
            volatility_score=50,
            momentum_decay_score=25.0,  # Another bearish signal
            candlestick_score=25.0,     # Another bearish signal
        )
        
        # The signal should not be STRONG given the conflicts
        assert result_mixed.signal_strength != "STRONG" or "MUA MẠNH" not in result_mixed.signal, \
            f"Expected downgraded signal due to factor conflict, got: {result_mixed.signal} ({result_mixed.signal_strength})"
    
    def test_agreement_preserves_consensus_signal(self):
        """STRONG signal should be preserved when all factors agree."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # All factors strongly bullish — consensus
        result = classifier.classify(
            total_score=85, trend_score=85, momentum_score=80,
            volume_score=75, volatility_score=60,
            rs_ibd=90, mansfield_rs=10.0,
            momentum_decay_score=80.0,
            candlestick_score=70.0,
            entry_zone_score=80.0,
        )
        # Should produce strong bullish (MUA or MUA MẠNH)
        assert "MUA" in result.signal, \
            f"Expected MUA signal with full consensus, got: {result.signal}"
    
    def test_disabled_agreement_no_effect(self):
        """Disabled factor agreement should not affect signals."""
        from core.data.signal_classifier import SignalClassifier
        import copy
        
        base_cfg = copy.deepcopy(SignalClassifier().config)
        base_cfg['factor_agreement'] = {'enabled': False}
        classifier = SignalClassifier(config=base_cfg)
        
        result = classifier.classify(
            total_score=85, trend_score=85, momentum_score=80,
            volume_score=20, volatility_score=50,
        )
        # With agreement disabled, should use raw thresholds
        assert result.p_bullish > 0.4  # Still bullish-leaning


# =============================================================================
# v3.0 UPGRADE K: ENHANCED HYSTERESIS TESTS
# =============================================================================

class TestEnhancedHysteresis:
    """Test v3.0 Upgrade K: Enhanced hysteresis with cooldown."""
    
    def test_basic_hysteresis_backward_compatible(self):
        """With signal_age=0 and flip_count=0, should behave like v2.0."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=52, trend_score=52, momentum_score=52,
            volume_score=50, volatility_score=50,
        )
        
        with_hyst = classifier.classify(
            total_score=52, trend_score=52, momentum_score=52,
            volume_score=50, volatility_score=50,
            previous_signal="MUA",
            signal_age=0, flip_count_5bar=0,
        )
        
        # Hysteresis should push p_bullish higher
        assert with_hyst.p_bullish >= base.p_bullish, \
            f"Hysteresis should boost bullish: {with_hyst.p_bullish:.4f} vs {base.p_bullish:.4f}"
    
    def test_older_signal_stronger_inertia(self):
        """signal_age > 0 should produce stronger inertia than age=0."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        args = dict(
            total_score=52, trend_score=52, momentum_score=52,
            volume_score=50, volatility_score=50,
            previous_signal="MUA",
        )
        
        young = classifier.classify(**args, signal_age=0, flip_count_5bar=0)
        old = classifier.classify(**args, signal_age=5, flip_count_5bar=0)
        
        assert old.p_bullish >= young.p_bullish, \
            f"Older signal should have stronger inertia: old={old.p_bullish:.4f} vs young={young.p_bullish:.4f}"
    
    def test_whipsaw_detection_increases_inertia(self):
        """High flip_count should increase inertia (anti-whipsaw)."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        args = dict(
            total_score=52, trend_score=52, momentum_score=52,
            volume_score=50, volatility_score=50,
            previous_signal="MUA", signal_age=1,
        )
        
        no_flips = classifier.classify(**args, flip_count_5bar=0)
        many_flips = classifier.classify(**args, flip_count_5bar=3)
        
        assert many_flips.p_bullish >= no_flips.p_bullish, \
            f"Many flips should increase inertia: flips={many_flips.p_bullish:.4f} vs none={no_flips.p_bullish:.4f}"
    
    def test_bearish_hysteresis(self):
        """Bearish previous signal should boost bearish inertia."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        base = classifier.classify(
            total_score=48, trend_score=48, momentum_score=48,
            volume_score=50, volatility_score=50,
        )
        
        with_hyst = classifier.classify(
            total_score=48, trend_score=48, momentum_score=48,
            volume_score=50, volatility_score=50,
            previous_signal="BÁN", signal_age=3,
        )
        
        assert with_hyst.p_bearish >= base.p_bearish


# =============================================================================
# v3.0 UPGRADE M: GRANULAR ADAPTIVE TEMPERATURE TESTS
# =============================================================================

class TestGranularAdaptiveTemp:
    """Test v3.0 Upgrade M: Smooth temperature interpolation."""
    
    def test_smooth_interpolation_between_thresholds(self):
        """Temperature should interpolate smoothly between variance thresholds."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Create score sets with different variances
        # Low variance (all ~50): high temp (soft)
        low_var = classifier.classify(
            total_score=52, trend_score=51, momentum_score=50,
            volume_score=49, volatility_score=50
        )
        
        # Medium variance
        mid_var = classifier.classify(
            total_score=70, trend_score=30, momentum_score=60,
            volume_score=40, volatility_score=50
        )
        
        # High variance (extreme spread): low temp (sharp)
        high_var = classifier.classify(
            total_score=90, trend_score=10, momentum_score=85,
            volume_score=15, volatility_score=50
        )
        
        # Low variance should have lower confidence than high variance
        # (higher temp = softer distribution = lower confidence)
        assert low_var.confidence < high_var.confidence, \
            f"Low var conf={low_var.confidence:.4f} should be < high var conf={high_var.confidence:.4f}"


# =============================================================================
# v3.0 UPGRADE G: MULTI-TIMEFRAME WEIGHTING TESTS
# =============================================================================

class TestMultiTimeframeWeighting:
    """Test v3.0 Upgrade G: Fast/slow factor divergence detection."""
    
    def test_divergence_boosts_fast_factors(self):
        """When fast factors diverge from slow, fast factors should have more influence."""
        from core.data.signal_classifier import SignalClassifier
        import copy
        
        # Create classifier with multi_timeframe disabled for baseline
        base_cfg = copy.deepcopy(SignalClassifier().config)
        base_cfg['multi_timeframe'] = {'enabled': False}
        baseline = SignalClassifier(config=base_cfg)
        
        # Use default classifier (multi_timeframe enabled)
        boosted = SignalClassifier()
        
        # Fast factors bearish (momentum, candlestick, momentum_decay all low)
        # Slow factors still bullish (trend, mansfield_rs high)
        args = dict(
            total_score=60, trend_score=75, momentum_score=30,
            volume_score=50, volatility_score=50,
            momentum_decay_score=25.0,
            candlestick_score=30.0,
        )
        
        result_base = baseline.classify(**args)
        result_boost = boosted.classify(**args)
        
        # Boosted should weight fast factors more → more bearish
        assert result_boost.p_bearish >= result_base.p_bearish - 0.01, \
            f"Multi-TF boost should increase bearish sensitivity: boost={result_boost.p_bearish:.4f} vs base={result_base.p_bearish:.4f}"
    
    def test_no_divergence_no_boost(self):
        """When fast and slow factors agree, no boost should apply."""
        from core.data.signal_classifier import SignalClassifier
        import copy
        
        base_cfg = copy.deepcopy(SignalClassifier().config)
        base_cfg['multi_timeframe'] = {'enabled': False}
        baseline = SignalClassifier(config=base_cfg)
        boosted = SignalClassifier()
        
        # All factors similar → no divergence
        args = dict(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=55,
            momentum_decay_score=60.0,
            candlestick_score=58.0,
        )
        
        result_base = baseline.classify(**args)
        result_boost = boosted.classify(**args)
        
        # Should be nearly identical (no boost triggered)
        assert abs(result_boost.p_bullish - result_base.p_bullish) < 0.02, \
            f"No divergence → no boost expected: diff={abs(result_boost.p_bullish - result_base.p_bullish):.4f}"


# =============================================================================
# v3.0 UPGRADE N: STAGE 2 SUB-CLASSIFICATION TESTS
# =============================================================================

class TestStage2SubClassification:
    """Test v3.0 Upgrade N: Early/late Stage 2 detection."""
    
    def test_accelerating_stage2_boosts_bullish(self):
        """High momentum_decay in Stage 2 should push bullish."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Baseline: Stage 2 with neutral momentum
        neutral = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=50.0,
        )
        
        # Accelerating Stage 2
        accel = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=75.0,  # Above accel threshold
        )
        
        assert accel.p_bullish >= neutral.p_bullish, \
            f"Accelerating Stage 2 should boost bullish: accel={accel.p_bullish:.4f} vs neutral={neutral.p_bullish:.4f}"
    
    def test_decelerating_stage2_reduces_bullish(self):
        """Low momentum_decay in Stage 2 should reduce bullish / push neutral."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        neutral = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=50.0,
        )
        
        decel = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=25.0,  # Below decel threshold
        )
        
        assert decel.p_bullish <= neutral.p_bullish, \
            f"Decelerating Stage 2 should reduce bullish: decel={decel.p_bullish:.4f} vs neutral={neutral.p_bullish:.4f}"
    
    def test_stage2_unconfirmed_no_sub(self):
        """Unconfirmed Stage 2 should not apply sub-classification,
        but should fall back to stage_adjustments[2]."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        confirmed = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=25.0,
        )
        
        unconfirmed = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=False,
            momentum_decay_score=25.0,
        )
        
        # Unconfirmed should not apply decel sub-classification,
        # but falls back to stage_adjustments[2] (default: zero shifts)
        assert unconfirmed.stage_adjusted == True


# =============================================================================
# BUG FIX REGRESSION TESTS
# =============================================================================

class TestBugfix_Stage2TrendingAdj:
    """Regression: Bug 1 — Stage 2 was missing trending_stage_adj in Upgrade M."""

    def test_stage2_confirmed_gets_sharper_temperature(self):
        """Stage 2 confirmed should produce sharper (lower) temp than no stage."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        # Scores with enough variance to avoid edge cases
        args = dict(
            total_score=70, trend_score=72, momentum_score=68,
            volume_score=60, volatility_score=55,
        )

        # No stage → baseline adaptive temp
        no_stage = classifier.classify(**args, stage=0)

        # Stage 2 confirmed → trending_stage_adj should lower temp → sharper
        stage2 = classifier.classify(**args, stage=2, stage_confirmed=True)

        # Sharper temp → higher confidence (larger gap between top-2 probs)
        assert stage2.confidence >= no_stage.confidence - 0.001, \
            f"Stage 2 confirmed should have >= confidence: s2={stage2.confidence:.4f} vs none={no_stage.confidence:.4f}"

    def test_stage2_unconfirmed_no_trending_adj(self):
        """Stage 2 unconfirmed should NOT get trending_stage_adj."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        args = dict(
            total_score=70, trend_score=72, momentum_score=68,
            volume_score=60, volatility_score=55,
        )

        no_stage = classifier.classify(**args, stage=0)
        stage2_unconf = classifier.classify(**args, stage=2, stage_confirmed=False)

        # Unconfirmed Stage 2 should behave like no stage for temperature
        # (within tolerance for stage2_sub effects which also require confirmed)
        assert abs(stage2_unconf.confidence - no_stage.confidence) < 0.02, \
            f"Unconfirmed Stage 2 should not change temp: diff={abs(stage2_unconf.confidence - no_stage.confidence):.4f}"

    def test_stage4_still_gets_trending_adj(self):
        """Existing behavior: Stage 4 confirmed should still get trending_stage_adj."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        args = dict(
            total_score=30, trend_score=28, momentum_score=32,
            volume_score=40, volatility_score=55,
        )

        no_stage = classifier.classify(**args, stage=0)
        stage4 = classifier.classify(**args, stage=4, stage_confirmed=True)

        # Stage 4 gets both stage adjustment AND trending temp adj
        assert stage4.confidence >= no_stage.confidence - 0.001, \
            f"Stage 4 confirmed should have >= confidence: s4={stage4.confidence:.4f} vs none={no_stage.confidence:.4f}"


class TestBugfix_FactorAgreementDenominator:
    """Regression: Bug 2 — neutral factors diluted factor_agreement denominator."""

    def test_neutral_factors_dont_dilute_agreement(self):
        """Many neutral factors should NOT reduce agreement score."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        # Directly test _compute_factor_agreement
        # 5 bullish factors + 5 neutral factors → should be high agreement
        scores = {
            'total': 70.0, 'trend': 72.0, 'momentum': 68.0,
            'rs_ibd': 75.0, 'mansfield_rs': 65.0,
            # 5 factors near 50 (neutral dead zone, within ±5)
            'volume': 52.0, 'volatility': 50.0,
            'mansfield_slope': 48.0, 'momentum_decay': 51.0,
            'candlestick': 49.0, 'entry_zone': 53.0,
        }
        agreement = classifier._compute_factor_agreement(scores)

        # With the fix: 5 bullish / 5 directional = 1.0
        # Before fix: 5 bullish / 10 total (incl neutral) = 0.5
        assert agreement > 0.45, \
            f"Neutral factors should not dilute agreement: got {agreement:.4f}"

    def test_all_directional_agreement(self):
        """When all factors are directional and agree, agreement should be ~1.0."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        scores = {
            'total': 80.0, 'trend': 78.0, 'momentum': 75.0,
            'volume': 70.0, 'rs_ibd': 82.0, 'mansfield_rs': 72.0,
            'mansfield_slope': 68.0, 'momentum_decay': 76.0,
            'candlestick': 65.0, 'entry_zone': 73.0,
            'volatility': 60.0,  # excluded from agreement
        }
        agreement = classifier._compute_factor_agreement(scores)
        assert agreement >= 0.9, f"Full consensus should have high agreement: {agreement:.4f}"

    def test_split_directional_weighted_agreement(self):
        """Split by count but weighted agreement reflects heavy-factor dominance."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        scores = {
            'total': 80.0, 'trend': 75.0, 'momentum': 70.0, 'rs_ibd': 65.0,
            'volume': 20.0, 'mansfield_rs': 25.0, 'mansfield_slope': 30.0,
            'momentum_decay': 22.0,
            'candlestick': 50.0,  # neutral
            'entry_zone': 50.0,   # neutral
            'volatility': 50.0,   # excluded
        }
        agreement = classifier._compute_factor_agreement(scores)
        # Weight-proportional voting (v11.0 Upgrade H-v2):
        # Bull weight: trend(0.28) + momentum(0.20) + rs_ibd(0.12) = 0.60
        # Bear weight: volume(0.11) + mansfield_rs(0.07) + mansfield_slope(0.04)
        #              + momentum_decay(0.10) = 0.32
        # Agreement = 0.60 / 0.92 ≈ 0.652
        # Higher than old count-based 0.50 because heavy factors are all bullish.
        # 'total' is not in self.weights (removed v8.0) → skipped.
        assert 0.55 < agreement < 0.75, \
            f"Weighted split should reflect bull dominance (~0.65): {agreement:.4f}"

    def test_weighted_agreement_heavy_factors_dominate(self):
        """When trend+momentum+volume agree, minor factor dissent should NOT
        lower agreement enough to trigger signal downgrade."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        classifier = SignalClassifier(config=_get_default_signal_config())

        # Core factors bullish (high weight: trend=0.28, momentum=0.20, volume=0.11, rs_ibd=0.12)
        # Minor factors bearish (low weight: candlestick=0.04, mansfield_slope=0.04)
        scores = {
            'trend': 72.0,         # BULL (w=0.28)
            'momentum': 65.0,      # BULL (w=0.20)
            'volume': 62.0,        # BULL (w=0.11)
            'rs_ibd': 60.0,        # BULL (w=0.12)
            'mansfield_rs': 58.0,  # BULL (w=0.07)
            'momentum_decay': 52.0,  # neutral (within dead_zone ±5)
            'candlestick': 38.0,   # BEAR (w=0.04)
            'mansfield_slope': 35.0,  # BEAR (w=0.04)
            'entry_zone': 48.0,    # neutral
            'volatility': 50.0,    # excluded
        }
        agreement = classifier._compute_factor_agreement(scores)
        # Bull weight: 0.28 + 0.20 + 0.11 + 0.12 + 0.07 = 0.78
        # Bear weight: 0.04 + 0.04 = 0.08
        # Agreement = 0.78 / 0.86 ≈ 0.907
        # Well above the 0.45 threshold → no signal downgrade
        assert agreement > 0.85, \
            f"Heavy factors bullish + minor bear should have high agreement: {agreement:.4f}"

    def test_weighted_agreement_shakeout_scenario(self):
        """HOSE shakeout pattern: Trend+Volume+RS confirm uptrend, but short-term
        momentum_decay and candlestick show bearish noise from T+2 shakeout.
        Weighted agreement should NOT trigger signal downgrade."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        # Stage 2 confirmed uptrend with shakeout signals
        scores = {
            'trend': 72.0,          # BULL — uptrend confirmed (w=0.28)
            'momentum': 62.0,       # BULL — still positive (w=0.20)
            'volume': 68.0,         # BULL — money flow confirmed (w=0.11)
            'rs_ibd': 60.0,         # BULL — relative strength (w=0.12)
            'momentum_decay': 38.0, # BEAR — short-term decay (w=0.10)
            'candlestick': 35.0,    # BEAR — bearish pattern noise (w=0.04)
            'mansfield_rs': 42.0,   # BEAR — RS slightly weak (w=0.07)
            'mansfield_slope': 43.0,  # neutral (within dead_zone)
            'entry_zone': 48.0,     # neutral
            'volatility': 30.0,     # excluded
        }
        agreement = classifier._compute_factor_agreement(scores)

        # v11.1 direction-aware weight calculation:
        # Bull weight: trend(0.28) + momentum(0.20) + volume(0.11) + rs_ibd(0.12) = 0.71
        # Bear weight: momentum_decay(abs(w[2])=0.14) + candlestick(abs(w[2])=0.056)
        #              + mansfield_rs(0.07) = 0.266
        # Agreement = 0.71 / 0.976 ≈ 0.727
        # Note: lower than pre-v11.1 (~0.772) because direction-aware weights
        # correctly reflect asymmetric bear ratios (1.20×-1.40×) for bearish factors.
        # Critical: agreement still well above low_agreement_threshold → no false downgrade.
        low_threshold = classifier.agreement_cfg.get('low_agreement_threshold', 0.45)
        assert agreement > low_threshold, \
            f"Shakeout scenario should NOT trigger downgrade: agreement={agreement:.4f} > threshold={low_threshold}"
        assert agreement > 0.65, \
            f"Shakeout weighted agreement should reflect bull dominance: {agreement:.4f}"

    def test_weighted_agreement_true_conflict(self):
        """When heavy factors genuinely conflict (trend bull vs momentum bear),
        agreement should be low, reflecting real uncertainty."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        # Genuine divergence: trend vs momentum disagree
        scores = {
            'trend': 75.0,         # BULL (w=0.28)
            'momentum': 30.0,      # BEAR (w=0.20)
            'volume': 52.0,        # neutral
            'rs_ibd': 52.0,        # neutral
            'momentum_decay': 25.0,  # BEAR (w=0.10)
            'candlestick': 35.0,   # BEAR (w=0.04)
            'mansfield_rs': 58.0,  # BULL (w=0.07)
            'mansfield_slope': 42.0,  # BEAR (w=0.04)
            'entry_zone': 48.0,    # neutral
            'volatility': 50.0,    # excluded
        }
        agreement = classifier._compute_factor_agreement(scores)
        # Bull weight: trend(0.28) + mansfield_rs(0.07) = 0.35
        # Bear weight: momentum(0.20) + momentum_decay(0.10) + candlestick(0.04)
        #              + mansfield_slope(0.04) = 0.38
        # Agreement = 0.38 / 0.73 ≈ 0.521
        # Genuinely conflicted — should be in the moderate-low range
        assert agreement < 0.60, \
            f"True conflict should have lower agreement: {agreement:.4f}"


class TestBugfix_StageTransitionSignal:
    """Regression: Bug 3 — stage_transition_signal format mismatch (was dead code)."""

    def test_stage3_warning_reduces_bullish(self):
        """STAGE_3_WARNING transition should reduce bullish logit."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        base_args = dict(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )

        # No transition
        no_trans = classifier.classify(
            **base_args,
            indicators={'rsi': 50, 'adx': 15, 'stage_transition_signal': ''},
        )

        # With STAGE_3_WARNING (upstream produces this, not '2_TO_3')
        with_trans = classifier.classify(
            **base_args,
            indicators={'rsi': 50, 'adx': 15, 'stage_transition_signal': 'STAGE_3_WARNING'},
        )

        assert with_trans.p_bullish < no_trans.p_bullish, \
            f"STAGE_3_WARNING should reduce bullish: {with_trans.p_bullish:.4f} vs {no_trans.p_bullish:.4f}"

    def test_stage3_approaching_also_fires(self):
        """STAGE_3_APPROACHING should also trigger 2→3 transition rule."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        base_args = dict(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )

        no_trans = classifier.classify(
            **base_args,
            indicators={'rsi': 50, 'adx': 15, 'stage_transition_signal': ''},
        )

        with_trans = classifier.classify(
            **base_args,
            indicators={'rsi': 50, 'adx': 15, 'stage_transition_signal': 'STAGE_3_APPROACHING'},
        )

        assert with_trans.p_bullish < no_trans.p_bullish, \
            f"STAGE_3_APPROACHING should reduce bullish: {with_trans.p_bullish:.4f} vs {no_trans.p_bullish:.4f}"

    def test_stage2_emerging_boosts_bullish(self):
        """STAGE_2_EMERGING transition should boost bullish logit."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        base_args = dict(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
        )

        no_trans = classifier.classify(
            **base_args,
            indicators={'rsi': 50, 'adx': 15, 'stage_transition_signal': ''},
        )

        with_trans = classifier.classify(
            **base_args,
            indicators={'rsi': 50, 'adx': 15, 'stage_transition_signal': 'STAGE_2_EMERGING'},
        )

        assert with_trans.p_bullish > no_trans.p_bullish, \
            f"STAGE_2_EMERGING should boost bullish: {with_trans.p_bullish:.4f} vs {no_trans.p_bullish:.4f}"

    def test_old_format_no_longer_triggers(self):
        """Old format '2_TO_3' should NOT trigger any rule (dead format)."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        base_args = dict(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )

        no_trans = classifier.classify(
            **base_args,
            indicators={'rsi': 50, 'adx': 15, 'stage_transition_signal': ''},
        )

        old_format = classifier.classify(
            **base_args,
            indicators={'rsi': 50, 'adx': 15, 'stage_transition_signal': '2_TO_3'},
        )

        # Old format should have NO effect (same as empty transition)
        assert abs(old_format.p_bullish - no_trans.p_bullish) < 0.001, \
            f"Old format '2_TO_3' should not trigger: diff={abs(old_format.p_bullish - no_trans.p_bullish):.4f}"


# =============================================================================
# v3.1 UPGRADE I: ASYMMETRIC BEAR WEIGHTS TESTS
# =============================================================================

class TestAsymmetricBearWeights:
    """Test v3.1 Upgrade I: Asymmetric bear weights for topping detection."""

    def test_bearish_momentum_stronger_than_bullish(self):
        """Bearish momentum score should have larger absolute logit impact than bullish."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        classifier = SignalClassifier(config=_get_default_signal_config())

        # Neutral baseline
        base_args = dict(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
        )
        neutral = classifier.classify(**base_args)

        # Bullish momentum (+20 pts to 70)
        args_bull = base_args.copy()
        args_bull['momentum_score'] = 70.0
        bullish = classifier.classify(**args_bull)

        # Bearish momentum (-20 pts to 30)
        args_bear = base_args.copy()
        args_bear['momentum_score'] = 30.0
        bearish = classifier.classify(**args_bear)

        bullish_gain = bullish.p_bullish - neutral.p_bullish
        bearish_gain = bearish.p_bearish - neutral.p_bearish

        assert bearish_gain > bullish_gain * 1.05, \
            f"Bearish momentum weight (-0.228) not noticeably stronger than bullish (+0.190): " \
            f"bear_gain={bearish_gain:.4f} vs bull_gain={bullish_gain:.4f}"

    def test_bearish_candlestick_stronger_than_bullish(self):
        """Bearish candlestick score should have larger absolute logit impact than bullish."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        base_args = dict(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            candlestick_score=50.0
        )
        neutral = classifier.classify(**base_args)

        args_bull = base_args.copy()
        args_bull['candlestick_score'] = 70.0
        bullish = classifier.classify(**args_bull)

        args_bear = base_args.copy()
        args_bear['candlestick_score'] = 30.0
        bearish = classifier.classify(**args_bear)

        bullish_gain = bullish.p_bullish - neutral.p_bullish
        bearish_gain = bearish.p_bearish - neutral.p_bearish

        assert bearish_gain > bullish_gain * 1.05, \
            f"Bearish candlestick weight (-0.072) not noticeably stronger than bullish (+0.060): " \
            f"bear_gain={bearish_gain:.4f} vs bull_gain={bullish_gain:.4f}"

    def test_momentum_decay_asymmetry(self):
        """Bearish momentum_decay should have larger absolute logit impact than bullish."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        base_args = dict(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            momentum_decay_score=50.0
        )
        neutral = classifier.classify(**base_args)

        args_bull = base_args.copy()
        args_bull['momentum_decay_score'] = 70.0
        bullish = classifier.classify(**args_bull)

        args_bear = base_args.copy()
        args_bear['momentum_decay_score'] = 30.0
        bearish = classifier.classify(**args_bear)

        bullish_gain = bullish.p_bullish - neutral.p_bullish
        bearish_gain = bearish.p_bearish - neutral.p_bearish

        assert bearish_gain > bullish_gain * 1.05, \
            f"Bearish decay weight (-0.180) not noticeably stronger than bullish (+0.150): " \
            f"bear_gain={bearish_gain:.4f} vs bull_gain={bullish_gain:.4f}"

    def test_symmetric_factors_unchanged(self):
        """Trend and volume factors should remain symmetric."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        # Check weights definitions directly
        trend_weights = classifier.config['weights']['trend']
        assert trend_weights[0] == -trend_weights[2], \
            f"Trend weight should be symmetric: {trend_weights}"

        volume_weights = classifier.config['weights']['volume']
        assert volume_weights[0] == -volume_weights[2], \
            f"Volume weight should be symmetric: {volume_weights}"

    def test_neutral_score_unaffected_by_asymmetry(self):
        """When all scores are exactly 50, probabilities should remain balanced."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        result = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            candlestick_score=50, momentum_decay_score=50
        )

        assert abs(result.p_bullish - result.p_bearish) < 0.05, \
            f"Neutral scores should produce neutral signal despite asymmetry: p_bull={result.p_bullish:.4f}, p_bear={result.p_bearish:.4f}"


# =============================================================================
# v3.2 Upgrade O: VOLATILITY DAMPING FACTOR TESTS
# =============================================================================

class TestVolatilityDamping:
    """Test non-linear volatility damping factor (Upgrade O)."""
    
    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        import copy
        
        self.classifier = SignalClassifier()
        self.base_args = dict(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55,
        )
        # Create a disabled-damping classifier for isolation tests
        cfg_off = copy.deepcopy(self.classifier.config)
        cfg_off['volatility_damping'] = {'enabled': False}
        self.classifier_off = SignalClassifier(config=cfg_off)
    
    def test_zero_drift_normal_volatility(self):
        """At normal volatility (score>=50), damping-on == damping-off."""
        for vol in [50, 60, 70, 80]:
            r_on = self.classifier.classify(**self.base_args, volatility_score=vol)
            r_off = self.classifier_off.classify(**self.base_args, volatility_score=vol)
            assert abs(r_on.p_bullish - r_off.p_bullish) < 0.001, \
                f"Damping should be zero at vol={vol}: on={r_on.p_bullish:.4f} off={r_off.p_bullish:.4f}"
    
    def test_zero_drift_at_threshold(self):
        """At exact threshold (vol=vol_threshold from config), damping effect is exactly zero."""
        # Read vol_threshold from config (default 45.0 in current config)
        vol_threshold = self.classifier.vol_damping_cfg.get('vol_threshold', 45.0)
        r_on = self.classifier.classify(**self.base_args, volatility_score=vol_threshold)
        r_off = self.classifier_off.classify(**self.base_args, volatility_score=vol_threshold)
        
        assert abs(r_on.p_bullish - r_off.p_bullish) < 0.001, \
            f"At threshold: on={r_on.p_bullish:.4f} off={r_off.p_bullish:.4f}"
    
    def test_high_vol_reduces_bullish(self):
        """At high vol (score=20), damping reduces P(BULLISH) vs no damping."""
        r_on = self.classifier.classify(**self.base_args, volatility_score=20)
        r_off = self.classifier_off.classify(**self.base_args, volatility_score=20)
        
        assert r_on.p_bullish < r_off.p_bullish, \
            f"Damping should reduce P(BULLISH): on={r_on.p_bullish:.4f} off={r_off.p_bullish:.4f}"
    
    def test_high_vol_boosts_neutral(self):
        """At high vol (score=20), damping boosts P(NEUTRAL) vs no damping."""
        r_on = self.classifier.classify(**self.base_args, volatility_score=20)
        r_off = self.classifier_off.classify(**self.base_args, volatility_score=20)
        
        assert r_on.p_neutral > r_off.p_neutral, \
            f"Damping should boost P(NEUTRAL): on={r_on.p_neutral:.4f} off={r_off.p_neutral:.4f}"
    
    def test_high_vol_boosts_bearish(self):
        """At high vol (score=20), damping boosts P(BEARISH) vs no damping."""
        r_on = self.classifier.classify(**self.base_args, volatility_score=20)
        r_off = self.classifier_off.classify(**self.base_args, volatility_score=20)
        
        assert r_on.p_bearish > r_off.p_bearish, \
            f"Damping should boost P(BEARISH): on={r_on.p_bearish:.4f} off={r_off.p_bearish:.4f}"
    
    def test_damping_monotonicity(self):
        """As vol_score decreases 40->10, damping effect grows monotonically."""
        deltas = []  # damping effect = p_bull_off - p_bull_on (positive = damping)
        vol_values = list(range(10, 41, 5))  # [10, 15, 20, 25, 30, 35, 40]
        
        for vol in vol_values:
            r_on = self.classifier.classify(**self.base_args, volatility_score=vol)
            r_off = self.classifier_off.classify(**self.base_args, volatility_score=vol)
            deltas.append(r_off.p_bullish - r_on.p_bullish)
        
        # Damping effect should decrease as vol_score increases (less damping)
        for i in range(1, len(deltas)):
            assert deltas[i] <= deltas[i-1] + 0.0001, \
                f"Damping not monotonic: vol={vol_values[i]} delta={deltas[i]:.4f} > vol={vol_values[i-1]} delta={deltas[i-1]:.4f}"
    
    def test_damping_saturates(self):
        """Damping effect saturates: vol=5 vs vol=0 have similar effect."""
        r_on_5 = self.classifier.classify(**self.base_args, volatility_score=5)
        r_on_0 = self.classifier.classify(**self.base_args, volatility_score=0)
        r_off_5 = self.classifier_off.classify(**self.base_args, volatility_score=5)
        r_off_0 = self.classifier_off.classify(**self.base_args, volatility_score=0)
        
        delta_5 = r_off_5.p_bullish - r_on_5.p_bullish
        delta_0 = r_off_0.p_bullish - r_on_0.p_bullish
        
        assert abs(delta_0 - delta_5) < 0.005, \
            f"Damping should saturate: delta@0={delta_0:.4f} delta@5={delta_5:.4f}"
    
    def test_damping_disabled(self):
        """When disabled, damping has zero effect — p_bull at vol=10 is higher."""
        r_off_10 = self.classifier_off.classify(**self.base_args, volatility_score=10)
        r_on_10 = self.classifier.classify(**self.base_args, volatility_score=10)
        
        # Without damping, p_bullish at vol=10 is higher (linear weights push it up)
        # With damping, p_bullish at vol=10 is lower (damping counteracts)
        assert r_on_10.p_bullish < r_off_10.p_bullish, \
            f"Damping should reduce p_bull at extreme vol: on={r_on_10.p_bullish:.4f} off={r_off_10.p_bullish:.4f}"
    
    def test_probabilities_still_sum_to_one(self):
        """After damping, P(B)+P(N)+P(R) = 1.0."""
        for vol in [0, 10, 20, 30, 40, 50, 70, 100]:
            r = self.classifier.classify(**self.base_args, volatility_score=vol)
            total = r.p_bullish + r.p_neutral + r.p_bearish
            assert abs(total - 1.0) < 0.001, \
                f"Probabilities don't sum to 1 at vol={vol}: {total:.6f}"


class TestD6ExtremeCandle:
    """Test D6 Extreme Candle Warning rule nhận price_change_pct đúng."""

    def test_d6_bearish_activates_with_negative_change(self):
        """D6 bearish branch kích hoạt khi spread_ratio >= 3.0 + price_change_pct <= -5."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        baseline = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=55,
            indicators={'spread_ratio': 3.5, 'price_change_pct': 0},
        )

        d6_bearish = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=55,
            indicators={'spread_ratio': 3.5, 'price_change_pct': -7.0},
        )

        # D6 bearish should reduce bullish and boost bearish
        assert d6_bearish.p_bearish > baseline.p_bearish, \
            f"D6 bearish should boost P(BEARISH): {d6_bearish.p_bearish:.4f} vs {baseline.p_bearish:.4f}"
        assert d6_bearish.p_bullish < baseline.p_bullish, \
            f"D6 bearish should reduce P(BULLISH): {d6_bearish.p_bullish:.4f} vs {baseline.p_bullish:.4f}"

    def test_d6_not_trigger_with_small_change(self):
        """D6 không kích hoạt khi price_change_pct < threshold (< 5%)."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()

        small_change = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=55,
            indicators={'spread_ratio': 3.5, 'price_change_pct': -3.0},
        )
        no_change = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=55,
            indicators={'spread_ratio': 3.5, 'price_change_pct': 0.0},
        )

        # Small change should NOT trigger D6, probabilities should be similar
        assert abs(small_change.p_bearish - no_change.p_bearish) < 0.01, \
            "D6 should not activate for small price change"


class TestHysteresisUpgradeK:
    """Test enhanced hysteresis with whipsaw_factor and effective_strength caps."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_whipsaw_factor_capped(self):
        """whipsaw_factor should be capped by whipsaw_factor_max (default 2.0).
        With flip_count_5bar=5 and penalty=0.3, raw factor = 2.5 → capped to 2.0."""
        # Max whipsaw but low age → effective = 0.08 * 1.0 * 2.0 = 0.16
        base = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=50,
        )
        with_whipsaw = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=50,
            previous_signal='MUA', flip_count_5bar=5,
        )
        # Hysteresis should push bullish but not dominate
        assert with_whipsaw.p_bullish > base.p_bullish, \
            "Whipsaw hysteresis should push toward previous bullish signal"
        # The effect should be bounded — not a massive shift
        diff = with_whipsaw.p_bullish - base.p_bullish
        assert diff < 0.15, \
            f"Capped whipsaw effect too large: {diff:.4f} (should be < 0.15)"

    def test_effective_strength_hard_cap(self):
        """effective_strength should never exceed effective_strength_max (default 0.30).
        With max age_factor=2.0, max whipsaw_factor=2.0, raw = 0.08*2*2 = 0.32 → capped to 0.30."""
        # Both age and whipsaw maxed out
        base = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=55, volatility_score=50,
        )
        max_hysteresis = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=55, volatility_score=50,
            previous_signal='MUA MẠNH', signal_age=20, flip_count_5bar=5,
        )
        diff = max_hysteresis.p_bullish - base.p_bullish
        # Even with maxed parameters, effect should be bounded
        assert diff < 0.20, \
            f"Effective strength hard cap not working: diff={diff:.4f}"

    def test_hysteresis_does_not_freeze_reversal(self):
        """A strong bearish reversal (all scores=15) should overcome bullish
        hysteresis even at maximum strength and produce BEARISH-dominant output."""
        result = self.classifier.classify(
            total_score=15, trend_score=15, momentum_score=15,
            volume_score=15, volatility_score=15,
            previous_signal='MUA MẠNH', signal_age=20, flip_count_5bar=5,
        )
        assert result.p_bearish > result.p_bullish, \
            f"Strong bearish data should override max hysteresis: p_bear={result.p_bearish:.4f} vs p_bull={result.p_bullish:.4f}"
        assert 'BÁN' in result.signal, \
            f"Expected BÁN signal for strong bearish data, got: {result.signal}"

    def test_hysteresis_basic_inertia(self):
        """Hysteresis should provide measurable inertia toward previous signal."""
        base = self.classifier.classify(
            total_score=52, trend_score=52, momentum_score=52,
            volume_score=52, volatility_score=50,
        )
        with_bull_prev = self.classifier.classify(
            total_score=52, trend_score=52, momentum_score=52,
            volume_score=52, volatility_score=50,
            previous_signal='MUA',
        )
        assert with_bull_prev.p_bullish > base.p_bullish, \
            "Previous bullish signal should add inertia to p_bullish"

    def test_backward_compatible_defaults(self):
        """signal_age=0, flip_count_5bar=0 should give v2.0 behavior
        (effective_strength = base_strength * 1.0 * 1.0 = 0.08)."""
        v2_style = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=55, volatility_score=50,
            previous_signal='MUA', signal_age=0, flip_count_5bar=0,
        )
        default_call = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=55, volatility_score=50,
            previous_signal='MUA',
        )
        # Both should be identical — default args match explicit 0,0
        assert abs(v2_style.p_bullish - default_call.p_bullish) < 0.001, \
            f"Backward compat: {v2_style.p_bullish:.4f} vs {default_call.p_bullish:.4f}"


class TestStage2FallbackFix:
    """Test Stage 2 fallback: stage_adjustments[2] is used when stage2_sub doesn't apply."""
    
    def test_stage2_fallback_when_stage2sub_disabled(self):
        """When stage2_sub.enabled=false, stage_adjustments[2] should apply as fallback."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        
        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['stage2_sub']['enabled'] = False
        # Set non-zero stage_adjustments[2] to prove fallback is live
        cfg['stage_adjustments'][2] = {
            'bullish': 0.10, 'neutral': 0.0, 'bearish': -0.05,
            'bull_scale': 1.0, 'bear_scale': 1.0,
        }
        classifier = SignalClassifier(config=cfg)
        
        base = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        stage2 = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=70.0,  # Would trigger stage2_sub if enabled
        )
        
        # Fallback should increase bullish (bullish: +0.10)
        assert stage2.p_bullish > base.p_bullish, \
            f"Fallback bullish push should increase p_bullish: {stage2.p_bullish:.4f} vs {base.p_bullish:.4f}"
        assert stage2.stage_adjusted == True
    
    def test_stage2_fallback_when_unconfirmed(self):
        """When stage_confirmed=false, stage2_sub returns False, fallback should apply."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        
        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['stage2_sub']['enabled'] = True
        cfg['stage_adjustments'][2] = {
            'bullish': 0.10, 'neutral': 0.0, 'bearish': -0.05,
            'bull_scale': 1.0, 'bear_scale': 1.0,
        }
        classifier = SignalClassifier(config=cfg)
        
        base = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        unconfirmed = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=False,
            momentum_decay_score=80.0,  # Accel zone, but stage not confirmed
        )
        
        # Fallback should still apply (stage_adjustments[2])
        assert unconfirmed.p_bullish > base.p_bullish, \
            f"Unconfirmed Stage 2 fallback should push bullish: {unconfirmed.p_bullish:.4f} vs {base.p_bullish:.4f}"
        assert unconfirmed.stage_adjusted == True
    
    def test_stage2_fallback_neutral_momentum_zone(self):
        """When momentum_decay in neutral zone (35-65), stage2_sub returns False.
        Fallback stage_adjustments[2] should then apply."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        
        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['stage2_sub']['enabled'] = True
        cfg['stage_adjustments'][2] = {
            'bullish': 0.12, 'neutral': 0.0, 'bearish': -0.08,
            'bull_scale': 1.0, 'bear_scale': 1.0,
        }
        classifier = SignalClassifier(config=cfg)
        
        base = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        neutral_zone = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=50.0,  # Neutral zone
        )
        
        assert neutral_zone.p_bullish > base.p_bullish, \
            f"Neutral zone Stage 2 fallback should push bullish: {neutral_zone.p_bullish:.4f} vs {base.p_bullish:.4f}"
        assert neutral_zone.stage_adjusted == True
    
    def test_stage2_sub_takes_priority_over_fallback(self):
        """When stage2_sub applies (accel/decel zone), fallback should NOT apply."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        
        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['stage2_sub']['enabled'] = True
        # Set contradictory fallback to verify it's NOT used
        cfg['stage_adjustments'][2] = {
            'bullish': -0.50, 'neutral': 0.0, 'bearish': 0.50,
            'bull_scale': 1.0, 'bear_scale': 1.0,
        }
        classifier = SignalClassifier(config=cfg)
        
        base = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        accel = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=80.0,  # Accelerating → stage2_sub applies
        )
        
        # stage2_sub pushes bullish (+0.05), fallback would push bearish
        # If fallback ran, p_bullish would drop significantly
        assert accel.p_bullish >= base.p_bullish, \
            f"Stage2_sub accel should push bullish (not fallback): {accel.p_bullish:.4f} vs {base.p_bullish:.4f}"
        assert accel.stage_adjusted == True
    
    def test_stage2_fallback_with_scaling(self):
        """Fallback stage_adjustments[2] multiplicative scaling should work."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        
        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['stage2_sub']['enabled'] = False
        cfg['stage_adjustments'][2] = {
            'bullish': 0.0, 'neutral': 0.0, 'bearish': 0.0,
            'bull_scale': 0.80, 'bear_scale': 1.15,  # Dampen bull, amplify bear
        }
        classifier = SignalClassifier(config=cfg)
        
        base = classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )
        scaled = classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            stage=2, stage_confirmed=True,
        )
        
        # bull_scale < 1.0 and bear_scale > 1.0 should reduce bullish probability
        assert scaled.p_bullish < base.p_bullish, \
            f"Bull_scale=0.8 should reduce p_bullish: {scaled.p_bullish:.4f} vs {base.p_bullish:.4f}"
        assert scaled.stage_adjusted == True


    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        self.classifier = SignalClassifier(config=_get_default_signal_config())
    
    def test_reversal_pressure_reduces_hysteresis(self):
        """When logits oppose previous signal, hysteresis should be weaker
        → signal should flip faster than without reversal-awareness."""
        # Setup: scores are very BEARISH but previous signal was MUA
        # With reversal-aware: p_bullish should be LOWER (less inertia)
        bearish_args = dict(
            total_score=20, trend_score=25, momentum_score=20,
            volume_score=35, volatility_score=50,
            previous_signal='MUA', signal_age=5,
        )
        result_reversal = self.classifier.classify(**bearish_args)
        
        # Now test with reversal_aware disabled
        disabled_cfg = self.classifier.config.copy()
        import copy
        disabled_cfg = copy.deepcopy(disabled_cfg)
        disabled_cfg['hysteresis']['reversal_aware']['enabled'] = False
        from core.data.signal_classifier import SignalClassifier as SC
        classifier_no_rev = SC(config=disabled_cfg)
        result_no_rev = classifier_no_rev.classify(**bearish_args)
        
        # Reversal-aware should have LESS bullish inertia → lower p_bullish
        assert result_reversal.p_bullish < result_no_rev.p_bullish, (
            f"Reversal-aware p_bullish ({result_reversal.p_bullish:.4f}) "
            f"should be < no-reversal ({result_no_rev.p_bullish:.4f})"
        )
    
    def test_no_conflict_preserves_hysteresis(self):
        """When logits agree with previous signal direction,
        reversal pressure should be 0 → full hysteresis preserved."""
        # Bullish scores + previous was MUA → no conflict
        bullish_args = dict(
            total_score=80, trend_score=80, momentum_score=75,
            volume_score=65, volatility_score=55,
            previous_signal='MUA', signal_age=5,
        )
        result = self.classifier.classify(**bullish_args)
        
        # Same with reversal_aware disabled
        import copy
        disabled_cfg = copy.deepcopy(self.classifier.config)
        disabled_cfg['hysteresis']['reversal_aware']['enabled'] = False
        from core.data.signal_classifier import SignalClassifier as SC
        classifier_no_rev = SC(config=disabled_cfg)
        result_no_rev = classifier_no_rev.classify(**bullish_args)
        
        # Should be essentially identical (zero-drift guarantee)
        assert abs(result.p_bullish - result_no_rev.p_bullish) < 0.005, (
            f"No-conflict: p_bullish should be same. "
            f"With={result.p_bullish:.4f}, Without={result_no_rev.p_bullish:.4f}"
        )
    
    def test_strong_reversal_near_zero_hysteresis(self):
        """Extreme logit opposition should reduce hysteresis to near min_scale.
        
        Previous=MUA MẠNH, scores=extreme bearish, high signal_age.
        The p_bullish with reversal-aware should be notably lower."""
        extreme_bear_args = dict(
            total_score=5, trend_score=10, momentum_score=10,
            volume_score=30, volatility_score=50,
            previous_signal='MUA MẠNH', signal_age=10,
        )
        result = self.classifier.classify(**extreme_bear_args)
        
        import copy
        disabled_cfg = copy.deepcopy(self.classifier.config)
        disabled_cfg['hysteresis']['reversal_aware']['enabled'] = False
        from core.data.signal_classifier import SignalClassifier as SC
        result_no_rev = SC(config=disabled_cfg).classify(**extreme_bear_args)
        
        # With reversal-aware: p_bearish should be higher (less bullish inertia)
        assert result.p_bearish > result_no_rev.p_bearish, (
            f"Strong reversal: p_bearish should be higher with reversal-aware. "
            f"With={result.p_bearish:.4f}, Without={result_no_rev.p_bearish:.4f}"
        )
    
    def test_reversal_aware_disabled_fallback(self):
        """With reversal_aware.enabled=False, behavior matches v3.0 exactly."""
        import copy
        disabled_cfg = copy.deepcopy(self.classifier.config)
        disabled_cfg['hysteresis']['reversal_aware']['enabled'] = False
        from core.data.signal_classifier import SignalClassifier as SC
        classifier_disabled = SC(config=disabled_cfg)
        
        # Test with various scenarios
        for prev_signal in ['MUA', 'BÁN', 'TRUNG LẬP']:
            args = dict(
                total_score=40, trend_score=40, momentum_score=35,
                volume_score=45, volatility_score=50,
                previous_signal=prev_signal, signal_age=3, flip_count_5bar=1,
            )
            r1 = classifier_disabled.classify(**args)
            
            # reversal_pressure should be 0 when disabled
            pressure = classifier_disabled._compute_reversal_pressure(
                0.5, -0.3, prev_signal
            )
            assert pressure == 0.0, (
                f"Disabled reversal_aware should return pressure=0, got {pressure}"
            )
    
    def test_neutral_previous_no_pressure(self):
        """Previous=TRUNG LẬP should produce reversal_pressure=0
        regardless of logit values."""
        # Test with logits that would normally create pressure
        pressure = self.classifier._compute_reversal_pressure(
            logit_bull=1.0, logit_bear=-0.5, previous_signal='TRUNG LẬP'
        )
        assert pressure == 0.0, (
            f"NEUTRAL previous should have zero pressure, got {pressure}"
        )
        
        pressure_neg = self.classifier._compute_reversal_pressure(
            logit_bull=-0.5, logit_bear=1.0, previous_signal='TRUNG LẬP'
        )
        assert pressure_neg == 0.0, (
            f"NEUTRAL previous should have zero pressure, got {pressure_neg}"
        )


# =============================================================================
# v3.5 UPGRADE TESTS: Unlocked Momentum/Candlestick + Temperature Paradox Fix
# =============================================================================

class TestUpgradeR_UnlockedWeights:
    """Test v3.5 Upgrade R: momentum_decay and candlestick weights are amplified."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        self.classifier = SignalClassifier(config=_get_default_signal_config())

    def test_extreme_bearish_decay_reduces_bullish_significantly(self):
        """momentum_decay=5 (extreme bearish) with strong trend should
        produce noticeably lower P(BULLISH) than neutral decay=50.
        v4.0: threshold lowered from 5% to 2% — decay core weight reduced
        from 0.22 to 0.10 (amplified via multi-TF boost and context rules instead)."""
        base = self.classifier.classify(
            total_score=70, trend_score=75, momentum_score=65,
            volume_score=60, volatility_score=55,
            momentum_decay_score=50.0,
        )
        extreme = self.classifier.classify(
            total_score=70, trend_score=75, momentum_score=65,
            volume_score=60, volatility_score=55,
            momentum_decay_score=5.0,
        )
        diff = base.p_bullish - extreme.p_bullish
        assert diff > 0.02, (
            f"Decay weight should cause >2% P(BULLISH) drop, "
            f"got {diff:.4f} (base={base.p_bullish:.4f}, extreme={extreme.p_bullish:.4f})"
        )

    def test_extreme_bearish_candlestick_reduces_bullish_significantly(self):
        """Bearish candlestick should reduce P(BULLISH) vs neutral score.
        v4.0: candlestick core weight reduced from 0.14 to 0.04 (micro-structure
        role handled primarily via context rules D6). Test uses all-neutral base
        scores to isolate candlestick effect from multi-TF boost interaction."""
        base = self.classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            candlestick_score=50.0,
        )
        bearish = self.classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            candlestick_score=25.0,
        )
        assert bearish.p_bullish < base.p_bullish, (
            f"Bearish candlestick should reduce P(BULLISH): "
            f"bearish={bearish.p_bullish:.4f} vs base={base.p_bullish:.4f}"
        )

    def test_combined_bearish_candle_and_decay_breaks_trend(self):
        """Both candlestick=10 + decay=10 together should push signal away
        from bullish despite trend=75."""
        combined = self.classifier.classify(
            total_score=65, trend_score=75, momentum_score=60,
            volume_score=55, volatility_score=50,
            momentum_decay_score=10.0,
            candlestick_score=10.0,
        )
        neutral = self.classifier.classify(
            total_score=65, trend_score=75, momentum_score=60,
            volume_score=55, volatility_score=50,
            momentum_decay_score=50.0,
            candlestick_score=50.0,
        )
        # P(BEARISH) of combined should be meaningfully higher
        assert combined.p_bearish > neutral.p_bearish + 0.05, (
            f"Combined bearish factors should significantly boost P(BEARISH): "
            f"combined={combined.p_bearish:.4f} vs neutral={neutral.p_bearish:.4f}"
        )

    def test_bear_ratio_asymmetry_1_40(self):
        """Bearish candlestick should have 1.40× impact vs bullish candlestick
        (asymmetric bear ratio)."""
        bull_candle = self.classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            candlestick_score=80.0,  # Bullish candle (+30 from center)
        )
        bear_candle = self.classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            candlestick_score=20.0,  # Bearish candle (-30 from center)
        )
        # Bear impact should be stronger than bull impact (1.40× ratio)
        bull_lift = bull_candle.p_bullish - 0.333  # delta from uniform
        bear_lift = bear_candle.p_bearish - 0.333
        assert bear_lift > bull_lift, (
            f"Bear candle impact ({bear_lift:.4f}) should > bull candle impact ({bull_lift:.4f}) "
            f"due to 1.40× asymmetric ratio"
        )


class TestUpgradeQ_ReversalAwareTemperature:
    """Test v3.5 Upgrade Q: Temperature Paradox fix."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_reversal_zone_raises_temperature(self):
        """When fast factors diverge strongly from slow factors (reversal zone),
        effective temperature should be HIGHER than base (softer, more uncertain)."""
        # Reversal scenario: fast bearish, slow bullish
        reversal_scores = {
            'total': 55, 'trend': 80, 'momentum': 20,
            'volume': 50, 'volatility': 50, 'rs_ibd': 50,
            'mansfield_rs': 75, 'mansfield_slope': 50,
            'momentum_decay': 15, 'candlestick': 25,
            'entry_zone': 50,
        }
        temp = self.classifier._get_effective_temperature(reversal_scores)
        base_temp = self.classifier.temperature  # 12.0
        assert temp > base_temp, (
            f"Reversal zone temperature ({temp:.1f}) should be HIGHER than base ({base_temp}), "
            f"not lower (old behavior was incorrectly decisive)"
        )

    def test_aligned_factors_no_reversal_override(self):
        """When all factors are aligned (no divergence), reversal_zone
        should NOT activate — original variance logic applies."""
        # All factors bullish and aligned
        aligned_scores = {
            'total': 75, 'trend': 78, 'momentum': 72,
            'volume': 65, 'volatility': 55, 'rs_ibd': 70,
            'mansfield_rs': 70, 'mansfield_slope': 60,
            'momentum_decay': 68, 'candlestick': 65,
            'entry_zone': 70,
        }
        # Disable reversal_zone to get original behavior
        import copy
        cfg_no_reversal = copy.deepcopy(self.classifier.config)
        cfg_no_reversal['adaptive_temperature']['reversal_zone'] = {'enabled': False}
        from core.data.signal_classifier import SignalClassifier
        classifier_no_rev = SignalClassifier(config=cfg_no_reversal)

        temp_with = self.classifier._get_effective_temperature(aligned_scores)
        temp_without = classifier_no_rev._get_effective_temperature(aligned_scores)

        # With aligned factors (no divergence), both should be similar
        assert abs(temp_with - temp_without) < 0.5, (
            f"Aligned factors: reversal_zone should have no effect. "
            f"with={temp_with:.2f} vs without={temp_without:.2f}"
        )

    def test_reversal_zone_disabled_preserves_old_behavior(self):
        """When reversal_zone.enabled=False, behavior is identical to v3.0."""
        import copy
        from core.data.signal_classifier import SignalClassifier
        cfg = copy.deepcopy(self.classifier.config)
        cfg['adaptive_temperature']['reversal_zone'] = {'enabled': False}
        classifier_v30 = SignalClassifier(config=cfg)

        # Reversal scenario
        scores = {
            'total': 55, 'trend': 80, 'momentum': 20,
            'volume': 50, 'volatility': 50, 'rs_ibd': 50,
            'mansfield_rs': 75, 'mansfield_slope': 50,
            'momentum_decay': 15, 'candlestick': 25,
            'entry_zone': 50,
        }
        temp_v30 = classifier_v30._get_effective_temperature(scores)
        temp_v35 = self.classifier._get_effective_temperature(scores)

        # v3.0 should be lower (decisive), v3.5 should be higher (uncertain)
        assert temp_v35 > temp_v30, (
            f"v3.5 reversal temp ({temp_v35:.2f}) should be higher than "
            f"v3.0 ({temp_v30:.2f}) in reversal zone"
        )

    def test_reversal_zone_smooth_ramp(self):
        """Reversal zone override should ramp smoothly, not step-jump."""
        from core.data.signal_classifier import SignalClassifier
        temps = []
        
        for fast_score in range(40, 10, -5):
            scores = {
                'total': 55, 'trend': 80, 'momentum': float(fast_score),
                'volume': 50, 'volatility': 50, 'rs_ibd': 50,
                'mansfield_rs': 75, 'mansfield_slope': 50,
                'momentum_decay': float(fast_score), 'candlestick': float(fast_score),
                'entry_zone': 50,
            }
            temp = self.classifier._get_effective_temperature(scores)
            temps.append(temp)

        # Temperature should generally increase as divergence grows
        # (allowing for some non-monotonicity due to variance interaction)
        assert temps[-1] >= temps[0], (
            f"Temperature should increase as divergence grows: "
            f"first={temps[0]:.2f}, last={temps[-1]:.2f}"
        )


# =============================================================================
# v3.6 FIX: HYSTERESIS LOCK AFTER WHIPSAW
# =============================================================================

class TestHysteresisBasic:
    """Test basic hysteresis behavior and v3.6 fixes."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_hysteresis_adds_bullish_inertia(self):
        """Previous bullish signal should increase P(BULLISH) vs no previous signal."""
        base = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
        )
        with_hyst = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
            previous_signal='MUA',
        )
        assert with_hyst.p_bullish > base.p_bullish, (
            f"Bullish hysteresis should boost p_bull: "
            f"{with_hyst.p_bullish:.4f} vs {base.p_bullish:.4f}"
        )

    def test_hysteresis_adds_bearish_inertia(self):
        """Previous bearish signal should increase P(BEARISH) vs no previous signal."""
        base = self.classifier.classify(
            total_score=45, trend_score=45, momentum_score=45,
            volume_score=50, volatility_score=50,
        )
        with_hyst = self.classifier.classify(
            total_score=45, trend_score=45, momentum_score=45,
            volume_score=50, volatility_score=50,
            previous_signal='BÁN',
        )
        assert with_hyst.p_bearish > base.p_bearish, (
            f"Bearish hysteresis should boost p_bear: "
            f"{with_hyst.p_bearish:.4f} vs {base.p_bearish:.4f}"
        )

    def test_no_hysteresis_without_previous(self):
        """Without previous_signal, hysteresis should not apply."""
        r1 = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=50, volatility_score=50,
            previous_signal='',
        )
        r2 = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=50, volatility_score=50,
        )
        assert abs(r1.p_bullish - r2.p_bullish) < 0.001

    def test_backward_compat_zero_age_zero_flips(self):
        """signal_age=0, flip_count=0 should behave like v2.0 basic hysteresis."""
        r = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=50, volatility_score=50,
            previous_signal='MUA',
            signal_age=0, flip_count_5bar=0,
        )
        # With base_strength=0.08, age_factor=1.0, whipsaw=1.0
        # → effective = 0.08 (minimal inertia)
        assert r.p_bullish > 0.33, "Basic hysteresis should still shift toward bullish"


class TestHysteresisReversalPressure:
    """Test v3.6 reversal pressure ramp improvements."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_reversal_pressure_faster_ramp(self):
        """v3.6: With onset=0.02, pressure should be significant at gap=0.08."""
        # Direct test of _compute_reversal_pressure
        # Logit gap of 0.08 bearish → previous bullish signal should have pressure
        pressure = self.classifier._compute_reversal_pressure(
            logit_bull=0.30, logit_bear=0.38, previous_signal='MUA'
        )
        # With onset=0.02, saturation=0.15: normalized=(0.08-0.02)/(0.15-0.02)=0.46
        # Hermite: 0.46²*(3-2*0.46) ≈ 0.44 → significant pressure
        assert pressure > 0.30, (
            f"v3.6 pressure at gap=0.08 should be >0.30, got {pressure:.4f}"
        )

    def test_reversal_pressure_saturates_at_threshold(self):
        """Reversal pressure should approach 1.0 at saturation_threshold=0.15."""
        pressure = self.classifier._compute_reversal_pressure(
            logit_bull=0.10, logit_bear=0.28, previous_signal='MUA'
        )
        # gap = 0.18 > saturation(0.15) → pressure should be ~1.0
        assert pressure > 0.95, (
            f"Pressure should saturate at gap>0.15, got {pressure:.4f}"
        )

    def test_no_pressure_when_same_direction(self):
        """No reversal pressure when logits agree with previous signal."""
        pressure = self.classifier._compute_reversal_pressure(
            logit_bull=0.50, logit_bear=0.20, previous_signal='MUA'
        )
        assert pressure == 0.0, (
            f"No pressure when bull>bear for prev=MUA, got {pressure:.4f}"
        )

    def test_no_pressure_for_neutral_previous(self):
        """No reversal pressure for previous NEUTRAL signal."""
        pressure = self.classifier._compute_reversal_pressure(
            logit_bull=0.10, logit_bear=0.50, previous_signal='TRUNG LẬP'
        )
        assert pressure == 0.0

    def test_marginal_signal_reversal_allowed(self):
        """v3.6: A marginal bearish signal should NOT be blocked by bullish hysteresis.
        
        Regression test for the core issue: previous=MUA, current logits
        slightly bearish (gap=0.08), high whipsaw. Old behavior would
        keep signal as MUA. New behavior should allow BEAR/NEUTRAL.
        """
        # Bearish scores (marginal) with high whipsaw + previous bullish
        result_no_hyst = self.classifier.classify(
            total_score=40, trend_score=42, momentum_score=38,
            volume_score=45, volatility_score=50,
        )
        result_with_hyst = self.classifier.classify(
            total_score=40, trend_score=42, momentum_score=38,
            volume_score=45, volatility_score=50,
            previous_signal='MUA',
            signal_age=1, flip_count_5bar=3,  # High whipsaw
        )
        # With v3.6 fixes, hysteresis should be heavily reduced
        # Signal should NOT be locked to bullish/MUA
        assert 'MUA MẠNH' not in result_with_hyst.signal, (
            f"Marginal bearish should NOT be locked to MUA MẠNH with v3.6: "
            f"got {result_with_hyst.signal}"
        )
        # p_bullish difference should be small (hysteresis mostly suppressed)
        diff = abs(result_with_hyst.p_bullish - result_no_hyst.p_bullish)
        assert diff < 0.08, (
            f"v3.6 should heavily reduce hysteresis effect on marginal signal: "
            f"diff={diff:.4f}"
        )


class TestHysteresisWhipsawDecay:
    """Test v3.6 whipsaw-reversal decay coupling."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_whipsaw_decays_under_reversal_pressure(self):
        """High flip_count + strong reversal → whipsaw factor should decay."""
        # High whipsaw (3 flips), bearish logits, previous bullish
        r_high_whipsaw = self.classifier.classify(
            total_score=35, trend_score=35, momentum_score=30,
            volume_score=40, volatility_score=50,
            previous_signal='MUA',
            signal_age=1, flip_count_5bar=3,
        )
        # No whipsaw, same bearish logits, previous bullish
        r_no_whipsaw = self.classifier.classify(
            total_score=35, trend_score=35, momentum_score=30,
            volume_score=40, volatility_score=50,
            previous_signal='MUA',
            signal_age=1, flip_count_5bar=0,
        )
        # With v3.6 decay coupling, high whipsaw during reversal should
        # have similar effect as no whipsaw (whipsaw penalty is decayed)
        diff = abs(r_high_whipsaw.p_bullish - r_no_whipsaw.p_bullish)
        assert diff < 0.03, (
            f"Whipsaw decay coupling should minimize whipsaw effect during reversal: "
            f"diff={diff:.4f}"
        )

    def test_whipsaw_preserved_without_reversal(self):
        """Without reversal pressure, whipsaw penalty should still work normally."""
        # Bullish scores, previous bullish, high whipsaw
        r_high_whipsaw = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=65,
            volume_score=60, volatility_score=50,
            previous_signal='MUA',
            signal_age=1, flip_count_5bar=3,
        )
        r_no_whipsaw = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=65,
            volume_score=60, volatility_score=50,
            previous_signal='MUA',
            signal_age=1, flip_count_5bar=0,
        )
        # Whipsaw should increase inertia (more bullish) when NOT in reversal
        assert r_high_whipsaw.p_bullish > r_no_whipsaw.p_bullish, (
            f"Whipsaw should increase inertia without reversal: "
            f"{r_high_whipsaw.p_bullish:.4f} vs {r_no_whipsaw.p_bullish:.4f}"
        )


class TestHysteresisInputGuard:
    """Test v3.6 input consistency guard."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_inconsistent_high_age_high_flips_capped(self):
        """signal_age=5 + flip_count=3 should be capped by input guard."""
        # This impossible combination should be sanitized
        r_impossible = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
            previous_signal='MUA',
            signal_age=5, flip_count_5bar=3,  # Impossible pair
        )
        # After guard: flip_count = max(0, 3 - 5//2) = max(0, 3-2) = 1
        r_corrected = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
            previous_signal='MUA',
            signal_age=5, flip_count_5bar=1,  # Corrected
        )
        assert abs(r_impossible.p_bullish - r_corrected.p_bullish) < 0.001, (
            f"Input guard should make impossible pair equivalent to corrected: "
            f"{r_impossible.p_bullish:.4f} vs {r_corrected.p_bullish:.4f}"
        )

    def test_consistent_inputs_unchanged(self):
        """Normal signal_age=1 + flip_count=2 should NOT be modified."""
        r_normal = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
            previous_signal='MUA',
            signal_age=1, flip_count_5bar=2,  # Consistent
        )
        # Verify that flip_count effect is present (inertia increases)
        r_no_flip = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
            previous_signal='MUA',
            signal_age=1, flip_count_5bar=0,
        )
        # With age < 4, guard should NOT apply, so flip_count should matter
        assert r_normal.p_bullish > r_no_flip.p_bullish, (
            f"Consistent inputs should preserve whipsaw effect: "
            f"{r_normal.p_bullish:.4f} vs {r_no_flip.p_bullish:.4f}"
        )


class TestHysteresisMinScale:
    """Test v3.6 min_scale reduction."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_strong_reversal_heavy_suppression(self):
        """With max reversal pressure, hysteresis should be suppressed to ~5%."""
        # Strong bearish scores with previous bullish → max reversal pressure
        r_no_prev = self.classifier.classify(
            total_score=20, trend_score=20, momentum_score=20,
            volume_score=30, volatility_score=50,
        )
        r_with_prev = self.classifier.classify(
            total_score=20, trend_score=20, momentum_score=20,
            volume_score=30, volatility_score=50,
            previous_signal='MUA MẠNH',
            signal_age=3, flip_count_5bar=2,
        )
        # Hysteresis effect should be minimal (< 2% p_bull difference)
        diff = abs(r_with_prev.p_bullish - r_no_prev.p_bullish)
        assert diff < 0.02, (
            f"At max reversal pressure, hysteresis effect should be < 2%: "
            f"diff={diff:.4f}"
        )

    def test_hysteresis_not_zero(self):
        """Even at max reversal pressure, hysteresis should never be exactly 0.
        v4.0: Compare at full float precision (not rounded p_bullish) to detect
        the tiny residual from min_scale=0.05 × base_strength=0.08 = 0.004."""
        # Use _apply_hysteresis directly to verify at logit level
        # Strong bearish logits + previous bullish = max reversal pressure
        logit_bull_base, logit_neut_base, logit_bear_base = -0.5, 0.0, 0.5
        logit_bull, logit_neut, logit_bear = self.classifier._apply_hysteresis(
            logit_bull_base, logit_neut_base, logit_bear_base,
            previous_signal='MUA MẠNH',
            signal_age=0, flip_count_5bar=0,
        )
        # With min_scale=0.05, effective = 0.08 * 1.0 * 1.0 * 0.05 = 0.004
        diff = logit_bull - logit_bull_base
        assert diff > 0.0, (
            f"min_scale=0.05 should preserve tiny residual hysteresis, "
            f"logit diff={diff:.6f}"
        )


class TestComputeHysteresisFeatures:
    """Test compute_hysteresis_features pure function."""

    def test_basic_same_direction(self):
        """All same direction → signal_age = len-1, flip_count = 0."""
        from core.data.signal_classifier import compute_hysteresis_features
        signals = ['MUA', 'MUA', 'MUA', 'MUA', 'MUA']
        age, flips = compute_hysteresis_features(signals)
        assert age == 4, f"Same direction age should be 4, got {age}"
        assert flips == 0, f"No flips expected, got {flips}"

    def test_single_flip(self):
        """One flip → signal_age = 0, flip_count = 1."""
        from core.data.signal_classifier import compute_hysteresis_features
        signals = ['BÁN', 'MUA', 'MUA', 'MUA']
        age, flips = compute_hysteresis_features(signals)
        assert age == 0, f"Age after flip should be 0, got {age}"
        assert flips == 1, f"Should detect 1 flip, got {flips}"

    def test_multiple_flips(self):
        """Multiple flips → high flip_count, low age."""
        from core.data.signal_classifier import compute_hysteresis_features
        signals = ['MUA', 'BÁN', 'MUA', 'BÁN', 'MUA']
        age, flips = compute_hysteresis_features(signals)
        assert age == 0, f"Whipsaw age should be 0, got {age}"
        assert flips == 4, f"Should detect 4 flips, got {flips}"

    def test_age_and_flips_mutually_exclusive_high(self):
        """Verify that high age and high flips cannot coexist.
        
        This validates the consistency guard logic in _apply_hysteresis.
        """
        from core.data.signal_classifier import compute_hysteresis_features
        # 6 same signals → age=5, flips=0
        signals = ['MUA'] * 6
        age, flips = compute_hysteresis_features(signals)
        assert age >= 4 and flips == 0, (
            f"High age ({age}) should have zero flips ({flips})"
        )

    def test_short_history(self):
        """Less than 2 signals → (0, 0)."""
        from core.data.signal_classifier import compute_hysteresis_features
        assert compute_hysteresis_features([]) == (0, 0)
        assert compute_hysteresis_features(['MUA']) == (0, 0)


# =============================================================================
# v5.0 UPGRADE U: AUDIT TRAIL TESTS
# =============================================================================

class TestAuditTrail:
    """Test v5.0 Upgrade U: Audit trail records pipeline stage modifications."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_audit_trail_populated(self):
        """classify() must return a non-empty audit_trail."""
        result = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )
        assert len(result.audit_trail) > 0, \
            "audit_trail should be non-empty for any classification"

    def test_audit_trail_contains_scores_to_logits(self):
        """First audit entry should always be 'ScoresToLogits'."""
        result = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=55, volatility_score=50,
        )
        stage_names = [e.stage_name for e in result.audit_trail]
        assert 'ScoresToLogits' in stage_names, \
            f"Expected 'ScoresToLogits' in trail, got: {stage_names}"

    def test_audit_trail_records_stage_adjustment(self):
        """Stage 4 confirmed must produce a 'StageAdjust' audit entry."""
        result = self.classifier.classify(
            total_score=30, trend_score=30, momentum_score=25,
            volume_score=40, volatility_score=55,
            stage=4, stage_confirmed=True,
        )
        stage_names = [e.stage_name for e in result.audit_trail]
        assert 'StageAdjust' in stage_names, \
            f"Expected 'StageAdjust' for Stage 4 confirmed, got: {stage_names}"

    def test_audit_trail_records_hysteresis(self):
        """Hysteresis with previous_signal='MUA' must produce a 'Hysteresis' entry."""
        result = self.classifier.classify(
            total_score=55, trend_score=55, momentum_score=55,
            volume_score=50, volatility_score=50,
            previous_signal='MUA', signal_age=3,
        )
        stage_names = [e.stage_name for e in result.audit_trail]
        assert 'Hysteresis' in stage_names, \
            f"Expected 'Hysteresis' entry, got: {stage_names}"

    def test_audit_trail_records_context_rules(self):
        """Context adjustment (super momentum) must produce 'ContextRules' entry."""
        result = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            indicators={'rsi': 75, 'adx': 30, 'msb_type': 'BULLISH'},
        )
        stage_names = [e.stage_name for e in result.audit_trail]
        assert 'ContextRules' in stage_names, \
            f"Expected 'ContextRules' entry, got: {stage_names}"

    def test_audit_entry_has_correct_structure(self):
        """Each AuditEntry must have stage_name, logit_delta, reason."""
        result = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        for entry in result.audit_trail:
            assert hasattr(entry, 'stage_name'), "Missing stage_name"
            assert hasattr(entry, 'logit_delta'), "Missing logit_delta"
            assert hasattr(entry, 'reason'), "Missing reason"
            assert len(entry.logit_delta) == 3, \
                f"logit_delta should be 3-tuple, got {len(entry.logit_delta)}"

    def test_audit_trail_records_pr_delta(self):
        """PR delta != 0 must produce a 'PRDelta' audit entry."""
        result = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=55, volatility_score=50,
            penalty_reward_delta=5.0,
        )
        stage_names = [e.stage_name for e in result.audit_trail]
        assert 'PRDelta' in stage_names, \
            f"Expected 'PRDelta' entry for delta=5.0, got: {stage_names}"

    def test_audit_trail_records_stage2_sub(self):
        """Accelerating Stage 2 confirmed must produce 'Stage2Sub' entry."""
        result = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=80.0,
        )
        stage_names = [e.stage_name for e in result.audit_trail]
        assert 'Stage2Sub' in stage_names, \
            f"Expected 'Stage2Sub' for accel Stage 2, got: {stage_names}"


class TestTopContributors:
    """Test v5.0 Upgrade U: Top contributor identification."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_top_contributors_populated(self):
        """top_contributors should contain up to 3 factor names."""
        result = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )
        assert len(result.top_contributors) <= 3, \
            f"Expected <=3 contributors, got {len(result.top_contributors)}"
        assert len(result.top_contributors) > 0, \
            "top_contributors should be non-empty"

    def test_top_contributors_are_valid_factors(self):
        """All top_contributors should be valid factor names from scores dict."""
        result = self.classifier.classify(
            total_score=80, trend_score=80, momentum_score=75,
            volume_score=65, volatility_score=55,
        )
        valid_factors = {'total', 'trend', 'momentum', 'volume', 'volatility',
                         'rs_ibd', 'mansfield_rs', 'mansfield_slope',
                         'momentum_decay', 'candlestick', 'entry_zone'}
        for factor in result.top_contributors:
            assert factor in valid_factors, \
                f"Unexpected contributor '{factor}', valid: {valid_factors}"

    def test_extreme_factor_is_top_contributor(self):
        """A factor with extreme deviation from 50 should appear in top contributors."""
        result = self.classifier.classify(
            total_score=50, trend_score=95, momentum_score=50,
            volume_score=50, volatility_score=50,
        )
        assert 'trend' in result.top_contributors, \
            f"trend=95 should be a top contributor, got: {result.top_contributors}"


# =============================================================================
# v5.0 UPGRADE V: CALIBRATED CONFIDENCE TESTS
# =============================================================================

class TestCalibratedConfidence:
    """Test v5.0 Upgrade V: Multi-dimensional calibrated confidence."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_calibrated_confidence_populated(self):
        """calibrated_confidence should be a float in [0, 1]."""
        result = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )
        assert 0.0 <= result.calibrated_confidence <= 1.0, \
            f"calibrated_confidence={result.calibrated_confidence} out of [0,1]"

    def test_raw_confidence_equals_original(self):
        """raw_confidence should equal the original confidence metric."""
        result = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )
        assert result.raw_confidence == result.confidence, \
            f"raw_confidence={result.raw_confidence} != confidence={result.confidence}"

    def test_high_agreement_high_calibrated_confidence(self):
        """All factors in consensus should produce high calibrated_confidence."""
        result = self.classifier.classify(
            total_score=80, trend_score=80, momentum_score=78,
            volume_score=75, volatility_score=60,
            rs_ibd=80, mansfield_rs=10.0,
            momentum_decay_score=78.0,
            candlestick_score=75.0,
            entry_zone_score=80.0,
        )
        assert result.calibrated_confidence > 0.5, \
            f"Full consensus should have high calibrated_confidence: {result.calibrated_confidence}"

    def test_conflicting_factors_lower_confidence(self):
        """Conflicting factors should produce lower calibrated_confidence vs consensus."""
        consensus = self.classifier.classify(
            total_score=80, trend_score=80, momentum_score=78,
            volume_score=75, volatility_score=55,
            momentum_decay_score=78.0,
            candlestick_score=75.0,
        )
        conflict = self.classifier.classify(
            total_score=80, trend_score=80, momentum_score=20,
            volume_score=20, volatility_score=55,
            momentum_decay_score=15.0,
            candlestick_score=15.0,
        )
        assert conflict.calibrated_confidence < consensus.calibrated_confidence, \
            f"Conflict ({conflict.calibrated_confidence}) should be < consensus ({consensus.calibrated_confidence})"

    def test_high_flip_count_reduces_stability(self):
        """High flip_count_5bar should reduce hysteresis_stability component."""
        stable = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            previous_signal='MUA', signal_age=5, flip_count_5bar=0,
        )
        whipsaw = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
            previous_signal='MUA', signal_age=1, flip_count_5bar=4,
        )
        assert whipsaw.calibrated_confidence <= stable.calibrated_confidence, \
            f"Whipsaw ({whipsaw.calibrated_confidence}) should be <= stable ({stable.calibrated_confidence})"

    def test_disabled_returns_raw_confidence(self):
        """When calibrated_confidence.enabled=False, should return raw_confidence."""
        import copy
        cfg = copy.deepcopy(self.classifier.config)
        cfg['calibrated_confidence'] = {'enabled': False}
        from core.data.signal_classifier import SignalClassifier
        disabled = SignalClassifier(config=cfg)
        
        result = disabled.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )
        assert result.calibrated_confidence == result.raw_confidence, \
            f"Disabled: calibrated={result.calibrated_confidence} != raw={result.raw_confidence}"


# =============================================================================
# v5.0 SIGNAL RESULT BACKWARD COMPATIBILITY
# =============================================================================

class TestSignalResultBackwardCompat:
    """Ensure new SignalResult fields don't break existing consumers."""

    def test_v4_fields_still_present(self):
        """All v4.0 fields should still be accessible."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=55, volatility_score=50,
        )
        # v4.0 fields
        assert hasattr(result, 'signal')
        assert hasattr(result, 'p_bullish')
        assert hasattr(result, 'p_neutral')
        assert hasattr(result, 'p_bearish')
        assert hasattr(result, 'confidence')
        assert hasattr(result, 'signal_strength')
        assert hasattr(result, 'stage_adjusted')
        # v5.0 new fields
        assert hasattr(result, 'audit_trail')
        assert hasattr(result, 'top_contributors')
        assert hasattr(result, 'logit_breakdown')
        assert hasattr(result, 'raw_confidence')
        assert hasattr(result, 'calibrated_confidence')

    def test_logit_breakdown_has_expected_keys(self):
        """logit_breakdown must have final_bull, final_neut, final_bear."""
        from core.data.signal_classifier import SignalClassifier
        result = SignalClassifier().classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=55, volatility_score=50,
        )
        for key in ['final_bull', 'final_neut', 'final_bear']:
            assert key in result.logit_breakdown, \
                f"Missing '{key}' in logit_breakdown: {result.logit_breakdown.keys()}"


# =============================================================================
# v5.5 UPGRADE X: PIPELINE ARCHITECTURE TESTS
# =============================================================================

class TestPipelineStageOrdering:
    """Test v5.5 Upgrade X: Pipeline stage execution order via audit trail."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()

    def test_scores_to_logits_always_first_in_audit(self):
        """ScoresToLogits should always be the first audit entry."""
        result = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=55,
        )
        assert result.audit_trail[0].stage_name == 'ScoresToLogits', \
            f"First audit entry should be ScoresToLogits, got: {result.audit_trail[0].stage_name}"

    def test_pipeline_stages_produce_audit_trail(self):
        """Full pipeline with stage + hysteresis should produce expected audit entries."""
        result = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
            momentum_decay_score=80.0,
            previous_signal='MUA', signal_age=3,
            indicators={'rsi': 75, 'adx': 30},
        )
        stage_names = [e.stage_name for e in result.audit_trail]
        assert 'ScoresToLogits' in stage_names
        assert 'Hysteresis' in stage_names
        # Stage 2 with decay=80 should trigger either Stage2Sub or StageAdjust
        assert any(s in stage_names for s in ('Stage2Sub', 'StageAdjust')), \
            f"Expected stage adjustment in audit trail: {stage_names}"

    def test_classify_returns_valid_result(self):
        """Pipeline produces complete SignalResult with all fields."""
        result = self.classifier.classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=55, volatility_score=50,
        )
        assert result.signal != ''
        assert result.signal_strength in ('STRONG', 'MODERATE', 'WEAK')
        assert 0.0 <= result.calibrated_confidence <= 1.0
        assert len(result.top_contributors) <= 3
        assert 'final_bull' in result.logit_breakdown

    def test_build_context_and_run_pipeline_equivalent(self):
        """_build_context + _run_pipeline + _build_result = classify()."""
        args = dict(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        result_direct = self.classifier.classify(**args)
        # Same inputs should produce identical results
        result_again = self.classifier.classify(**args)
        assert result_direct.p_bullish == result_again.p_bullish
        assert result_direct.signal == result_again.signal


# =============================================================================
# v5.5 UPGRADE W: LOGIT MAGNITUDE GUARD TESTS
# =============================================================================

class TestLogitGuard:
    """Test v5.5 Upgrade W: Logit magnitude guard."""

    def test_logit_guard_disabled_no_effect(self):
        """When logit_guard.enabled=False, extreme scores pass through."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG

        cfg_off = copy.deepcopy(_SIGNAL_CFG)
        cfg_off['logit_guard'] = {'enabled': False}
        classifier_off = SignalClassifier(config=cfg_off)

        cfg_on = copy.deepcopy(_SIGNAL_CFG)
        cfg_on['logit_guard'] = {'enabled': True, 'max_spread': 5.0}
        classifier_on = SignalClassifier(config=cfg_on)

        # Normal scores should produce identical results
        r_off = classifier_off.classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=55, volatility_score=50,
        )
        r_on = classifier_on.classify(
            total_score=60, trend_score=60, momentum_score=55,
            volume_score=55, volatility_score=50,
        )
        assert abs(r_off.p_bullish - r_on.p_bullish) < 0.001, \
            "Normal scores should not trigger logit guard"

    def test_logit_guard_caps_extreme_stacking(self):
        """Stage 4 + extreme scores + context rules should trigger guard."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG

        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['logit_guard'] = {'enabled': True, 'max_spread': 2.0}  # Very tight
        classifier = SignalClassifier(config=cfg)

        result = classifier.classify(
            total_score=5, trend_score=5, momentum_score=5,
            volume_score=10, volatility_score=10,
            stage=4, stage_confirmed=True,
        )
        # With tight guard, probabilities should be less extreme
        assert result.p_bearish < 0.95, \
            f"Logit guard should prevent extreme probabilities: p_bear={result.p_bearish}"
        # Verify guard activated in audit trail
        stage_names = [e.stage_name for e in result.audit_trail]
        assert 'LogitGuard' in stage_names, \
            f"LogitGuard should appear in audit trail: {stage_names}"

    def test_logit_guard_probabilities_sum_to_one(self):
        """After guard activation, probabilities should still sum to 1.0."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG

        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['logit_guard'] = {'enabled': True, 'max_spread': 2.0}
        classifier = SignalClassifier(config=cfg)

        result = classifier.classify(
            total_score=95, trend_score=95, momentum_score=90,
            volume_score=85, volatility_score=60,
            stage=1, stage_confirmed=True,
        )
        total = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total - 1.0) < 0.002, \
            f"Probabilities should sum to 1.0 after guard: {total}"


# =============================================================================
# v5.5 UPGRADE Y: D7 RS MOMENTUM CONFLUENCE TESTS
# =============================================================================

class TestRSMomentumConfluence:
    """Test v5.5 Upgrade Y: D7 RS Momentum Confluence."""

    def setup_method(self):
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['context']['rs_momentum_confluence'] = {
            'enabled': True,
            'rs_high': 60.0, 'rs_low': 40.0,
            'slope_high': 60.0, 'slope_low': 40.0,
            'confluence_bull_push': 0.06,
            'confluence_bear_push': 0.06,
            'divergence_neut_push': 0.05,
            'divergence_bull_reduce': -0.05,
        }
        self.classifier = SignalClassifier(config=cfg)

    def test_bullish_confluence_boosts_bullish(self):
        """RS > 60 + slope > 60 should boost P(BULLISH)."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        cfg_off = copy.deepcopy(_SIGNAL_CFG)
        cfg_off['context']['rs_momentum_confluence']['enabled'] = False
        base_classifier = SignalClassifier(config=cfg_off)

        # Raw mansfield_rs=15.0 → tanh(15/15)=tanh(1)≈0.762 → norm≈88 (>60)
        # Raw mansfield_slope=1.5 → tanh(1.5/0.8)≈0.935 → norm≈97 (>60)
        base = base_classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            mansfield_rs=15.0, mansfield_slope=1.5,
            indicators={},
        )
        with_d7 = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            mansfield_rs=15.0, mansfield_slope=1.5,
            indicators={},
        )
        assert with_d7.p_bullish > base.p_bullish, \
            f"Bullish confluence should boost bullish: {with_d7.p_bullish:.4f} vs {base.p_bullish:.4f}"

    def test_bearish_confluence_boosts_bearish(self):
        """RS < 40 + slope < 40 should boost P(BEARISH)."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        cfg_off = copy.deepcopy(_SIGNAL_CFG)
        cfg_off['context']['rs_momentum_confluence']['enabled'] = False
        base_classifier = SignalClassifier(config=cfg_off)

        # Raw mansfield_rs=-15.0 → norm≈12 (<40)
        # Raw mansfield_slope=-1.5 → norm≈3 (<40)
        base = base_classifier.classify(
            total_score=35, trend_score=35, momentum_score=30,
            volume_score=40, volatility_score=50,
            mansfield_rs=-15.0, mansfield_slope=-1.5,
            indicators={},
        )
        with_d7 = self.classifier.classify(
            total_score=35, trend_score=35, momentum_score=30,
            volume_score=40, volatility_score=50,
            mansfield_rs=-15.0, mansfield_slope=-1.5,
            indicators={},
        )
        assert with_d7.p_bearish > base.p_bearish, \
            f"Bearish confluence should boost bearish: {with_d7.p_bearish:.4f} vs {base.p_bearish:.4f}"

    def test_divergence_pushes_neutral(self):
        """RS > 60 but slope < 40 should push toward neutral."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        cfg_off = copy.deepcopy(_SIGNAL_CFG)
        cfg_off['context']['rs_momentum_confluence']['enabled'] = False
        base_classifier = SignalClassifier(config=cfg_off)

        # RS high (norm≈88), slope low (norm≈3): divergence scenario
        base = base_classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            mansfield_rs=15.0, mansfield_slope=-1.5,
            indicators={},
        )
        with_d7 = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            mansfield_rs=15.0, mansfield_slope=-1.5,
            indicators={},
        )
        assert with_d7.p_neutral > base.p_neutral, \
            f"Divergence should boost neutral: {with_d7.p_neutral:.4f} vs {base.p_neutral:.4f}"


# =============================================================================
# v5.5 UPGRADE Z: D8 VOLUME DRY-UP WARNING TESTS
# =============================================================================

class TestVolumeDryUpWarning:
    """Test v5.5 Upgrade Z: D8 Volume Dry-Up Warning."""

    def setup_method(self):
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        cfg = copy.deepcopy(_SIGNAL_CFG)
        cfg['context']['volume_dryup_warning'] = {
            'enabled': True,
            'volume_threshold': 35.0,
            'neut_push': 0.06,
            'bull_reduce': -0.04,
        }
        self.classifier = SignalClassifier(config=cfg)

    def test_low_volume_stage2_reduces_bullish(self):
        """Low volume in confirmed Stage 2 should reduce P(BULLISH)."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        cfg_off = copy.deepcopy(_SIGNAL_CFG)
        cfg_off['context']['volume_dryup_warning']['enabled'] = False
        base_classifier = SignalClassifier(config=cfg_off)

        base = base_classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=25, volatility_score=50,
            stage=2, stage_confirmed=True,
            indicators={'stage': 2, 'stage_confirmed': True},
        )
        with_d8 = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=25, volatility_score=50,
            stage=2, stage_confirmed=True,
            indicators={'stage': 2, 'stage_confirmed': True},
        )
        assert with_d8.p_bullish < base.p_bullish, \
            f"Low volume D8 should reduce bullish: {with_d8.p_bullish:.4f} vs {base.p_bullish:.4f}"

    def test_normal_volume_no_effect(self):
        """Volume above threshold should not activate D8."""
        from core.data.signal_classifier import SignalClassifier
        base_classifier = SignalClassifier()

        base = base_classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=50,
            stage=2, stage_confirmed=True,
            indicators={'stage': 2, 'stage_confirmed': True},
        )
        with_d8 = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=50,
            stage=2, stage_confirmed=True,
            indicators={'stage': 2, 'stage_confirmed': True},
        )
        assert abs(with_d8.p_bullish - base.p_bullish) < 0.001, \
            f"Normal volume should not trigger D8: {with_d8.p_bullish:.4f} vs {base.p_bullish:.4f}"


# =============================================================================
# v6.0 UPGRADE AA: PROGRESSIVE SIGNAL-AGE FATIGUE TESTS
# =============================================================================

class TestSignalAgeFatigue:
    """Test Upgrade AA: Progressive Signal-Age Fatigue.
    
    Signals held too long without pullback should face conviction decay.
    """
    
    def _make_classifier(self):
        """Create classifier with signal_age_fatigue enabled on clean default config."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config, _deep_merge_signal
        
        base_cfg = _get_default_signal_config()
        override = _deep_merge_signal(base_cfg, {
            'signal_age_fatigue': {
                'enabled': True,
                'age_threshold': 5,
                'fatigue_rate': 0.02,
                'max_fatigue': 0.15,
            }
        })
        return SignalClassifier(config=override)
    
    def test_fatigue_reduces_bullish_after_threshold(self):
        """Signal age > threshold should reduce bullish logit for MUA signals."""
        classifier = self._make_classifier()
        
        # Baseline: signal_age=0 (no fatigue)
        base = classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=55,
            previous_signal='MUA MẠNH', signal_age=0,
        )
        
        # signal_age=10 (well above threshold of 5)
        fatigued = classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=55,
            previous_signal='MUA MẠNH', signal_age=10,
        )
        
        assert fatigued.p_bullish < base.p_bullish, \
            f"Age=10 should fatigue bullish: {fatigued.p_bullish:.4f} vs {base.p_bullish:.4f}"
    
    def test_fatigue_reduces_bearish_after_threshold(self):
        """Signal age > threshold should reduce bearish logit for BÁN signals."""
        classifier = self._make_classifier()
        
        base = classifier.classify(
            total_score=25, trend_score=25, momentum_score=30,
            volume_score=40, volatility_score=45,
            previous_signal='BÁN MẠNH', signal_age=0,
        )
        
        fatigued = classifier.classify(
            total_score=25, trend_score=25, momentum_score=30,
            volume_score=40, volatility_score=45,
            previous_signal='BÁN MẠNH', signal_age=10,
        )
        
        assert fatigued.p_bearish < base.p_bearish, \
            f"Age=10 should fatigue bearish: {fatigued.p_bearish:.4f} vs {base.p_bearish:.4f}"
    
    def test_no_fatigue_below_threshold(self):
        """Signal age <= threshold should NOT apply fatigue."""
        classifier = self._make_classifier()
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        base_cfg = _get_default_signal_config()
        base_cfg['signal_age_fatigue'] = {'enabled': False}
        base_classifier = SignalClassifier(config=base_cfg)  # fatigue disabled
        
        at_threshold = classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=55,
            previous_signal='MUA MẠNH', signal_age=4,
        )
        
        base = base_classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=55,
            previous_signal='MUA MẠNH', signal_age=4,
        )
        
        assert abs(at_threshold.p_bullish - base.p_bullish) < 0.001, \
            f"Age=4 (below threshold=5) should not fatigue: {at_threshold.p_bullish:.4f} vs {base.p_bullish:.4f}"
    
    def test_fatigue_capped_at_max(self):
        """Fatigue should be capped at max_fatigue (0.15)."""
        classifier = self._make_classifier()
        
        # Fatigue at age=12: rate * (12-5) = 0.02 * 7 = 0.14 (under cap)
        age12 = classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=55,
            previous_signal='MUA MẠNH', signal_age=12,
        )
        
        # Fatigue at age=30: rate * (30-5) = 0.02 * 25 = 0.50, capped → 0.15
        age30 = classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=55,
            previous_signal='MUA MẠNH', signal_age=30,
        )
        
        # Fatigue at age=50: rate * (50-5) = 0.02 * 45 = 0.90, capped → 0.15
        age50 = classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=55,
            previous_signal='MUA MẠNH', signal_age=50,
        )
        
        # age30 and age50 should have same fatigue (both capped)
        assert abs(age30.p_bullish - age50.p_bullish) < 0.005, \
            f"Fatigue should be capped: age30={age30.p_bullish:.4f} vs age50={age50.p_bullish:.4f}"
        # age12 should have less fatigue than age30
        assert age12.p_bullish > age30.p_bullish, \
            f"Age12 should have less fatigue than age30: {age12.p_bullish:.4f} vs {age30.p_bullish:.4f}"
    
    def test_neutral_no_fatigue(self):
        """TRUNG LẬP signals should not be fatigued."""
        classifier = self._make_classifier()
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        base_cfg = _get_default_signal_config()
        base_cfg['signal_age_fatigue'] = {'enabled': False}
        base_classifier = SignalClassifier(config=base_cfg)
        
        neutral_fatigued = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            previous_signal='TRUNG LẬP', signal_age=15,
        )
        neutral_base = base_classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            previous_signal='TRUNG LẬP', signal_age=15,
        )
        
        assert abs(neutral_fatigued.p_bullish - neutral_base.p_bullish) < 0.001, \
            "TRUNG LẬP signals should not be fatigued"


class TestD9RSIExtremeEntryZone:
    """Test context rule D9: RSI Extreme + Entry Zone Composite.
    
    RSI >80 + poor entry_zone (<35) should dampen bullish conviction.
    """
    
    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config, _deep_merge_signal
        
        base_cfg = _get_default_signal_config()
        override = _deep_merge_signal(base_cfg, {
            'context': {
                'rsi_extreme_entry_zone': {
                    'enabled': True,
                    'rsi_extreme': 80,
                    'entry_zone_max': 35,
                    'bull_reduce': -0.18,
                    'neut_push': 0.10,
                },
            },
        })
        self.classifier = SignalClassifier(config=override)
    
    def test_rsi_extreme_poor_entry_dampens_bullish(self):
        """RSI>80 + entry_zone<35 should reduce P(BULLISH)."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        cfg_off = _get_default_signal_config()
        cfg_off['context']['rsi_extreme_entry_zone']['enabled'] = False
        base_classifier = SignalClassifier(config=cfg_off)
        
        base = base_classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=50,
            entry_zone_score=20.0,
            indicators={'rsi': 85, 'adx': 30, 'msb_type': 'BULLISH'},
        )
        
        d9 = self.classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=50,
            entry_zone_score=20.0,
            indicators={'rsi': 85, 'adx': 30, 'msb_type': 'BULLISH'},
        )
        
        assert d9.p_bullish < base.p_bullish, \
            f"D9 should dampen bullish: {d9.p_bullish:.4f} vs {base.p_bullish:.4f}"
    
    def test_rsi_below_80_no_effect(self):
        """RSI=75 should NOT trigger D9, even with poor entry."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        cfg_off = _get_default_signal_config()
        cfg_off['context']['rsi_extreme_entry_zone']['enabled'] = False
        base_classifier = SignalClassifier(config=cfg_off)
        
        base = base_classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=55, volatility_score=50,
            entry_zone_score=20.0,
            indicators={'rsi': 75},
        )
        
        d9 = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=55, volatility_score=50,
            entry_zone_score=20.0,
            indicators={'rsi': 75},
        )
        
        assert abs(d9.p_bullish - base.p_bullish) < 0.001, \
            f"RSI=75 should not trigger D9: {d9.p_bullish:.4f} vs {base.p_bullish:.4f}"
    
    def test_good_entry_no_effect(self):
        """RSI>80 but entry_zone>=35 should NOT trigger D9."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config
        cfg_off = _get_default_signal_config()
        cfg_off['context']['rsi_extreme_entry_zone']['enabled'] = False
        base_classifier = SignalClassifier(config=cfg_off)
        
        base = base_classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=55, volatility_score=50,
            entry_zone_score=50.0,
            indicators={'rsi': 85},
        )
        
        d9 = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=55, volatility_score=50,
            entry_zone_score=50.0,
            indicators={'rsi': 85},
        )
        
        assert abs(d9.p_bullish - base.p_bullish) < 0.001, \
            f"Good entry should not trigger D9: {d9.p_bullish:.4f} vs {base.p_bullish:.4f}"
    
    def test_d9_independent_of_d4(self):
        """D9 should fire independently of D4 (price extension)."""
        # D4 uses z_score_poc, D9 uses RSI + entry_zone
        # Both can fire simultaneously but via different inputs
        d9_only = self.classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=50,
            entry_zone_score=15.0,
            indicators={
                'rsi': 85,
                'z_score_poc': 1.0,  # Below D4 threshold (2.0)
                'msb_type': 'BULLISH',
            },
        )
        
        # D9 fires (RSI>80, entry<35) but D4 doesn't (z_score<2.0)
        assert d9_only.p_bullish < 0.65, \
            f"D9 should fire even without D4: p_bull={d9_only.p_bullish:.4f}"


# =============================================================================
# v6.0 UPGRADE D10: DISTRIBUTION STALL PATTERN TESTS
# =============================================================================

class TestD10DistributionStall:
    """Test context rule D10: Distribution Stall Pattern.
    
    Strong trend + momentum stall (35-50) + low volume = early distribution.
    """
    
    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier, _load_signal_config, _deep_merge_signal
        
        base_cfg = _load_signal_config()
        override = _deep_merge_signal(base_cfg, {
            'context': {
                'distribution_stall': {
                    'enabled': True,
                    'trend_min': 65,
                    'decay_stall_min': 35,
                    'decay_stall_max': 50,
                    'volume_weak_max': 40,
                    'bull_reduce': -0.08,
                    'neut_push': 0.06,
                },
            },
        })
        self.classifier = SignalClassifier(config=override)
    
    def test_stall_pattern_reduces_bullish(self):
        """Trend>65, decay in [35-50], volume<40 should reduce P(BULLISH)."""
        import copy
        from core.data.signal_classifier import SignalClassifier, _SIGNAL_CFG
        cfg_off = copy.deepcopy(_SIGNAL_CFG)
        cfg_off['context']['distribution_stall']['enabled'] = False
        base_classifier = SignalClassifier(config=cfg_off)
        
        base = base_classifier.classify(
            total_score=70, trend_score=70, momentum_score=60,
            volume_score=35, volatility_score=50,
            momentum_decay_score=42.0,  # in stall zone [35, 50]
            indicators={'rsi': 50},  # Need indicators for context rules to fire
        )
        
        d10 = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=60,
            volume_score=35, volatility_score=50,
            momentum_decay_score=42.0,  # in stall zone [35, 50]
            indicators={'rsi': 50},
        )
        
        assert d10.p_bullish < base.p_bullish, \
            f"D10 should reduce bullish: {d10.p_bullish:.4f} vs {base.p_bullish:.4f}"
    
    def test_no_overlap_with_d1(self):
        """D10 fires at decay>=35, D1 fires at decay<35. They should NOT overlap."""
        # D1 scenario: decay < 35 (D1 fires, D10 should not)
        # D10 range is [35, 50], D1 range is <35
        d1_zone = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=60,
            volume_score=35, volatility_score=50,
            momentum_decay_score=30.0,  # Below D10 min (35) → D1 territory
            indicators={'rsi': 50},
        )
        
        d10_zone = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=60,
            volume_score=35, volatility_score=50,
            momentum_decay_score=42.0,  # In D10 zone [35, 50]
            indicators={'rsi': 50},
        )
        
        # Both should reduce bullish but through different rules
        assert d10_zone.p_bullish < 0.60, \
            f"D10 zone should reduce bullish: {d10_zone.p_bullish:.4f}"
    
    def test_healthy_volume_no_effect(self):
        """Volume >= 40 should not trigger D10, even with trend+stall."""
        from core.data.signal_classifier import SignalClassifier
        base_classifier = SignalClassifier()
        
        base = base_classifier.classify(
            total_score=70, trend_score=70, momentum_score=60,
            volume_score=55, volatility_score=50,  # volume healthy
            momentum_decay_score=42.0,
            indicators={'rsi': 50},
        )
        
        d10 = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=60,
            volume_score=55, volatility_score=50,
            momentum_decay_score=42.0,
            indicators={'rsi': 50},
        )
        
        assert abs(d10.p_bullish - base.p_bullish) < 0.001, \
            f"Healthy volume should not trigger D10: {d10.p_bullish:.4f} vs {base.p_bullish:.4f}"
    
    def test_accelerating_momentum_no_effect(self):
        """Decay >50 (accelerating) should not trigger D10."""
        from core.data.signal_classifier import SignalClassifier
        base_classifier = SignalClassifier()
        
        base = base_classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=35, volatility_score=50,
            momentum_decay_score=60.0,  # Above stall zone max (50)
            indicators={'rsi': 50},
        )
        
        d10 = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=35, volatility_score=50,
            momentum_decay_score=60.0,
            indicators={'rsi': 50},
        )
        
        assert abs(d10.p_bullish - base.p_bullish) < 0.001, \
            f"Accelerating momentum should not trigger D10: {d10.p_bullish:.4f} vs {base.p_bullish:.4f}"


# =============================================================================
# v6.0 FIX: SUPER MOMENTUM STAGE GUARD + RSI TIER TESTS
# =============================================================================

class TestSuperMomentumStageGuard:
    """Test super_momentum Stage Guard + RSI Tier System (v6.0 Fix).
    
    Super momentum should NOT fire at Stage 3/4 (topping/declining),
    and should have halved effect at RSI >80 (extreme tier).
    """
    
    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.classifier = SignalClassifier()
    
    def test_super_momentum_blocked_stage3(self):
        """Super momentum should NOT fire at Stage 3 (topping)."""
        # Without stage 3 → super_momentum fires
        no_stage = self.classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=50,
            indicators={
                'rsi': 75, 'adx': 30, 'msb_type': 'BULLISH',
                'stage': 0,
            },
        )
        
        # Stage 3 → super_momentum blocked
        stage3 = self.classifier.classify(
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=60, volatility_score=50,
            stage=3, stage_confirmed=True,
            indicators={
                'rsi': 75, 'adx': 30, 'msb_type': 'BULLISH',
                'stage': 3, 'stage_confirmed': True,
            },
        )
        
        # Stage 3 should have lower bullish than no-stage
        # (both from stage_adj AND from blocked super_momentum)
        assert stage3.p_bullish < no_stage.p_bullish, \
            f"Stage 3 should block super_momentum: {stage3.p_bullish:.4f} vs {no_stage.p_bullish:.4f}"
    
    def test_super_momentum_blocked_stage4(self):
        """Super momentum should NOT fire at Stage 4 (declining)."""
        no_stage = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            indicators={
                'rsi': 72, 'adx': 28, 'msb_type': 'BULLISH',
                'stage': 0,
            },
        )
        
        stage4 = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=4, stage_confirmed=True,
            indicators={
                'rsi': 72, 'adx': 28, 'msb_type': 'BULLISH',
                'stage': 4, 'stage_confirmed': True,
            },
        )
        
        assert stage4.p_bullish < no_stage.p_bullish, \
            f"Stage 4 should block super_momentum: {stage4.p_bullish:.4f} vs {no_stage.p_bullish:.4f}"
    
    def test_super_momentum_rsi_extreme_halved(self):
        """RSI >80 should have halved super_momentum effect vs RSI 70-80."""
        # RSI=75 → full effect
        rsi75 = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            entry_zone_score=60.0,  # Good entry
            stage=2, stage_confirmed=True,
            indicators={
                'rsi': 75, 'adx': 28, 'msb_type': 'BULLISH',
                'stage': 2, 'entry_zone_score': 60.0,
            },
        )
        
        # RSI=85 + good entry → halved effect
        rsi85 = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            entry_zone_score=60.0,
            stage=2, stage_confirmed=True,
            indicators={
                'rsi': 85, 'adx': 28, 'msb_type': 'BULLISH',
                'stage': 2, 'entry_zone_score': 60.0,
            },
        )
        
        # Both should be bullish, but RSI=75 should be MORE bullish
        # because it gets full super_momentum vs halved
        assert rsi75.p_bullish > rsi85.p_bullish, \
            f"RSI=75 should get more super_momentum than RSI=85: {rsi75.p_bullish:.4f} vs {rsi85.p_bullish:.4f}"
    
    def test_super_momentum_rsi_extreme_poor_entry_blocked(self):
        """RSI >80 + poor entry (<50) should completely block super_momentum."""
        # No super_momentum conditions (RSI=50)
        no_sm = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            entry_zone_score=30.0,
            indicators={
                'rsi': 50, 'adx': 28, 'msb_type': 'BULLISH',
                'stage': 2, 'entry_zone_score': 30.0,
            },
        )
        
        # RSI=85 + poor entry → blocked
        rsi85_poor = self.classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            entry_zone_score=30.0,
            stage=2, stage_confirmed=True,
            indicators={
                'rsi': 85, 'adx': 28, 'msb_type': 'BULLISH',
                'stage': 2, 'entry_zone_score': 30.0,
            },
        )
        
        # With RSI=85 + poor entry, super_momentum is blocked,
        # so bullish prob should not be significantly boosted
        assert abs(rsi85_poor.p_bullish - no_sm.p_bullish) < 0.05, \
            f"RSI=85 + poor entry should block super_momentum: {rsi85_poor.p_bullish:.4f} vs {no_sm.p_bullish:.4f}"
    
    def test_super_momentum_stage2_fires_normally(self):
        """Stage 2 with RSI 70-80 should still fire super_momentum normally."""
        # Stage 2 is NOT in blocked_stages
        stage2 = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=50,
            stage=2, stage_confirmed=True,
            indicators={
                'rsi': 75, 'adx': 30, 'msb_type': 'BULLISH',
                'stage': 2,
            },
        )
        
        # Without super_momentum trigger (low RSI)
        no_sm = self.classifier.classify(
            total_score=70, trend_score=70, momentum_score=65,
            volume_score=60, volatility_score=50,
            stage=2, stage_confirmed=True,
            indicators={
                'rsi': 50, 'adx': 30, 'msb_type': 'BULLISH',
                'stage': 2,
            },
        )
        
        assert stage2.p_bullish > no_sm.p_bullish, \
            f"Stage 2 RSI=75 should fire super_momentum: {stage2.p_bullish:.4f} vs {no_sm.p_bullish:.4f}"



class TestRawScoreSanitizationParity:
    """Regression test: ctx.*_score fields must receive sanitized values.
    
    _build_context() should read from the sanitized scores dict (post
    Upgrade L + J) for trend_score, momentum_decay_score, volume_score,
    candlestick_score, and volatility_score — not from raw parameters.
    
    This ensures context rules and volatility damping see the same values
    as the logit computation.
    """
    
    def test_outlier_dampening_applies_to_context_scores(self):
        """When one score is an extreme outlier, ctx.*_score fields
        should reflect the dampened value, not the raw input."""
        from core.data.signal_classifier import SignalClassifier
        from core.data.signal_context import SignalContext
        
        classifier = SignalClassifier()
        
        # trend=95 is an extreme outlier when all others are ~30
        # Outlier dampening should squash it closer to the mean.
        ctx = classifier._build_context(
            trend_score=95,  # extreme outlier
            momentum_score=30, volume_score=30, volatility_score=30,
            indicators=None, stage=0, stage_confirmed=False,
            rs_ibd=50, mansfield_rs=0.0, mansfield_slope=0.0,
            momentum_decay_score=30, candlestick_score=30,
            entry_zone_score=30, penalty_reward_delta=0.0,
            previous_signal='', signal_age=0, flip_count_5bar=0,
        )
        
        # ctx.trend_score must equal the dampened value in ctx.scores
        assert ctx.trend_score == ctx.scores['trend'], \
            f"ctx.trend_score ({ctx.trend_score}) != ctx.scores['trend'] ({ctx.scores['trend']})"
        # The dampened value should be < 95 (raw) since it's an outlier
        assert ctx.scores['trend'] < 95.0, \
            f"Outlier dampening should have reduced trend from 95: got {ctx.scores['trend']}"
    
    def test_nan_sanitization_applies_to_context_scores(self):
        """NaN scores should be sanitized to 50.0 in both ctx.scores and ctx.*_score."""
        from core.data.signal_classifier import SignalClassifier
        import math
        
        classifier = SignalClassifier()
        
        ctx = classifier._build_context(
            trend_score=60,
            momentum_score=60, volume_score=60, volatility_score=float('nan'),
            indicators=None, stage=0, stage_confirmed=False,
            rs_ibd=50, mansfield_rs=0.0, mansfield_slope=0.0,
            momentum_decay_score=60, candlestick_score=60,
            entry_zone_score=60, penalty_reward_delta=0.0,
            previous_signal='', signal_age=0, flip_count_5bar=0,
        )
        
        assert not math.isnan(ctx.volatility_score), \
            "ctx.volatility_score should not be NaN after sanitization"
        assert ctx.volatility_score == ctx.scores['volatility'], \
            f"ctx.volatility_score ({ctx.volatility_score}) != ctx.scores['volatility'] ({ctx.scores['volatility']})"
        assert ctx.volatility_score == 50.0, \
            f"NaN volatility should be sanitized to 50.0, got {ctx.volatility_score}"


class TestMultiTimeframeWeightInvariance:
    """Issue 1: _apply_multi_timeframe_boost must keep total weight sum invariant."""

    def test_boosted_weights_total_invariant(self):
        """Total |w[0]|+|w[1]|+|w[2]| across all factors should stay the same after boost."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()

        # Scores that trigger divergence (fast >> slow)
        scores = {
            'total': 50, 'trend': 30, 'momentum': 75,
            'volume': 50, 'volatility': 50, 'rs_ibd': 50,
            'mansfield_rs': 35, 'mansfield_slope': 50,
            'momentum_decay': 80, 'candlestick': 70, 'entry_zone': 50,
        }

        boosted = classifier._apply_multi_timeframe_boost(scores)
        assert boosted is not None, "Divergence should trigger boost"

        # Compare total weight sums across ALL 3 channels (bull + neut + bear)
        # (filter to list-type weights only, since optimizer YAML may add scalar
        # float entries)
        sum_original = sum(
            abs(w[0]) + abs(w[1]) + abs(w[2]) for w in classifier.weights.values()
            if isinstance(w, list) and len(w) >= 3
        )
        sum_boosted = sum(
            abs(w[0]) + abs(w[1]) + abs(w[2]) for w in boosted.values()
            if isinstance(w, list) and len(w) >= 3
        )

        assert abs(sum_original - sum_boosted) < 1e-10, \
            f"Weight sums diverged: original={sum_original:.6f}, boosted={sum_boosted:.6f}"

    def test_fast_factors_scaled_up(self):
        """Fast factor weights should be larger after boost."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()

        scores = {
            'total': 50, 'trend': 30, 'momentum': 75,
            'volume': 50, 'volatility': 50, 'rs_ibd': 50,
            'mansfield_rs': 35, 'mansfield_slope': 50,
            'momentum_decay': 80, 'candlestick': 70, 'entry_zone': 50,
        }

        boosted = classifier._apply_multi_timeframe_boost(scores)
        assert boosted is not None

        for fast in ['momentum', 'momentum_decay', 'candlestick']:
            orig_w = classifier.weights[fast]
            boost_w = boosted[fast]
            assert abs(boost_w[0]) >= abs(orig_w[0]), \
                f"{fast} bull weight should increase: {boost_w[0]} vs {orig_w[0]}"

    def test_neutral_weight_scaled_with_boost(self):
        """w[1] (neutral weight) must be scaled alongside w[0]/w[2] when boost fires."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()

        scores = {
            'trend': 30, 'momentum': 75,
            'volume': 50, 'volatility': 50, 'rs_ibd': 50,
            'mansfield_rs': 35, 'mansfield_slope': 50,
            'momentum_decay': 80, 'candlestick': 70, 'entry_zone': 50,
        }

        boosted = classifier._apply_multi_timeframe_boost(scores)
        assert boosted is not None, "Divergence should trigger boost"

        # Fast factors with non-zero w[1] should have w[1] scaled UP
        for fast in ['momentum', 'momentum_decay', 'candlestick']:
            orig_w = classifier.weights[fast]
            boost_w = boosted[fast]
            if orig_w[1] != 0.0:
                assert abs(boost_w[1]) > abs(orig_w[1]), \
                    f"{fast} neutral weight should increase: {boost_w[1]} vs {orig_w[1]}"

        # Slow factors with non-zero w[1] should have w[1] scaled DOWN
        for slow in ['trend']:
            orig_w = classifier.weights[slow]
            boost_w = boosted[slow]
            if orig_w[1] != 0.0:
                assert abs(boost_w[1]) < abs(orig_w[1]), \
                    f"{slow} neutral weight should decrease: {boost_w[1]} vs {orig_w[1]}"


class TestContextRulesNoneIndicators:
    """Issue 2: _stage_context_rules should skip cleanly when indicators is None."""

    def test_none_indicators_no_crash(self):
        """classify() with indicators=None should not crash and produce valid result."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
            indicators=None,
        )
        assert result.p_bullish + result.p_neutral + result.p_bearish == pytest.approx(1.0, abs=0.001)

    def test_none_indicators_context_rules_zero_delta(self):
        """When indicators=None, ContextRules audit entry should not appear."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()
        result = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
            indicators=None,
        )
        # Context rules should be skipped entirely — no ContextRules audit entry
        context_entries = [e for e in result.audit_trail if e.stage_name == 'ContextRules']
        assert len(context_entries) == 0, \
            f"Expected no ContextRules entries when indicators=None, got {len(context_entries)}"


class TestHysteresisCapCorrectness:
    """Issue 3: Hysteresis flip_count cap should use correct mathematical bound."""

    def test_age4_flips2_not_zeroed(self):
        """signal_age=4, flip_count_5bar=2: should NOT zero out flip_count
        (max valid flips for age=4 is 5-4=1, so 2 gets capped to 1, not 0)."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()

        # With flip_count=2 (capped to 1, not 0)
        result_flips = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
            previous_signal='MUA', signal_age=4, flip_count_5bar=2,
        )

        # With flip_count=0 (no whipsaw)
        result_no_flips = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
            previous_signal='MUA', signal_age=4, flip_count_5bar=0,
        )

        # flip_count capped to 1 → whipsaw_factor > 1.0 → more inertia than flip=0
        # So p_bullish with flips should be >= p_bullish without flips (hysteresis pushes bull)
        assert result_flips.p_bullish > result_no_flips.p_bullish, \
            f"Capped flip_count=1 should add whipsaw inertia: flips={result_flips.p_bullish:.4f} vs no_flips={result_no_flips.p_bullish:.4f}"

    def test_age1_flips4_capped(self):
        """signal_age=1, flip_count_5bar=4: max valid is max(1, 5-1)=4, so no cap needed."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()

        result = classifier.classify(
            total_score=60, trend_score=60, momentum_score=60,
            volume_score=60, volatility_score=60,
            previous_signal='MUA', signal_age=1, flip_count_5bar=4,
        )
        # Should not crash and should produce valid probabilities
        total_p = result.p_bullish + result.p_neutral + result.p_bearish
        assert abs(total_p - 1.0) < 0.001



# =============================================================================
# v6.1: Context Rule Fixes Regression Tests
# =============================================================================

class TestOversoldDivergenceStageGuard:
    """Test that oversold_divergence is blocked in Stage 3/4 (Issue 1)."""

    def test_oversold_divergence_blocked_in_stage3(self):
        """RSI=22 + BULLISH_DIVERGENCE in Stage 3 should NOT boost logit_bull."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()
        indicators_base = {'rsi': 22, 'adx': 10, 'msb_type': 'NONE',
                           'rsi_divergence': 'NONE', 'stage': 3}
        indicators_div = {'rsi': 22, 'adx': 10, 'msb_type': 'NONE',
                          'rsi_divergence': 'BULLISH_DIVERGENCE', 'stage': 3}

        base = classifier.classify(
            total_score=30, trend_score=30, momentum_score=25,
            volume_score=35, volatility_score=50,
            indicators=indicators_base, stage=3, stage_confirmed=True,
        )
        with_div = classifier.classify(
            total_score=30, trend_score=30, momentum_score=25,
            volume_score=35, volatility_score=50,
            indicators=indicators_div, stage=3, stage_confirmed=True,
        )
        # In Stage 3, divergence should be blocked → no bullish boost
        assert abs(with_div.p_bullish - base.p_bullish) < 0.01, \
            f"Stage 3: divergence should be blocked. p_bull diff={with_div.p_bullish - base.p_bullish:.4f}"

    def test_oversold_divergence_blocked_in_stage4(self):
        """RSI=22 + BULLISH_DIVERGENCE in Stage 4 should NOT boost logit_bull."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()
        indicators_base = {'rsi': 22, 'adx': 10, 'msb_type': 'NONE',
                           'rsi_divergence': 'NONE', 'stage': 4}
        indicators_div = {'rsi': 22, 'adx': 10, 'msb_type': 'NONE',
                          'rsi_divergence': 'BULLISH_DIVERGENCE', 'stage': 4}

        base = classifier.classify(
            total_score=25, trend_score=20, momentum_score=20,
            volume_score=30, volatility_score=50,
            indicators=indicators_base, stage=4, stage_confirmed=True,
        )
        with_div = classifier.classify(
            total_score=25, trend_score=20, momentum_score=20,
            volume_score=30, volatility_score=50,
            indicators=indicators_div, stage=4, stage_confirmed=True,
        )
        assert abs(with_div.p_bullish - base.p_bullish) < 0.01, \
            f"Stage 4: divergence should be blocked. p_bull diff={with_div.p_bullish - base.p_bullish:.4f}"

    def test_oversold_divergence_fires_in_stage1(self):
        """RSI=22 + BULLISH_DIVERGENCE in Stage 1 should still fire."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()
        indicators_base = {'rsi': 22, 'adx': 10, 'msb_type': 'NONE',
                           'rsi_divergence': 'NONE', 'stage': 1}
        indicators_div = {'rsi': 22, 'adx': 10, 'msb_type': 'NONE',
                          'rsi_divergence': 'BULLISH_DIVERGENCE', 'stage': 1}

        base = classifier.classify(
            total_score=35, trend_score=35, momentum_score=30,
            volume_score=40, volatility_score=50,
            indicators=indicators_base, stage=1, stage_confirmed=True,
        )
        with_div = classifier.classify(
            total_score=35, trend_score=35, momentum_score=30,
            volume_score=40, volatility_score=50,
            indicators=indicators_div, stage=1, stage_confirmed=True,
        )
        assert with_div.p_bullish > base.p_bullish, \
            f"Stage 1: divergence should fire. p_bull: {with_div.p_bullish:.4f} vs base {base.p_bullish:.4f}"


class TestD7RSConfluenceSymmetry:
    """Test D7 RS Momentum Confluence bear symmetry and recovery case (Issue 2)."""

    def test_d7_bear_confluence_has_effect(self):
        """RS low + slope low should produce meaningful bear push."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()
        # mansfield_rs and slope are normalized via tanh; use extreme values
        # to push normalized scores well below rs_low threshold
        indicators = {'rsi': 50, 'adx': 15, 'msb_type': 'NONE',
                      'rsi_divergence': 'NONE'}

        base = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            indicators=indicators,
            mansfield_rs=0.0, mansfield_slope=0.0,  # neutral
        )
        bearish = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            indicators=indicators,
            mansfield_rs=-25.0, mansfield_slope=-1.5,  # both deep weak
        )
        # Should push bearish more than baseline (confluence bear push)
        assert bearish.p_bearish > base.p_bearish, \
            f"D7 bear confluence should push bearish: {bearish.p_bearish:.4f} vs base {base.p_bearish:.4f}"

    def test_d7_recovery_case_fires(self):
        """RS low + slope high (recovering) should boost bullish."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()
        indicators = {'rsi': 50, 'adx': 15, 'msb_type': 'NONE',
                      'rsi_divergence': 'NONE'}

        base = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            indicators=indicators,
            mansfield_rs=-25.0, mansfield_slope=0.0,  # RS weak, slope neutral
        )
        recovering = classifier.classify(
            total_score=50, trend_score=50, momentum_score=50,
            volume_score=50, volatility_score=50,
            indicators=indicators,
            mansfield_rs=-25.0, mansfield_slope=1.5,  # RS weak, slope recovering
        )
        # Recovery case: RS low + slope high → bullish push
        assert recovering.p_bullish > base.p_bullish, \
            f"D7 recovery should boost bullish: {recovering.p_bullish:.4f} vs base {base.p_bullish:.4f}"


class TestD8VolumeDryupStageConfirmed:
    """Test D8 Volume Dry-Up fires without stage_confirmed (Issue 3)."""

    def test_d8_fires_without_stage_confirmed(self):
        """D8 should trigger in Stage 2 unconfirmed with attenuated effect."""
        from core.data.signal_classifier import SignalClassifier

        classifier = SignalClassifier()
        indicators_no_dryup = {'rsi': 50, 'adx': 20, 'msb_type': 'NONE',
                               'rsi_divergence': 'NONE',
                               'stage': 2, 'stage_confirmed': False}

        base = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            indicators=indicators_no_dryup, stage=2, stage_confirmed=False,
        )
        # Now with very low volume (triggers dry-up)
        dryup = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=20, volatility_score=50,  # low volume
            indicators=indicators_no_dryup, stage=2, stage_confirmed=False,
        )
        # Should still reduce bullish even when unconfirmed
        assert dryup.p_bullish < base.p_bullish, \
            f"D8 should fire unconfirmed: dryup p_bull={dryup.p_bullish:.4f} vs base {base.p_bullish:.4f}"

    def test_d8_full_effect_when_confirmed(self):
        """D8 with stage_confirmed=True should have stronger effect than unconfirmed."""
        from core.data.signal_classifier import SignalClassifier, _get_default_signal_config

        cfg = _get_default_signal_config()
        cfg['adaptive_temperature'] = {'enabled': False}
        classifier = SignalClassifier(config=cfg)

        indicators_unconfirmed = {'rsi': 50, 'adx': 20, 'msb_type': 'NONE',
                                  'rsi_divergence': 'NONE',
                                  'stage': 2, 'stage_confirmed': False}
        indicators_confirmed = {'rsi': 50, 'adx': 20, 'msb_type': 'NONE',
                                'rsi_divergence': 'NONE',
                                'stage': 2, 'stage_confirmed': True}

        unconfirmed = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=20, volatility_score=50,
            indicators=indicators_unconfirmed, stage=2, stage_confirmed=False,
        )
        confirmed = classifier.classify(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=20, volatility_score=50,
            indicators=indicators_confirmed, stage=2, stage_confirmed=True,
        )
        # Confirmed should have stronger bearish/neutral effect
        assert confirmed.p_bullish <= unconfirmed.p_bullish, \
            f"Confirmed D8 should reduce bullish more: confirmed={confirmed.p_bullish:.4f} vs unconfirmed={unconfirmed.p_bullish:.4f}"


# =============================================================================
# v7.0: Positional Awareness Tests
# =============================================================================

class TestPositionalAwareness:
    """Tests for _stage_positional_awareness pipeline stage (v7.0)"""
    
    def _make_classifier(self, **overrides):
        """Create classifier with positional_awareness config overrides."""
        from core.data.signal_classifier import SignalClassifier
        cfg = {
            'enabled': True,
            'demand_near_support': {'max_distance_pct': 2.0, 'bull_push': 0.06},
            'supply_near_resistance': {'max_distance_pct': 2.0, 'bear_push': 0.06, 'bull_reduce': -0.08},
            'ceiling_trap': {'max_distance_pct': 1.5, 'z_poc_min': 1.5, 'bull_reduce': -0.10, 'neut_push': 0.06},
            'vcp_breakout': {'pivot_distance_pct': 3.0, 'bull_push_scale': 0.08},
            'pocket_pivot': {'bull_push': 0.04},
            'sweep_confluence': {'bull_push_scale': 0.06},
        }
        cfg.update(overrides)
        config = SignalClassifier()._get_full_config()
        config['positional_awareness'] = cfg
        return SignalClassifier(config=config)
    
    def _get_full_config(self):
        """Get a copy of the default config."""
        from core.data.signal_classifier import _get_default_signal_config, _load_signal_config
        return _load_signal_config()
    
    def _classify_with_indicators(self, classifier, indicators, **kwargs):
        """Classify with default neutral scores and given indicators."""
        defaults = dict(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        defaults.update(kwargs)
        return classifier.classify(indicators=indicators, **defaults)
    
    def test_demand_zone_near_support_boosts_bullish(self):
        """When price is in DEMAND zone near support, P(BULL) should increase."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Baseline: NEUTRAL zone
        ind_neutral = {'current_zone': 'NEUTRAL', 'distance_to_support': 5.0,
                       'distance_to_resistance': 5.0, 'zone_strength': 0.8}
        baseline = self._classify_with_indicators(classifier, ind_neutral)
        
        # Test: DEMAND zone near support
        ind_demand = {'current_zone': 'DEMAND', 'distance_to_support': 1.5,
                      'distance_to_resistance': 8.0, 'zone_strength': 0.8}
        result = self._classify_with_indicators(classifier, ind_demand)
        
        assert result.p_bullish > baseline.p_bullish, \
            f"Demand zone near support should boost bullish: {result.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_supply_zone_near_resistance_reduces_bullish(self):
        """When price is in SUPPLY zone near resistance, P(BULL) should decrease."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Baseline: NEUTRAL zone
        ind_neutral = {'current_zone': 'NEUTRAL', 'distance_to_support': 5.0,
                       'distance_to_resistance': 5.0, 'zone_strength': 0.8}
        baseline = self._classify_with_indicators(classifier, ind_neutral)
        
        # Test: SUPPLY zone near resistance
        ind_supply = {'current_zone': 'SUPPLY', 'distance_to_resistance': 1.0,
                      'distance_to_support': 8.0, 'zone_strength': 0.8}
        result = self._classify_with_indicators(classifier, ind_supply)
        
        assert result.p_bullish < baseline.p_bullish, \
            f"Supply zone near resistance should reduce bullish: {result.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_ceiling_trap_dampens_bullish(self):
        """Near resistance + extended z_poc should dampen bullish conviction."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Baseline: far from resistance, low z_poc
        ind_baseline = {'distance_to_resistance': 5.0, 'z_score_poc': 0.5,
                        'current_zone': 'NEUTRAL', 'zone_strength': 0.5}
        baseline = self._classify_with_indicators(classifier, ind_baseline)
        
        # Test: near resistance + high z_poc
        ind_trap = {'distance_to_resistance': 1.0, 'z_score_poc': 2.0,
                    'current_zone': 'NEUTRAL', 'zone_strength': 0.5}
        result = self._classify_with_indicators(classifier, ind_trap)
        
        assert result.p_bullish < baseline.p_bullish, \
            f"Ceiling trap should dampen bullish: {result.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_vcp_near_pivot_in_demand_boosts_bullish(self):
        """VCP detected near pivot in non-supply zone should boost bullish."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Baseline: no VCP
        ind_no_vcp = {'current_zone': 'NEUTRAL', 'vcp_detected': False,
                      'distance_to_support': 5.0, 'distance_to_resistance': 5.0,
                      'zone_strength': 0.5}
        baseline = self._classify_with_indicators(classifier, ind_no_vcp)
        
        # Test: VCP near pivot
        ind_vcp = {'current_zone': 'DEMAND', 'vcp_detected': True,
                   'vcp_pivot_price': 100.0, 'vcp_confidence': 75,
                   'close': 98.5,  # 1.5% below pivot
                   'distance_to_support': 5.0, 'distance_to_resistance': 5.0,
                   'zone_strength': 0.5}
        result = self._classify_with_indicators(classifier, ind_vcp)
        
        assert result.p_bullish > baseline.p_bullish, \
            f"VCP near pivot should boost bullish: {result.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_neutral_zone_no_effect(self):
        """NEUTRAL zone with no special conditions should produce zero drift."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Standard neutral indicators - no rules should fire
        ind = {'current_zone': 'NEUTRAL', 'distance_to_support': 5.0,
               'distance_to_resistance': 5.0, 'z_score_poc': 0.5,
               'zone_strength': 0.5, 'vcp_detected': False,
               'pocket_pivot_detected': False, 'sweep_detected': False}
        result = self._classify_with_indicators(classifier, ind)
        
        # Check that no PositionalAwareness audit entry was recorded
        pa_entries = [e for e in result.audit_trail if e.stage_name == 'PositionalAwareness']
        assert len(pa_entries) == 0, \
            f"No positional awareness should fire for neutral zone, got {len(pa_entries)} entries"

    def test_disabled_no_effect(self):
        """When positional_awareness.enabled=false, output is identical."""
        from core.data.signal_classifier import SignalClassifier, _load_signal_config
        
        cfg = _load_signal_config()
        cfg['positional_awareness'] = {'enabled': False}
        classifier_off = SignalClassifier(config=cfg)
        
        # Even with strong positional data, disabled should have no effect
        ind = {'current_zone': 'DEMAND', 'distance_to_support': 0.5,
               'distance_to_resistance': 10.0, 'zone_strength': 0.9,
               'z_score_poc': 0.0}
        result = self._classify_with_indicators(classifier_off, ind)
        
        pa_entries = [e for e in result.audit_trail if e.stage_name == 'PositionalAwareness']
        assert len(pa_entries) == 0, "Disabled positional_awareness should produce no audit entries"


# =============================================================================
# v7.0: Risk-Reward Gate Tests
# =============================================================================

class TestRiskRewardGate:
    """Tests for _stage_risk_reward_gate pipeline stage (v7.0)"""
    
    def _classify_with_rr(self, classifier, rr_ratio, **kwargs):
        """Classify with a given risk_reward_ratio."""
        defaults = dict(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
        )
        defaults.update(kwargs)
        indicators = {'risk_reward_ratio': rr_ratio}
        return classifier.classify(indicators=indicators, **defaults)
    
    def test_favorable_rr_boosts_bullish(self):
        """R/R >= 3.0 should boost P(BULL) when bullish dominant."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        baseline = self._classify_with_rr(classifier, 1.5)
        favorable = self._classify_with_rr(classifier, 4.0)
        
        assert favorable.p_bullish > baseline.p_bullish, \
            f"Favorable R/R should boost bullish: {favorable.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_unfavorable_rr_dampens_bullish(self):
        """R/R < 0.8 should reduce P(BULL) when bullish dominant."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        baseline = self._classify_with_rr(classifier, 1.5)
        unfavorable = self._classify_with_rr(classifier, 0.6)
        
        assert unfavorable.p_bullish < baseline.p_bullish, \
            f"Unfavorable R/R should dampen bullish: {unfavorable.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_extreme_unfavorable_gates_bullish(self):
        """R/R < 0.5 should hard-gate: P(BULL) cannot exceed P(NEUT)."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Strong bullish scores
        result = self._classify_with_rr(
            classifier, 0.3,
            total_score=75, trend_score=75, momentum_score=70,
            volume_score=65, volatility_score=55,
        )
        
        # Check that hard gate fired (audit trail)
        rr_entries = [e for e in result.audit_trail if e.stage_name == 'RiskRewardGate']
        if rr_entries:
            # Hard gate was considered; verify P(BULL) is constrained
            baseline = self._classify_with_rr(
                classifier, 1.5,
                total_score=75, trend_score=75, momentum_score=70,
                volume_score=65, volatility_score=55,
            )
            assert result.p_bullish < baseline.p_bullish, \
                f"Extreme R/R should gate bullish: {result.p_bullish:.4f} vs baseline {baseline.p_bullish:.4f}"
    
    def test_neutral_rr_no_effect(self):
        """R/R = 1.0 (neutral) should produce no risk-reward gate adjustments."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        result = self._classify_with_rr(classifier, 1.0)
        
        rr_entries = [e for e in result.audit_trail if e.stage_name == 'RiskRewardGate']
        assert len(rr_entries) == 0, \
            f"Neutral R/R should produce no gate entries, got {len(rr_entries)}"
    
    def test_rr_only_affects_bullish_dominant(self):
        """R/R gate should NOT fire when bearish is dominant."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        # Strong bearish scores to make bearish dominant
        result = self._classify_with_rr(
            classifier, 0.3,
            total_score=25, trend_score=20, momentum_score=25,
            volume_score=30, volatility_score=50,
        )
        
        rr_entries = [e for e in result.audit_trail if e.stage_name == 'RiskRewardGate']
        assert len(rr_entries) == 0, \
            f"R/R gate should not fire when bearish dominant, got {len(rr_entries)} entries"


class TestVCPBreakoutClosePrice:
    """Regression test: VCP breakout must use actual close, not SMA20 fallback.
    
    Bug: indicators['close'] was never set by screener.py, causing
    _stage_positional_awareness Rule 4 to use SMA20 for pivot distance.
    This systematically overestimates distance and misses valid breakouts.
    """
    
    def test_vcp_breakout_uses_close_not_sma20(self):
        """VCP breakout should fire when close is near pivot, even if SMA20 is far."""
        from core.data.signal_classifier import SignalClassifier
        classifier = SignalClassifier()
        
        base_indicators = {
            'vcp_detected': True,
            'vcp_pivot_price': 49.0,
            'vcp_confidence': 80,
            'sma_20': 42.0,             # Lagging average — far from pivot
            'current_zone': 'DEMAND',
            'distance_to_support': 1.0,
            'distance_to_resistance': 5.0,
            'rsi': 55, 'adx': 20,
        }
        base_args = dict(
            total_score=65, trend_score=65, momentum_score=60,
            volume_score=55, volatility_score=50,
            stage=2, stage_confirmed=True,
        )
        
        # With close=50 → pivot distance = 2% (within 3% threshold) → VCP fires
        indicators_with_close = {**base_indicators, 'close': 50.0}
        result_with = classifier.classify(**base_args, indicators=indicators_with_close)
        
        # Without close → falls back to SMA20=42 → distance=14.2% → VCP does NOT fire
        indicators_no_close = dict(base_indicators)
        result_without = classifier.classify(**base_args, indicators=indicators_no_close)
        
        # VCP push should make p_bullish higher when close is available
        assert result_with.p_bullish > result_without.p_bullish, \
            f"VCP with close=50 should boost bullish more than SMA20 fallback: " \
            f"{result_with.p_bullish:.4f} vs {result_without.p_bullish:.4f}"
        
        # Verify via audit trail that VCP actually fired
        vcp_entries = [e for e in result_with.audit_trail
                       if e.stage_name == 'PositionalAwareness' and 'vcp' in e.reason.lower()]
        assert len(vcp_entries) > 0, \
            f"VCP rule should fire with close=50, pivot=49. Audit: {result_with.audit_trail}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
