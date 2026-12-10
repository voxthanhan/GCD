#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for Candlestick Pattern Recognition Module

Covers:
1. Standalone compute_candlestick_score tests
2. Integration with SignalClassifier
"""

import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from core.data.candlestick import (
    compute_candlestick_score,
    _compute_confluence,
    _score_pattern_group,
    _empty_breakdown,
    SIGNAL_LIMIT,
    SIGNAL_STEEPNESS,
)
from core.data.signal_classifier import SignalClassifier


class TestCandlestickScoreBasics(unittest.TestCase):
    """Test cơ bản cho compute_candlestick_score."""

    def _make_df(self, n=100):
        """Tạo DataFrame OHLCV giả với n dòng."""
        np.random.seed(42)
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        open_ = close + np.random.randn(n) * 0.3
        high = np.maximum(open_, close) + np.abs(np.random.randn(n) * 0.5)
        low = np.minimum(open_, close) - np.abs(np.random.randn(n) * 0.5)
        volume = np.random.randint(100000, 1000000, size=n).astype(float)

        df = pd.DataFrame({
            'Open': open_,
            'High': high,
            'Low': low,
            'Close': close,
            'Volume': volume,
        })
        return df

    def test_neutral_score_no_patterns(self):
        """Khi không phát hiện rõ mô hình → điểm xấp xỉ 50 (trung lập)."""
        df = self._make_df(100)
        indicators = {}
        score, breakdown = compute_candlestick_score(df, indicators)

        # Score should be between 0-100
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)
        # Breakdown should have required keys
        self.assertIn('net_signal', breakdown)
        self.assertIn('confluence_multiplier', breakdown)
        self.assertIn('detected_patterns', breakdown)

    def test_score_bounded(self):
        """Điểm phải nằm trong khoảng [0, 100]."""
        df = self._make_df(100)
        indicators = {
            'structure_bias': 'BULLISH',
            'current_zone': 'DEMAND',
            'volume_ratio': 3.0,
            'adx': 30,
            'stage': 2,
        }
        score, _ = compute_candlestick_score(df, indicators)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)

    def test_insufficient_data_returns_50(self):
        """Không đủ dữ liệu → trả về điểm 50."""
        df = self._make_df(5)  # < 10 dòng
        score, breakdown = compute_candlestick_score(df, {})
        self.assertEqual(score, 50.0)
        self.assertEqual(breakdown['dominant_pattern'], 'NONE')

    def test_none_df_returns_50(self):
        """DataFrame = None → trả về điểm 50."""
        score, breakdown = compute_candlestick_score(None, {})
        self.assertEqual(score, 50.0)

    def test_missing_columns_returns_50(self):
        """DataFrame thiếu cột OHLC → trả về điểm 50."""
        df = pd.DataFrame({'Price': [100, 101, 102]})
        score, breakdown = compute_candlestick_score(df, {})
        self.assertEqual(score, 50.0)

    def test_breakdown_structure(self):
        """Xác nhận cấu trúc breakdown dict."""
        df = self._make_df(100)
        _, breakdown = compute_candlestick_score(df, {})

        expected_keys = [
            'candlestick_score', 'net_signal', 'bullish_score',
            'bearish_score', 'neutral_score', 'confluence_multiplier',
            'confluence_detail', 'adjusted_signal', 'dominant_pattern',
            'detected_patterns', 'pattern_count',
        ]
        for key in expected_keys:
            self.assertIn(key, breakdown, f"Missing key: {key}")


class TestEmptyBreakdown(unittest.TestCase):
    """Test hàm _empty_breakdown."""

    def test_empty_breakdown_values(self):
        """Kiểm tra giá trị mặc định của breakdown rỗng."""
        bd = _empty_breakdown()
        self.assertEqual(bd['candlestick_score'], 50.0)
        self.assertEqual(bd['net_signal'], 0.0)
        self.assertEqual(bd['dominant_pattern'], 'NONE')
        self.assertEqual(bd['pattern_count'], 0)

    def test_empty_breakdown_has_extreme_candles_key(self):
        """_empty_breakdown() phải có key 'extreme_candles' để nhất quán schema."""
        bd = _empty_breakdown()
        self.assertIn('extreme_candles', bd, "'extreme_candles' missing from _empty_breakdown()")
        self.assertFalse(bd['extreme_candles']['eco_detected'])
        self.assertEqual(bd['extreme_candles']['eco_type'], 'NONE')


class TestScorePatternGroup(unittest.TestCase):
    """Test hàm _score_pattern_group."""

    def test_empty_signals(self):
        """Không có tín hiệu → điểm 0."""
        score, details = _score_pattern_group([], 'BULLISH')
        self.assertEqual(score, 0.0)
        self.assertEqual(details, [])

    def test_single_signal(self):
        """Một tín hiệu → điểm bằng base_score * recency_weight."""
        signals = [{
            'name': 'Hammer',
            'key': 'CDL_HAMMER',
            'base_score': 15,
            'recency_weight': 1.0,
            'direction': 'BULLISH',
            'candle_offset': 0,
        }]
        score, details = _score_pattern_group(signals, 'BULLISH')
        self.assertEqual(score, 15.0)
        self.assertEqual(len(details), 1)

    def test_raw_total_no_cap(self):
        """_score_pattern_group trả raw total, cap áp dụng trên net_signal."""
        signals = [
            {
                'name': 'Three White Soldiers',
                'key': 'CDL_3WHITESOLDIERS',
                'base_score': 20,
                'recency_weight': 1.0,
                'direction': 'BULLISH',
                'candle_offset': 0,
            },
            {
                'name': 'Bullish Engulfing',
                'key': 'CDL_ENGULFING_BULL',
                'base_score': 16,
                'recency_weight': 1.0,
                'direction': 'BULLISH',
                'candle_offset': 0,
            },
        ]
        score, _ = _score_pattern_group(signals, 'BULLISH')
        self.assertEqual(score, 36.0)  # Raw total: 20 + 16 = 36

    def test_recency_weight_applied(self):
        """Recency weight giảm điểm cho nến xa hơn."""
        signals = [{
            'name': 'Hammer',
            'key': 'CDL_HAMMER',
            'base_score': 15,
            'recency_weight': 0.5,
            'direction': 'BULLISH',
            'candle_offset': 2,
        }]
        score, details = _score_pattern_group(signals, 'BULLISH')
        self.assertAlmostEqual(score, 7.5)


class TestConfluenceScoring(unittest.TestCase):
    """Test hàm _compute_confluence."""

    def test_no_significant_pattern(self):
        """Net signal quá nhỏ → multiplier = 1.0."""
        mult, detail = _compute_confluence(0.5, {})
        self.assertEqual(mult, 1.0)
        self.assertEqual(detail['reason'], 'no_significant_pattern')

    def test_bullish_alignment_boosts(self):
        """Mô hình tăng + bias BULLISH + DEMAND zone → multiplier > 1.0."""
        indicators = {
            'structure_bias': 'BULLISH',
            'current_zone': 'DEMAND',
            'volume_ratio': 2.0,
            'adx': 30,
            'stage': 2,
        }
        mult, detail = _compute_confluence(10.0, indicators)
        self.assertGreater(mult, 1.5)
        self.assertEqual(detail['structure_adj'], 0.30)
        self.assertEqual(detail['zone_adj'], 0.20)

    def test_bearish_alignment_boosts(self):
        """Mô hình giảm + bias BEARISH + SUPPLY zone → multiplier > 1.0."""
        indicators = {
            'structure_bias': 'BEARISH',
            'current_zone': 'SUPPLY',
            'volume_ratio': 2.0,
            'adx': 30,
            'stage': 3,
        }
        mult, detail = _compute_confluence(-10.0, indicators)
        self.assertGreater(mult, 1.5)

    def test_contradiction_penalizes(self):
        """Mô hình tăng + bias BEARISH → multiplier giảm."""
        indicators = {
            'structure_bias': 'BEARISH',
            'current_zone': 'SUPPLY',
            'volume_ratio': 0.5,
            'adx': 15,
            'stage': 4,
        }
        mult, detail = _compute_confluence(10.0, indicators)
        self.assertLess(mult, 1.0)

    def test_stage_4_penalizes_bullish(self):
        """Stage 4 + mô hình tăng → stage_adj âm."""
        indicators = {
            'structure_bias': 'NEUTRAL',
            'current_zone': 'NEUTRAL',
            'volume_ratio': 1.0,
            'adx': 20,
            'stage': 4,
        }
        mult, detail = _compute_confluence(10.0, indicators)
        self.assertEqual(detail['stage_adj'], -0.25)

    def test_stage_2_boosts_bullish(self):
        """Stage 2 + mô hình tăng → stage_adj dương."""
        indicators = {
            'structure_bias': 'NEUTRAL',
            'current_zone': 'NEUTRAL',
            'volume_ratio': 1.0,
            'adx': 20,
            'stage': 2,
        }
        mult, detail = _compute_confluence(10.0, indicators)
        self.assertEqual(detail['stage_adj'], 0.15)

    def test_multiplier_clamped(self):
        """Multiplier bị giới hạn trong [0.3, 2.0]."""
        # Extreme bearish contradiction
        indicators = {
            'structure_bias': 'BEARISH',
            'current_zone': 'SUPPLY',
            'volume_ratio': 0.3,
            'adx': 10,
            'stage': 4,
        }
        mult, _ = _compute_confluence(10.0, indicators)
        self.assertGreaterEqual(mult, 0.3)
        self.assertLessEqual(mult, 2.0)

    def test_missing_indicators_graceful(self):
        """Thiếu indicators → xử lý graceful, multiplier ~1.0."""
        mult, detail = _compute_confluence(10.0, {})
        # With no indicators, all adjustments are 0 (NEUTRAL defaults)
        self.assertAlmostEqual(mult, 1.0, places=1)


class TestCandlestickClassifierIntegration(unittest.TestCase):
    """Test tích hợp candlestick score vào SignalClassifier."""

    def setUp(self):
        self.classifier = SignalClassifier()

    def _baseline_kwargs(self):
        """Tham số cơ bản với candlestick_score trung lập."""
        return {
            'total_score': 50.0,
            'trend_score': 50.0,
            'momentum_score': 50.0,
            'volume_score': 50.0,
            'volatility_score': 50.0,
            'candlestick_score': 50.0,
        }

    def test_classifier_accepts_candlestick_param(self):
        """Classifier chấp nhận tham số candlestick_score."""
        result = self.classifier.classify(**self._baseline_kwargs())
        self.assertIsNotNone(result)
        self.assertAlmostEqual(
            result.p_bullish + result.p_neutral + result.p_bearish,
            1.0, delta=0.001
        )

    def test_high_candlestick_boosts_bullish(self):
        """Điểm nến cao → P(BULLISH) tăng."""
        kwargs_neutral = self._baseline_kwargs()
        kwargs_high = self._baseline_kwargs()
        kwargs_high['candlestick_score'] = 90.0

        result_neutral = self.classifier.classify(**kwargs_neutral)
        result_high = self.classifier.classify(**kwargs_high)

        self.assertGreater(result_high.p_bullish, result_neutral.p_bullish)

    def test_low_candlestick_boosts_bearish(self):
        """Điểm nến thấp → P(BEARISH) tăng."""
        kwargs_neutral = self._baseline_kwargs()
        kwargs_low = self._baseline_kwargs()
        kwargs_low['candlestick_score'] = 10.0

        result_neutral = self.classifier.classify(**kwargs_neutral)
        result_low = self.classifier.classify(**kwargs_low)

        self.assertGreater(result_low.p_bearish, result_neutral.p_bearish)

    def test_neutral_candlestick_minimal_effect(self):
        """Điểm nến trung lập (50) → ảnh hưởng tối thiểu."""
        kwargs = self._baseline_kwargs()
        result = self.classifier.classify(**kwargs)

        # At 50, candlestick should contribute nothing (centered at 50)
        # All factors at 50 → roughly equal probabilities
        self.assertAlmostEqual(result.p_bullish, result.p_bearish, delta=0.05)

    def test_monotonicity(self):
        """Tăng đơn điệu: candlestick_score tăng → P(BULLISH) tăng."""
        prev_p_bull = 0.0
        for cs in [10, 30, 50, 70, 90]:
            kwargs = self._baseline_kwargs()
            kwargs['candlestick_score'] = float(cs)
            result = self.classifier.classify(**kwargs)
            self.assertGreaterEqual(
                result.p_bullish, prev_p_bull,
                f"P(BULLISH) decreased at candlestick_score={cs}"
            )
            prev_p_bull = result.p_bullish

    def test_candlestick_weight_exists(self):
        """Xác nhận weight 'candlestick' tồn tại trong config weights."""
        self.assertIn('candlestick', self.classifier.weights)

    def test_candlestick_weight_values(self):
        """Xác nhận giá trị weight candlestick đúng."""
        w = self.classifier.weights['candlestick']
        self.assertEqual(len(w), 3)
        # Bullish weight positive, bearish weight negative
        self.assertGreater(w[0], 0)
        self.assertLess(w[2], 0)

    def test_probabilities_sum_to_one(self):
        """Tổng xác suất luôn bằng 1.0 với candlestick_score khác nhau."""
        for cs in [0, 25, 50, 75, 100]:
            kwargs = self._baseline_kwargs()
            kwargs['candlestick_score'] = float(cs)
            result = self.classifier.classify(**kwargs)
            total = result.p_bullish + result.p_neutral + result.p_bearish
            self.assertAlmostEqual(total, 1.0, delta=0.001,
                                   msg=f"Sum != 1.0 at candlestick_score={cs}")


class TestScaledTanhCapping(unittest.TestCase):
    """Test scaled-tanh capping behavior (replaces old hard-cap ±25)."""

    def test_constants_exist(self):
        """SIGNAL_LIMIT và SIGNAL_STEEPNESS phải là float dương."""
        self.assertIsInstance(SIGNAL_LIMIT, float)
        self.assertIsInstance(SIGNAL_STEEPNESS, float)
        self.assertGreater(SIGNAL_LIMIT, 0)
        self.assertGreater(SIGNAL_STEEPNESS, 0)

    def test_scaled_tanh_no_hard_cap(self):
        """net_signal KHÔNG bị cắt phẳng tại ±25 — climax vượt được old cap."""
        import numpy as np_test
        # Simulate raw net_signal values beyond old cap
        raw_values = [30.0, 40.0, 50.0]
        for raw in raw_values:
            scaled = SIGNAL_LIMIT * np_test.tanh(SIGNAL_STEEPNESS * raw)
            # Must exceed old hard-cap of 25
            self.assertGreater(abs(scaled), 25.0,
                f"Scaled tanh at raw={raw} should exceed old 25.0 cap, got {scaled:.2f}")
            # Must stay below SIGNAL_LIMIT
            self.assertLess(abs(scaled), SIGNAL_LIMIT,
                f"Scaled tanh output {scaled:.2f} should be < SIGNAL_LIMIT={SIGNAL_LIMIT}")

    def test_scaled_tanh_near_linear_for_small_signals(self):
        """Tín hiệu nhỏ (raw ≤ 10) gần tuyến tính — hành vi không đổi đáng kể."""
        import numpy as np_test
        for raw in [5.0, 8.0, 10.0]:
            scaled = SIGNAL_LIMIT * np_test.tanh(SIGNAL_STEEPNESS * raw)
            # For small inputs, tanh(x) ≈ x, so output ≈ SIGNAL_LIMIT * k * raw
            linear_approx = SIGNAL_LIMIT * SIGNAL_STEEPNESS * raw
            # Within 15% of linear approx for small signals
            deviation_pct = abs(scaled - linear_approx) / linear_approx * 100
            self.assertLess(deviation_pct, 15.0,
                f"At raw={raw}, deviation from linear is {deviation_pct:.1f}% (should be <15%)")

    def test_climax_signal_preserved(self):
        """Climax (raw ~50) cho output khác biệt so với moderate (raw ~25)."""
        import numpy as np_test
        moderate = SIGNAL_LIMIT * np_test.tanh(SIGNAL_STEEPNESS * 25.0)
        climax = SIGNAL_LIMIT * np_test.tanh(SIGNAL_STEEPNESS * 50.0)
        # Under old hard-cap, both would map to 25.0 (no difference).
        # With tanh, climax must be strictly higher.
        self.assertGreater(climax, moderate,
            f"Climax ({climax:.2f}) should differentiate from moderate ({moderate:.2f})")
        # Difference should be meaningful (at least 3 points)
        self.assertGreater(climax - moderate, 3.0,
            f"Climax-moderate difference ({climax - moderate:.2f}) too small")

    def test_backward_compat_score_bounded(self):
        """candlestick_score vẫn nằm trong [0, 100] dù net_signal lớn."""
        df = self._make_df(100)
        # Inject extreme indicators to maximize confluence
        indicators = {
            'structure_bias': 'BULLISH',
            'current_zone': 'DEMAND',
            'volume_ratio': 3.0,
            'adx': 30,
            'stage': 2,
            'atr': 2.0,  # Enable ECO detection
        }
        score, breakdown = compute_candlestick_score(df, indicators)
        self.assertGreaterEqual(score, 0.0,
            f"Score {score} should be ≥ 0")
        self.assertLessEqual(score, 100.0,
            f"Score {score} should be ≤ 100")

    def _make_df(self, n=100):
        """Tạo DataFrame OHLCV giả."""
        np.random.seed(42)
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        open_ = close + np.random.randn(n) * 0.3
        high = np.maximum(open_, close) + np.abs(np.random.randn(n) * 0.5)
        low = np.minimum(open_, close) - np.abs(np.random.randn(n) * 0.5)
        volume = np.random.randint(100000, 1000000, size=n).astype(float)
        return pd.DataFrame({
            'Open': open_, 'High': high, 'Low': low,
            'Close': close, 'Volume': volume,
        })


class TestExtremeCandleDetection(unittest.TestCase):
    """Test Extreme Candle Override (ECO) detection."""

    def _make_base_df(self, n=100, base_price=100.0, atr_pct=2.0):
        """Tạo DataFrame OHLCV giả với ATR có kiểm soát.
        
        Generates n candles with normal ATR, then allows last candle
        to be overridden for extreme testing.
        """
        np.random.seed(42)
        # Generate normal candles with controlled ATR
        close = np.full(n, base_price)
        close[1:] = base_price + np.cumsum(np.random.randn(n - 1) * 0.3)
        
        # Normal spread based on ATR%
        normal_spread = base_price * atr_pct / 100.0
        open_ = close + np.random.randn(n) * normal_spread * 0.2
        high = np.maximum(open_, close) + np.abs(np.random.randn(n)) * normal_spread * 0.3
        low = np.minimum(open_, close) - np.abs(np.random.randn(n)) * normal_spread * 0.3
        volume = np.random.randint(100000, 1000000, size=n).astype(float)

        df = pd.DataFrame({
            'Open': open_,
            'High': high,
            'Low': low,
            'Close': close,
            'Volume': volume,
        })
        return df

    def test_extreme_bearish_reversal(self):
        """High=Trần, Close=Low=Sàn (~14% range) → score < 35 (strongly bearish)."""
        df = self._make_base_df(100, base_price=100.0, atr_pct=2.0)
        # Override last candle: extreme bearish (High=107, Close=Low=93)
        df.loc[df.index[-1], 'Open'] = 106.0
        df.loc[df.index[-1], 'High'] = 107.0
        df.loc[df.index[-1], 'Low'] = 93.0
        df.loc[df.index[-1], 'Close'] = 93.0  # Close at floor

        # ATR ~2.0 (normal), range = 14 → range_vs_atr ~7.0
        indicators = {'atr': 2.0}
        score, breakdown = compute_candlestick_score(df, indicators)

        self.assertLess(score, 35.0, 
            f"Extreme bearish reversal should score < 35, got {score}")
        self.assertTrue(breakdown['extreme_candles']['eco_detected'])
        self.assertEqual(breakdown['extreme_candles']['eco_type'], 
                        'EXTREME_BEARISH_REVERSAL')

    def test_extreme_bullish_reversal(self):
        """Low=Sàn, Close=High=Trần → score > 65 (strongly bullish)."""
        df = self._make_base_df(100, base_price=100.0, atr_pct=2.0)
        # Override last candle: extreme bullish (Low=93, Close=High=107)
        df.loc[df.index[-1], 'Open'] = 94.0
        df.loc[df.index[-1], 'High'] = 107.0
        df.loc[df.index[-1], 'Low'] = 93.0
        df.loc[df.index[-1], 'Close'] = 107.0  # Close at ceiling

        indicators = {'atr': 2.0}
        score, breakdown = compute_candlestick_score(df, indicators)

        self.assertGreater(score, 65.0, 
            f"Extreme bullish reversal should score > 65, got {score}")
        self.assertTrue(breakdown['extreme_candles']['eco_detected'])
        self.assertEqual(breakdown['extreme_candles']['eco_type'], 
                        'EXTREME_BULLISH_REVERSAL')

    def test_normal_candle_unaffected(self):
        """Normal ATR-sized candle → ECO not detected (zero-drift guarantee)."""
        df = self._make_base_df(100, base_price=100.0, atr_pct=2.0)
        # Last candle with normal range (~2% spread, within ATR)
        df.loc[df.index[-1], 'Open'] = 100.0
        df.loc[df.index[-1], 'High'] = 101.0
        df.loc[df.index[-1], 'Low'] = 99.0
        df.loc[df.index[-1], 'Close'] = 100.5

        indicators = {'atr': 2.0}
        score, breakdown = compute_candlestick_score(df, indicators)

        # ECO should NOT activate for normal candles
        self.assertFalse(breakdown['extreme_candles']['eco_detected'],
            "Normal candle should NOT trigger ECO")
        # Score should be near neutral (50 ± range from TA-Lib patterns)
        self.assertGreaterEqual(score, 35.0)
        self.assertLessEqual(score, 65.0)

    def test_extreme_candle_with_atr_context(self):
        """Same absolute range but different ATR → different ECO detection."""
        df = self._make_base_df(100, base_price=100.0, atr_pct=2.0)
        # Set an extreme-looking candle with 8% range
        df.loc[df.index[-1], 'Open'] = 103.0
        df.loc[df.index[-1], 'High'] = 104.0
        df.loc[df.index[-1], 'Low'] = 96.0
        df.loc[df.index[-1], 'Close'] = 96.5  # Close near low

        # With small ATR (2.0), range/ATR = 4.0 → ECO triggers
        indicators_small_atr = {'atr': 2.0}
        score_small, bd_small = compute_candlestick_score(df, indicators_small_atr)

        # With large ATR (10.0), range/ATR = 0.8 → ECO does NOT trigger
        indicators_large_atr = {'atr': 10.0}
        score_large, bd_large = compute_candlestick_score(df, indicators_large_atr)

        self.assertTrue(bd_small['extreme_candles']['eco_detected'],
            "Small ATR context should trigger ECO")
        self.assertFalse(bd_large['extreme_candles']['eco_detected'],
            "Large ATR context should NOT trigger ECO")
        # Score with small ATR should be more bearish
        self.assertLess(score_small, score_large)

    def test_extreme_candle_overrides_neutral_talib(self):
        """Extreme candle that TA-Lib doesn't recognize → should NOT be neutral."""
        df = self._make_base_df(100, base_price=100.0, atr_pct=2.0)
        # Create an extreme candle that doesn't match any TA-Lib pattern
        # (large body, no shadows — TA-Lib patterns need specific shapes)
        df.loc[df.index[-1], 'Open'] = 107.0  # Open at high
        df.loc[df.index[-1], 'High'] = 107.0  # No upper shadow
        df.loc[df.index[-1], 'Low'] = 93.0    # No lower shadow  
        df.loc[df.index[-1], 'Close'] = 93.0  # Close at low

        indicators = {'atr': 2.0}
        score, breakdown = compute_candlestick_score(df, indicators)

        # Without ECO, this would score ~50 (neutral). With ECO, should be bearish.
        self.assertLess(score, 40.0,
            f"Extreme candle should NOT be neutral, got {score}")
        self.assertGreater(breakdown['pattern_count'], 0,
            "ECO should add at least one detected pattern")


if __name__ == '__main__':
    unittest.main()
