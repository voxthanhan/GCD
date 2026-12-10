#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for Fibonacci Retracement & Extension Module

Coverage:
1. Retracement level computation (uptrend/downtrend)
2. Extension level computation (uptrend/downtrend)
3. Major swing pair selection (lookback, filtering, edge cases)
4. Zone classification (GOLDEN_ZONE, DEEP_RETRACE, SHALLOW, EXTENSION, BETWEEN)
5. Nearest fibonacci level detection
6. Support/resistance identification
7. Confluence scoring (MA overlap, POC overlap, etc.)
8. Main entry point (calculate_fibonacci_levels)
9. Edge cases (no swings, single swing, flat price, tiny range)
10. Pipeline integration (signal_classifier stage, score_functions)
"""

import pytest
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.data.fibonacci import (
    calculate_fibonacci_levels,
    FibonacciResult,
    fib_result_to_dict,
    _empty_fib_dict,
    _select_major_swing_pair,
    _compute_retracement_levels,
    _compute_extension_levels,
    _classify_fib_zone,
    _find_nearest_fib,
    _find_fib_support_resistance,
    _calculate_confluence,
    RETRACEMENT_LEVELS,
    EXTENSION_LEVELS,
)
from core.data.market_structure import SwingPoint


# =============================================================================
# HELPERS
# =============================================================================

def _make_swing_high(price, index, volume=300000):
    return SwingPoint(price=price, index=index, type='HIGH', volume=volume)

def _make_swing_low(price, index, volume=200000):
    return SwingPoint(price=price, index=index, type='LOW', volume=volume)

def _make_df(n=100, base=100.0):
    """Create synthetic OHLCV DataFrame."""
    dates = pd.date_range('2025-01-01', periods=n, freq='B')
    np.random.seed(42)
    close = base + np.cumsum(np.random.randn(n) * 0.3)
    return pd.DataFrame({
        'Open': close - 0.2,
        'High': close + 0.8,
        'Low': close - 0.8,
        'Close': close,
        'Volume': np.random.randint(100000, 500000, n),
    }, index=dates)


# =============================================================================
# TEST: CONSTANTS
# =============================================================================

class TestFibonacciConstants:
    """Verify mathematical constants are correct and immutable."""

    def test_retracement_levels_values(self):
        assert RETRACEMENT_LEVELS == {
            'fib_236': 0.236,
            'fib_382': 0.382,
            'fib_500': 0.500,
            'fib_618': 0.618,
            'fib_786': 0.786,
        }

    def test_extension_levels_values(self):
        assert EXTENSION_LEVELS == {
            'fib_ext_100': 1.000,
            'fib_ext_127': 1.272,
            'fib_ext_162': 1.618,
        }

    def test_golden_ratio_present(self):
        """0.618 (golden ratio) must be in retracement levels."""
        assert 'fib_618' in RETRACEMENT_LEVELS
        assert RETRACEMENT_LEVELS['fib_618'] == 0.618


# =============================================================================
# TEST: RETRACEMENT LEVEL COMPUTATION
# =============================================================================

class TestRetracementLevels:
    """Test _compute_retracement_levels for both uptrend and downtrend."""

    def test_uptrend_retracement(self):
        """
        UPTREND: level = swing_high - ratio * range
        Swing: High=120, Low=100, Range=20
        fib_382 = 120 - 0.382 * 20 = 112.36
        fib_500 = 120 - 0.500 * 20 = 110.00
        fib_618 = 120 - 0.618 * 20 = 107.64
        """
        levels = _compute_retracement_levels(120.0, 100.0, 'UPTREND')
        assert levels['fib_236'] == pytest.approx(120 - 0.236 * 20, abs=0.01)
        assert levels['fib_382'] == pytest.approx(112.36, abs=0.01)
        assert levels['fib_500'] == pytest.approx(110.00, abs=0.01)
        assert levels['fib_618'] == pytest.approx(107.64, abs=0.01)
        assert levels['fib_786'] == pytest.approx(120 - 0.786 * 20, abs=0.01)

    def test_downtrend_retracement(self):
        """
        DOWNTREND: level = swing_low + ratio * range
        Swing: High=120, Low=100, Range=20
        fib_382 = 100 + 0.382 * 20 = 107.64
        fib_618 = 100 + 0.618 * 20 = 112.36
        """
        levels = _compute_retracement_levels(120.0, 100.0, 'DOWNTREND')
        assert levels['fib_382'] == pytest.approx(107.64, abs=0.01)
        assert levels['fib_500'] == pytest.approx(110.00, abs=0.01)
        assert levels['fib_618'] == pytest.approx(112.36, abs=0.01)

    def test_uptrend_downtrend_symmetry(self):
        """fib_382 uptrend == fib_618 downtrend (mirror property)."""
        up = _compute_retracement_levels(120.0, 100.0, 'UPTREND')
        down = _compute_retracement_levels(120.0, 100.0, 'DOWNTREND')
        assert up['fib_382'] == pytest.approx(down['fib_618'], abs=0.01)
        assert up['fib_618'] == pytest.approx(down['fib_382'], abs=0.01)

    def test_all_levels_between_extremes(self):
        """All retracement levels must be between swing_low and swing_high."""
        levels = _compute_retracement_levels(150.0, 100.0, 'UPTREND')
        for name, price in levels.items():
            assert 100.0 <= price <= 150.0, f"{name}={price} outside range [100, 150]"

    def test_small_range(self):
        """Even with tiny range (1 point), levels should compute correctly."""
        levels = _compute_retracement_levels(101.0, 100.0, 'UPTREND')
        assert levels['fib_500'] == pytest.approx(100.5, abs=0.01)


# =============================================================================
# TEST: EXTENSION LEVEL COMPUTATION
# =============================================================================

class TestExtensionLevels:
    """Test _compute_extension_levels for both directions."""

    def test_uptrend_extension(self):
        """
        UPTREND: level = swing_low + ratio * range
        Swing: High=120, Low=100, Range=20
        fib_ext_100 = 100 + 1.0 * 20 = 120.0
        fib_ext_127 = 100 + 1.272 * 20 = 125.44
        fib_ext_162 = 100 + 1.618 * 20 = 132.36
        """
        levels = _compute_extension_levels(120.0, 100.0, 'UPTREND')
        assert levels['fib_ext_100'] == pytest.approx(120.0, abs=0.01)
        assert levels['fib_ext_127'] == pytest.approx(125.44, abs=0.01)
        assert levels['fib_ext_162'] == pytest.approx(132.36, abs=0.01)

    def test_downtrend_extension(self):
        """
        DOWNTREND: level = swing_high - ratio * range
        fib_ext_100 = 120 - 1.0 * 20 = 100.0
        fib_ext_162 = 120 - 1.618 * 20 = 87.64
        """
        levels = _compute_extension_levels(120.0, 100.0, 'DOWNTREND')
        assert levels['fib_ext_100'] == pytest.approx(100.0, abs=0.01)
        assert levels['fib_ext_162'] == pytest.approx(87.64, abs=0.01)

    def test_uptrend_extensions_above_swing_high(self):
        """Extensions 127% and 162% should be ABOVE swing_high in uptrend."""
        levels = _compute_extension_levels(120.0, 100.0, 'UPTREND')
        assert levels['fib_ext_127'] > 120.0
        assert levels['fib_ext_162'] > 120.0

    def test_downtrend_extensions_below_swing_low(self):
        """Extensions 127% and 162% should be BELOW swing_low in downtrend."""
        levels = _compute_extension_levels(120.0, 100.0, 'DOWNTREND')
        assert levels['fib_ext_127'] < 100.0
        assert levels['fib_ext_162'] < 100.0


# =============================================================================
# TEST: SWING PAIR SELECTION
# =============================================================================

class TestSwingPairSelection:
    """Test _select_major_swing_pair logic."""

    def test_selects_highest_high_lowest_low(self):
        """Should pick highest high + lowest low in lookback."""
        highs = [
            _make_swing_high(110, 70),
            _make_swing_high(120, 80),  # Highest
            _make_swing_high(115, 90),
        ]
        lows = [
            _make_swing_low(95, 75),   # Lowest
            _make_swing_low(100, 85),
            _make_swing_low(98, 92),
        ]
        result = _select_major_swing_pair(highs, lows, lookback=50, total_bars=100)
        assert result is not None
        high_price, low_price, high_idx, low_idx = result
        assert high_price == 120.0
        assert low_price == 95.0

    def test_filters_by_lookback(self):
        """Swing points outside lookback window should be excluded."""
        highs = [
            _make_swing_high(150, 10),   # OLD — outside lookback
            _make_swing_high(110, 85),   # Within lookback
        ]
        lows = [
            _make_swing_low(80, 5),     # OLD — outside lookback
            _make_swing_low(100, 80),   # Within lookback
        ]
        result = _select_major_swing_pair(highs, lows, lookback=30, total_bars=100)
        assert result is not None
        high_price, low_price, _, _ = result
        assert high_price == 110.0
        assert low_price == 100.0

    def test_returns_none_no_swings(self):
        result = _select_major_swing_pair([], [], lookback=50, total_bars=100)
        assert result is None

    def test_returns_none_empty_highs(self):
        lows = [_make_swing_low(100, 50)]
        result = _select_major_swing_pair([], lows, lookback=50, total_bars=100)
        assert result is None

    def test_returns_none_empty_lows(self):
        highs = [_make_swing_high(110, 50)]
        result = _select_major_swing_pair(highs, [], lookback=50, total_bars=100)
        assert result is None

    def test_returns_none_inverted_swings(self):
        """High <= Low should return None."""
        highs = [_make_swing_high(100, 50)]
        lows = [_make_swing_low(105, 55)]  # Low is higher than High
        result = _select_major_swing_pair(highs, lows, lookback=50, total_bars=100)
        assert result is None

    def test_returns_none_tiny_range(self):
        """Range < 1% of price should be rejected as noise."""
        highs = [_make_swing_high(100.5, 50)]
        lows = [_make_swing_low(100.0, 55)]  # Only 0.5% range
        result = _select_major_swing_pair(highs, lows, lookback=50, total_bars=100)
        assert result is None

    def test_returns_none_all_swings_outside_lookback(self):
        """All swings too old → None."""
        highs = [_make_swing_high(120, 5)]
        lows = [_make_swing_low(100, 10)]
        result = _select_major_swing_pair(highs, lows, lookback=20, total_bars=100)
        assert result is None

    def test_temporal_contiguity_filter(self):
        """Swings far apart should be replaced by closer temporally-valid pair."""
        # Best by price: high=150 at bar 55, low=80 at bar 95 → gap=40 > 35 (70% of 50)
        # Fallback: high=130 at bar 85, low=90 at bar 80 → gap=5, range=44.4%
        highs = [
            _make_swing_high(150, 55),   # Best price, but far from best low
            _make_swing_high(130, 85),   # Good price, close to a low
            _make_swing_high(110, 90),
        ]
        lows = [
            _make_swing_low(80, 95),     # Best price, but far from best high
            _make_swing_low(90, 80),     # Good price, close to a high
            _make_swing_low(95, 88),
        ]
        result = _select_major_swing_pair(highs, lows, lookback=50, total_bars=100)
        assert result is not None
        high_price, low_price, _, _ = result
        # Should pick the temporally-valid pair (130, 80) or (130, 90)
        assert high_price != 150 or low_price != 80, \
            "Should not pick temporally distant pair"

    def test_temporal_contiguity_close_swings_unaffected(self):
        """Swings within temporal threshold should be unaffected."""
        highs = [_make_swing_high(120, 80)]
        lows = [_make_swing_low(100, 70)]
        result = _select_major_swing_pair(highs, lows, lookback=50, total_bars=100)
        assert result is not None
        assert result[0] == 120.0
        assert result[1] == 100.0


# =============================================================================
# TEST: ZONE CLASSIFICATION
# =============================================================================

class TestZoneClassification:
    """Test _classify_fib_zone for all zone types."""

    def setup_method(self):
        """
        Setup standard uptrend fibonacci levels.
        Swing: High=120, Low=100, Range=20
        fib_236 = 115.28
        fib_382 = 112.36
        fib_618 = 107.64
        fib_786 = 104.28
        """
        self.levels = _compute_retracement_levels(120.0, 100.0, 'UPTREND')

    def test_golden_zone_uptrend(self):
        """Price in 38.2%-61.8% retracement = GOLDEN_ZONE."""
        # Price at 110 is between fib_382(112.36) and fib_618(107.64)
        zone = _classify_fib_zone(110.0, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'GOLDEN_ZONE'

    def test_golden_zone_boundary_382(self):
        """Price exactly at fib_382 should be GOLDEN_ZONE."""
        zone = _classify_fib_zone(112.36, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'GOLDEN_ZONE'

    def test_golden_zone_boundary_618(self):
        """Price exactly at fib_618 should be GOLDEN_ZONE."""
        zone = _classify_fib_zone(107.64, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'GOLDEN_ZONE'

    def test_shallow_uptrend(self):
        """Price above fib_236 (near high) = SHALLOW."""
        # fib_236 = 115.28, price at 116 > 115.28
        zone = _classify_fib_zone(116.0, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'SHALLOW'

    def test_deep_retrace_uptrend(self):
        """Price between fib_618 and fib_786 = DEEP_RETRACE."""
        # fib_618 = 107.64, fib_786 = 104.28, price at 106
        zone = _classify_fib_zone(106.0, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'DEEP_RETRACE'

    def test_extension_above_high(self):
        """Price above swing_high = EXTENSION."""
        zone = _classify_fib_zone(125.0, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'EXTENSION'

    def test_breakdown_below_low_uptrend(self):
        """Price below swing_low in UPTREND = BREAKDOWN (structural failure)."""
        zone = _classify_fib_zone(95.0, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'BREAKDOWN'

    def test_between_zone_uptrend(self):
        """Price between fib_236 and fib_382 = BETWEEN."""
        # fib_236 = 115.28, fib_382 = 112.36, price at 114
        zone = _classify_fib_zone(114.0, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'BETWEEN'

    def test_downtrend_golden_zone(self):
        """Downtrend golden zone works symmetrically."""
        levels = _compute_retracement_levels(120.0, 100.0, 'DOWNTREND')
        # Downtrend fib_382 = 107.64, fib_618 = 112.36
        zone = _classify_fib_zone(110.0, levels, 120.0, 100.0, 'DOWNTREND')
        assert zone == 'GOLDEN_ZONE'

    def test_neutral_direction(self):
        """Unknown direction returns NEUTRAL."""
        zone = _classify_fib_zone(110.0, self.levels, 120.0, 100.0, 'UNKNOWN')
        assert zone == 'NEUTRAL'

    def test_breakdown_above_high_downtrend(self):
        """Price above swing_high in DOWNTREND = BREAKDOWN (reversal)."""
        levels = _compute_retracement_levels(120.0, 100.0, 'DOWNTREND')
        zone = _classify_fib_zone(125.0, levels, 120.0, 100.0, 'DOWNTREND')
        assert zone == 'BREAKDOWN'

    def test_extension_below_low_downtrend(self):
        """Price below swing_low in DOWNTREND = EXTENSION (trend continues)."""
        levels = _compute_retracement_levels(120.0, 100.0, 'DOWNTREND')
        zone = _classify_fib_zone(95.0, levels, 120.0, 100.0, 'DOWNTREND')
        assert zone == 'EXTENSION'

    def test_extension_above_high_uptrend_unchanged(self):
        """Price above swing_high in UPTREND = EXTENSION (unchanged behavior)."""
        zone = _classify_fib_zone(125.0, self.levels, 120.0, 100.0, 'UPTREND')
        assert zone == 'EXTENSION'


# =============================================================================
# TEST: NEAREST FIBONACCI LEVEL
# =============================================================================

class TestNearestFib:
    """Test _find_nearest_fib for accuracy."""

    def test_finds_closest_level(self):
        levels = {'fib_382': 112.0, 'fib_500': 110.0, 'fib_618': 108.0}
        price, name, dist = _find_nearest_fib(111.5, levels)
        assert name == 'fib_382'
        assert price == 112.0
        assert dist == pytest.approx(0.449, abs=0.01)

    def test_exact_match(self):
        levels = {'fib_500': 110.0, 'fib_618': 108.0}
        _, name, dist = _find_nearest_fib(110.0, levels)
        assert name == 'fib_500'
        assert dist == pytest.approx(0.0, abs=0.001)

    def test_empty_levels(self):
        price, name, dist = _find_nearest_fib(100.0, {})
        assert price == 0.0
        assert name == ''
        assert dist == 0.0

    def test_zero_current_price(self):
        price, name, dist = _find_nearest_fib(0.0, {'fib_500': 110.0})
        assert price == 0.0

    def test_negative_levels_ignored(self):
        levels = {'fib_neg': -10.0, 'fib_500': 100.0}
        price, name, _ = _find_nearest_fib(99.0, levels)
        assert name == 'fib_500'


# =============================================================================
# TEST: SUPPORT / RESISTANCE
# =============================================================================

class TestFibSupportResistance:
    """Test _find_fib_support_resistance."""

    def test_basic_support_resistance(self):
        levels = {
            'fib_786': 104.0,
            'fib_618': 108.0,
            'fib_500': 110.0,
            'fib_382': 112.0,
            'fib_236': 115.0,
        }
        support, resistance = _find_fib_support_resistance(111.0, levels)
        assert support == 110.0    # fib_500 is closest below
        assert resistance == 112.0  # fib_382 is closest above

    def test_price_below_all_levels(self):
        levels = {'a': 110.0, 'b': 120.0}
        support, resistance = _find_fib_support_resistance(100.0, levels)
        assert support == 0.0       # No level below
        assert resistance == 110.0  # Closest above

    def test_price_above_all_levels(self):
        levels = {'a': 100.0, 'b': 110.0}
        support, resistance = _find_fib_support_resistance(120.0, levels)
        assert support == 110.0    # Closest below
        assert resistance == 0.0   # No level above

    def test_empty_levels(self):
        support, resistance = _find_fib_support_resistance(100.0, {})
        assert support == 0.0
        assert resistance == 0.0


# =============================================================================
# TEST: CONFLUENCE SCORING
# =============================================================================

class TestConfluence:
    """Test _calculate_confluence scoring logic."""

    def test_no_indicators(self):
        score = _calculate_confluence({'fib_500': 100.0}, None)
        assert score == 0.0

    def test_no_levels(self):
        score = _calculate_confluence({}, {'sma_20': 100.0})
        assert score == 0.0

    def test_sma_overlap(self):
        """MA overlapping with a fib level should score 15 points per MA."""
        levels = {'fib_500': 100.0}
        indicators = {'sma_20': 100.5}  # Within 1.5% of 100
        score = _calculate_confluence(levels, indicators)
        assert score >= 15.0

    def test_poc_overlap(self):
        """POC overlap scores 20 points."""
        levels = {'fib_618': 108.0}
        indicators = {'poc': 107.5}  # Within 1.5%
        score = _calculate_confluence(levels, indicators)
        assert score >= 20.0

    def test_multiple_confluences(self):
        """Multiple overlaps accumulate points."""
        levels = {'fib_500': 100.0, 'fib_618': 108.0}
        indicators = {
            'sma_20': 100.2,   # Overlaps fib_500 → +15
            'sma_50': 99.5,    # Overlaps fib_500 → +15
            'poc': 107.8,      # Overlaps fib_618 → +20
        }
        score = _calculate_confluence(levels, indicators)
        assert score >= 50.0

    def test_no_overlap(self):
        """No overlap → 0 score."""
        levels = {'fib_500': 100.0}
        indicators = {'sma_20': 120.0, 'sma_50': 130.0, 'poc': 80.0}
        score = _calculate_confluence(levels, indicators)
        assert score == 0.0

    def test_score_capped_at_100(self):
        """Confluence score must not exceed 100."""
        levels = {'a': 100.0}
        indicators = {
            'sma_20': 100, 'sma_50': 100, 'sma_200': 100,
            'poc': 100, 'nearest_support': 100, 'vah': 100, 'val': 100,
        }
        score = _calculate_confluence(levels, indicators)
        assert score <= 100.0


# =============================================================================
# TEST: MAIN ENTRY POINT (calculate_fibonacci_levels)
# =============================================================================

class TestCalculateFibonacciLevels:
    """Test the main calculate_fibonacci_levels function."""

    def setup_method(self):
        self.df = _make_df(100)

    def test_basic_uptrend(self):
        """High after Low → UPTREND direction."""
        highs = [_make_swing_high(120, 80)]
        lows = [_make_swing_low(100, 60)]
        result = calculate_fibonacci_levels(
            self.df, highs, lows, current_price=112.0, lookback=80
        )
        assert result['fib_direction'] == 'UPTREND'
        assert result['fib_swing_high'] == 120.0
        assert result['fib_swing_low'] == 100.0
        assert result['fib_swing_range'] == 20.0
        assert result['fib_500'] == pytest.approx(110.0, abs=0.01)

    def test_basic_downtrend(self):
        """Low after High → DOWNTREND direction."""
        highs = [_make_swing_high(120, 60)]
        lows = [_make_swing_low(100, 80)]
        result = calculate_fibonacci_levels(
            self.df, highs, lows, current_price=108.0, lookback=80
        )
        assert result['fib_direction'] == 'DOWNTREND'

    def test_returns_19_keys(self):
        """Output dict must have exactly 19 keys."""
        highs = [_make_swing_high(120, 80)]
        lows = [_make_swing_low(100, 60)]
        result = calculate_fibonacci_levels(
            self.df, highs, lows, current_price=110.0, lookback=80
        )
        assert len(result) == 19

    def test_all_keys_present(self):
        """Check all expected keys are in output."""
        highs = [_make_swing_high(120, 80)]
        lows = [_make_swing_low(100, 60)]
        result = calculate_fibonacci_levels(
            self.df, highs, lows, current_price=110.0, lookback=80
        )
        expected_keys = {
            'fib_direction', 'fib_swing_high', 'fib_swing_low', 'fib_swing_range',
            'fib_236', 'fib_382', 'fib_500', 'fib_618', 'fib_786',
            'fib_ext_100', 'fib_ext_127', 'fib_ext_162',
            'fib_nearest_level', 'fib_nearest_name', 'fib_distance_to_nearest_pct',
            'fib_zone', 'fib_support', 'fib_resistance', 'fib_confluence_score',
        }
        assert set(result.keys()) == expected_keys

    def test_values_are_rounded(self):
        """All float values should be rounded to 2-3 decimal places."""
        highs = [_make_swing_high(123.456, 80)]
        lows = [_make_swing_low(98.765, 60)]
        result = calculate_fibonacci_levels(
            self.df, highs, lows, current_price=110.0, lookback=80
        )
        for key, val in result.items():
            if isinstance(val, float):
                # Check no more than 3 decimal places
                assert val == round(val, 3), f"{key}={val} not rounded"

    def test_confluence_with_indicators(self):
        """Confluence should be > 0 when MAs overlap fib levels."""
        highs = [_make_swing_high(120, 80)]
        lows = [_make_swing_low(100, 60)]
        # fib_500 = 110.0 in uptrend
        result = calculate_fibonacci_levels(
            self.df, highs, lows, current_price=112.0,
            indicators={'sma_20': 110.2, 'sma_50': 107.5},
            lookback=80,
        )
        assert result['fib_confluence_score'] > 0


# =============================================================================
# TEST: EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def setup_method(self):
        self.df = _make_df(100)

    def test_no_swing_highs(self):
        """Empty swing_highs → NEUTRAL."""
        result = calculate_fibonacci_levels(
            self.df, [], [_make_swing_low(100, 50)], current_price=105.0
        )
        assert result['fib_zone'] == 'NEUTRAL'
        assert result['fib_swing_high'] == 0.0

    def test_no_swing_lows(self):
        """Empty swing_lows → NEUTRAL."""
        result = calculate_fibonacci_levels(
            self.df, [_make_swing_high(110, 50)], [], current_price=105.0
        )
        assert result['fib_zone'] == 'NEUTRAL'

    def test_zero_current_price(self):
        """current_price=0 → empty result."""
        result = calculate_fibonacci_levels(
            self.df, [_make_swing_high(110, 50)], [_make_swing_low(100, 50)],
            current_price=0.0
        )
        assert result['fib_zone'] == 'NEUTRAL'

    def test_negative_current_price(self):
        """Negative price → empty result."""
        result = calculate_fibonacci_levels(
            self.df, [_make_swing_high(110, 50)], [_make_swing_low(100, 50)],
            current_price=-10.0
        )
        assert result['fib_zone'] == 'NEUTRAL'

    def test_none_df(self):
        """None DataFrame → empty result."""
        result = calculate_fibonacci_levels(
            None, [_make_swing_high(110, 80)], [_make_swing_low(100, 60)],
            current_price=105.0
        )
        # total_bars=0, min_index=0, all swings pass filter
        # Should still work since swings have valid price
        assert result is not None

    def test_empty_fib_dict_structure(self):
        """_empty_fib_dict should have all 19 keys with zero/neutral defaults."""
        empty = _empty_fib_dict()
        assert len(empty) == 19
        assert empty['fib_direction'] == 'NEUTRAL'
        assert empty['fib_zone'] == 'NEUTRAL'
        assert empty['fib_swing_high'] == 0.0
        assert empty['fib_confluence_score'] == 0.0

    def test_same_index_swings(self):
        """Both swings at same index → uses price midpoint for direction."""
        highs = [_make_swing_high(115, 70)]
        lows = [_make_swing_low(100, 70)]
        result = calculate_fibonacci_levels(
            self.df, highs, lows, current_price=110.0, lookback=80
        )
        # current_price(110) >= midpoint(107.5) → UPTREND
        assert result['fib_direction'] == 'UPTREND'

    def test_many_swing_points(self):
        """Many swings → should still pick highest/lowest correctly."""
        highs = [_make_swing_high(p, i*5+50) for i, p in enumerate([105, 110, 108, 115, 112])]
        lows = [_make_swing_low(p, i*5+52) for i, p in enumerate([98, 95, 97, 93, 96])]
        result = calculate_fibonacci_levels(
            self.df, highs, lows, current_price=108.0, lookback=80
        )
        assert result['fib_swing_high'] == 115.0  # Highest
        assert result['fib_swing_low'] == 93.0    # Lowest


# =============================================================================
# TEST: FibonacciResult DATACLASS & SERIALIZATION
# =============================================================================

class TestFibonacciResultSerialization:
    """Test FibonacciResult dataclass and fib_result_to_dict."""

    def test_dataclass_fields(self):
        result = FibonacciResult(
            direction='UPTREND', swing_high=120, swing_low=100, swing_range=20
        )
        assert result.direction == 'UPTREND'
        assert result.fib_zone == 'NEUTRAL'  # default
        assert result.confluence_score == 0.0  # default

    def test_to_dict_keys(self):
        result = FibonacciResult(
            direction='UPTREND', swing_high=120, swing_low=100, swing_range=20,
            fib_236=115.0, fib_382=112.0, fib_500=110.0, fib_618=108.0, fib_786=104.0,
        )
        d = fib_result_to_dict(result)
        assert d['fib_direction'] == 'UPTREND'
        assert d['fib_swing_high'] == 120
        assert d['fib_382'] == 112.0

    def test_to_dict_compatible_with_indicators_update(self):
        """Dict should be safe to merge into indicators dict."""
        result = FibonacciResult(
            direction='DOWNTREND', swing_high=120, swing_low=100, swing_range=20
        )
        d = fib_result_to_dict(result)
        indicators = {'rsi': 55, 'adx': 20}
        indicators.update(d)
        assert 'fib_direction' in indicators
        assert indicators['rsi'] == 55  # Original key preserved


# =============================================================================
# TEST: SIGNAL CLASSIFIER PIPELINE INTEGRATION
# =============================================================================

class TestSignalClassifierIntegration:
    """Test _stage_fibonacci_context in signal classifier pipeline."""

    def setup_method(self):
        from core.data.signal_classifier import SignalClassifier
        self.sc = SignalClassifier()

    def test_fibonacci_stage_in_pipeline(self):
        """_stage_fibonacci_context must be registered in pipeline."""
        assert '_stage_fibonacci_context' in self.sc._PIPELINE_STAGES

    def test_pipeline_order(self):
        """Fibonacci stage must be after context_rules, before volatility_damping."""
        stages = self.sc._PIPELINE_STAGES
        ctx_idx = stages.index('_stage_context_rules')
        fib_idx = stages.index('_stage_fibonacci_context')
        vol_idx = stages.index('_stage_volatility_damping')
        assert ctx_idx < fib_idx < vol_idx

    def test_golden_zone_bullish_push(self):
        """Golden Zone in Stage 2 should push logit_bull up."""
        indicators = {
            'rsi': 45, 'adx': 20, 'mfi': 50,
            'macd_histogram': 0.01, 'z_score_poc': 0.5,
            'msb_detected': False, 'msb_type': 'NONE',
            'structure_bias': 'BULLISH',
            'spread_ratio': 1.0, 'current_spread_pct': 1.5,
            'fib_zone': 'GOLDEN_ZONE',
            'fib_confluence_score': 50.0,
            'close': 110.0,
        }
        result = self.sc.classify(
            trend_score=65, momentum_score=55, volume_score=55,
            volatility_score=50, indicators=indicators, stage=2,
            rs_ibd=55, mansfield_rs=3.0, mansfield_slope=0.2,
        )
        fib_audits = [a for a in result.audit_trail if a.stage_name == 'FibGoldenZone']
        assert len(fib_audits) == 1, "FibGoldenZone should appear in audit trail"
        assert fib_audits[0].logit_delta[0] > 0, "Bull delta should be positive"

    def test_extension_zone_bull_reduce(self):
        """Extension zone should reduce logit_bull and push neutral."""
        indicators = {
            'rsi': 75, 'adx': 30, 'mfi': 65,
            'macd_histogram': 0.02, 'z_score_poc': 2.0,
            'msb_detected': False, 'msb_type': 'NONE',
            'structure_bias': 'BULLISH',
            'spread_ratio': 1.0, 'current_spread_pct': 1.5,
            'fib_zone': 'EXTENSION',
            'fib_confluence_score': 0.0,
            'close': 130.0,
        }
        result = self.sc.classify(
            trend_score=70, momentum_score=65, volume_score=60,
            volatility_score=50, indicators=indicators, stage=2,
            rs_ibd=60, mansfield_rs=5.0, mansfield_slope=0.3,
        )
        fib_audits = [a for a in result.audit_trail if a.stage_name == 'FibExtension']
        assert len(fib_audits) == 1
        assert fib_audits[0].logit_delta[0] < 0, "Bull delta should be negative"
        assert fib_audits[0].logit_delta[1] > 0, "Neutral delta should be positive"

    def test_deep_retrace_stage4_bearish(self):
        """Deep retracement in Stage 4 should push bearish."""
        indicators = {
            'rsi': 30, 'adx': 15, 'mfi': 35,
            'macd_histogram': -0.02, 'z_score_poc': -1.0,
            'msb_detected': True, 'msb_type': 'BEARISH',
            'structure_bias': 'BEARISH',
            'spread_ratio': 1.0, 'current_spread_pct': 1.5,
            'fib_zone': 'DEEP_RETRACE',
            'fib_confluence_score': 20.0,
            'close': 95.0,
        }
        result = self.sc.classify(
            trend_score=25, momentum_score=30, volume_score=40,
            volatility_score=60, indicators=indicators, stage=4,
            stage_confirmed=True,
            rs_ibd=30, mansfield_rs=-5.0, mansfield_slope=-0.3,
        )
        fib_audits = [a for a in result.audit_trail if a.stage_name == 'FibDeepRetrace']
        assert len(fib_audits) == 1
        assert fib_audits[0].logit_delta[2] > 0, "Bear delta should be positive"

    def test_neutral_zone_no_fibonacci_audit(self):
        """NEUTRAL zone should produce no Fib audit entries."""
        indicators = {
            'rsi': 50, 'adx': 20, 'mfi': 50,
            'macd_histogram': 0.0, 'z_score_poc': 0.0,
            'msb_detected': False, 'msb_type': 'NONE',
            'structure_bias': 'NEUTRAL',
            'spread_ratio': 1.0, 'current_spread_pct': 1.5,
            'fib_zone': 'NEUTRAL',
            'fib_confluence_score': 0.0,
            'close': 100.0,
        }
        result = self.sc.classify(
            trend_score=50, momentum_score=50, volume_score=50,
            volatility_score=50, indicators=indicators, stage=2,
            rs_ibd=50, mansfield_rs=0.0, mansfield_slope=0.0,
        )
        fib_audits = [a for a in result.audit_trail if 'Fib' in a.stage_name]
        assert len(fib_audits) == 0

    def test_golden_zone_blocked_in_bearish_structure(self):
        """Golden Zone should NOT fire when structure_bias is BEARISH."""
        indicators = {
            'rsi': 45, 'adx': 20, 'mfi': 50,
            'macd_histogram': -0.01, 'z_score_poc': -0.5,
            'msb_detected': True, 'msb_type': 'BEARISH',
            'structure_bias': 'BEARISH',
            'spread_ratio': 1.0, 'current_spread_pct': 1.5,
            'fib_zone': 'GOLDEN_ZONE',
            'fib_confluence_score': 60.0,
            'close': 110.0,
        }
        result = self.sc.classify(
            trend_score=55, momentum_score=45, volume_score=50,
            volatility_score=50, indicators=indicators, stage=2,
            rs_ibd=50, mansfield_rs=0.0, mansfield_slope=0.0,
        )
        golden_audits = [a for a in result.audit_trail if a.stage_name == 'FibGoldenZone']
        assert len(golden_audits) == 0, "Golden Zone should be blocked by BEARISH structure_bias"

    def test_deep_retrace_not_in_stage2(self):
        """Deep retracement rule only applies in Stage 3/4, NOT Stage 2."""
        indicators = {
            'rsi': 40, 'adx': 20, 'mfi': 45,
            'macd_histogram': -0.01, 'z_score_poc': 0.0,
            'msb_detected': False, 'msb_type': 'NONE',
            'structure_bias': 'NEUTRAL',
            'spread_ratio': 1.0, 'current_spread_pct': 1.5,
            'fib_zone': 'DEEP_RETRACE',
            'fib_confluence_score': 30.0,
            'close': 105.0,
        }
        result = self.sc.classify(
            trend_score=55, momentum_score=50, volume_score=50,
            volatility_score=50, indicators=indicators, stage=2,
            rs_ibd=50, mansfield_rs=0.0, mansfield_slope=0.0,
        )
        deep_audits = [a for a in result.audit_trail if a.stage_name == 'FibDeepRetrace']
        assert len(deep_audits) == 0, "Deep retrace should not fire in Stage 2"

    def test_breakdown_uptrend_bearish_penalty(self):
        """BREAKDOWN in UPTREND should apply heavy bearish penalty."""
        indicators = {
            'rsi': 30, 'adx': 15, 'mfi': 35,
            'macd_histogram': -0.02, 'z_score_poc': -1.5,
            'msb_detected': True, 'msb_type': 'BEARISH',
            'structure_bias': 'BEARISH',
            'spread_ratio': 1.0, 'current_spread_pct': 1.5,
            'fib_zone': 'BREAKDOWN',
            'fib_direction': 'UPTREND',
            'fib_confluence_score': 0.0,
            'close': 85.0,
        }
        result = self.sc.classify(
            trend_score=25, momentum_score=30, volume_score=35,
            volatility_score=50, indicators=indicators, stage=3,
            rs_ibd=25, mansfield_rs=-5.0, mansfield_slope=-0.3,
        )
        fib_audits = [a for a in result.audit_trail if a.stage_name == 'FibBreakdown']
        assert len(fib_audits) == 1, "FibBreakdown should appear in audit trail"
        assert fib_audits[0].logit_delta[0] < 0, "Bull delta should be negative"
        assert fib_audits[0].logit_delta[2] > 0, "Bear delta should be positive"

    def test_breakdown_downtrend_bullish_recovery(self):
        """BREAKDOWN in DOWNTREND should apply bullish recovery signal."""
        indicators = {
            'rsi': 55, 'adx': 25, 'mfi': 55,
            'macd_histogram': 0.01, 'z_score_poc': 0.5,
            'msb_detected': True, 'msb_type': 'BULLISH',
            'structure_bias': 'BULLISH',
            'spread_ratio': 1.0, 'current_spread_pct': 1.5,
            'fib_zone': 'BREAKDOWN',
            'fib_direction': 'DOWNTREND',
            'fib_confluence_score': 0.0,
            'close': 125.0,
        }
        result = self.sc.classify(
            trend_score=55, momentum_score=55, volume_score=55,
            volatility_score=50, indicators=indicators, stage=1,
            rs_ibd=55, mansfield_rs=3.0, mansfield_slope=0.2,
        )
        fib_audits = [a for a in result.audit_trail if a.stage_name == 'FibBreakdown']
        assert len(fib_audits) == 1, "FibBreakdown should appear in audit trail"
        assert fib_audits[0].logit_delta[0] > 0, "Bull delta should be positive"
        assert fib_audits[0].logit_delta[2] < 0, "Bear delta should be negative"


# =============================================================================
# TEST: SCORE FUNCTIONS INTEGRATION
# =============================================================================

class TestScoreFunctionsIntegration:
    """Test fibonacci integration in compute_entry_zone_score."""

    def test_golden_zone_bonus(self):
        """Entry score should include fib golden zone bonus."""
        from core.data.score_functions import compute_entry_zone_score
        indicators = {
            'distance_to_support': 2.0, 'distance_to_resistance': 8.0,
            'risk_reward_ratio': 4.0, 'z_score_poc': 0.5,
            'current_zone': 'NEUTRAL', 'zone_strength': 0.0,
            'fib_zone': 'GOLDEN_ZONE',
            'fib_confluence_score': 80.0,
            'fib_distance_to_nearest_pct': 0.5,
        }
        score_with, bd_with = compute_entry_zone_score(close=110.0, indicators=indicators)

        indicators_no_fib = dict(indicators)
        indicators_no_fib['fib_zone'] = 'NEUTRAL'
        score_without, bd_without = compute_entry_zone_score(close=110.0, indicators=indicators_no_fib)

        assert score_with >= score_without, "Golden zone should increase entry score"
        assert bd_with['fib_adjustment'] > 0

    def test_extension_penalty(self):
        """Extension zone should penalize entry score."""
        from core.data.score_functions import compute_entry_zone_score
        indicators = {
            'distance_to_support': 10.0, 'distance_to_resistance': 2.0,
            'risk_reward_ratio': 0.2, 'z_score_poc': 2.5,
            'current_zone': 'NEUTRAL', 'zone_strength': 0.0,
            'fib_zone': 'EXTENSION',
            'fib_confluence_score': 0.0,
            'fib_distance_to_nearest_pct': 3.0,
        }
        score, bd = compute_entry_zone_score(close=130.0, indicators=indicators)
        assert bd['fib_adjustment'] < 0, "Extension zone should have negative adjustment"

    def test_breakdown_has_fib_keys(self):
        """Breakdown dict must include fib_zone and fib_adjustment."""
        from core.data.score_functions import compute_entry_zone_score
        indicators = {
            'distance_to_support': 5.0, 'distance_to_resistance': 5.0,
            'risk_reward_ratio': 1.0, 'z_score_poc': 0.0,
            'current_zone': 'NEUTRAL', 'zone_strength': 0.0,
        }
        _, bd = compute_entry_zone_score(close=100.0, indicators=indicators)
        assert 'fib_zone' in bd
        assert 'fib_adjustment' in bd

    def test_no_fib_data_zero_adjustment(self):
        """Missing fib data should produce zero adjustment."""
        from core.data.score_functions import compute_entry_zone_score
        indicators = {
            'distance_to_support': 5.0, 'distance_to_resistance': 5.0,
            'risk_reward_ratio': 1.0, 'z_score_poc': 0.0,
            'current_zone': 'NEUTRAL', 'zone_strength': 0.0,
            # No fib_* keys at all
        }
        _, bd = compute_entry_zone_score(close=100.0, indicators=indicators)
        assert bd['fib_adjustment'] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
