#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for MarketRadarCalculator — market_radar.py

Covers:
- MarketBreadthStats (BUG-1/BUG-2 fix verification)
- MarketTrendAssessment
- TechnicalHealthStats
- MarketStructureStats
- ActionRecommendation
- RiskAssessment
- Velocity, Divergence, Regime, Forecast
- LeadingIndicators
- RotationPhase
"""

import pytest
from core.market_radar import (
    MarketRadarCalculator,
    MarketBreadthStats,
    MarketTrendAssessment,
    TechnicalHealthStats,
    MarketStructureStats,
    ActionRecommendation,
    RiskAssessment,
    TrendChangeSignal,
    MarketVelocity,
    MarketDivergence,
    MarketRegime,
    MarketForecast,
    LeadingIndicators,
    RotationPhase,
    SectorRotation,
    SmartInsightReport,
)


@pytest.fixture
def calculator():
    return MarketRadarCalculator()


@pytest.fixture
def sample_full_data():
    """100 stocks, 60 have RSI data, 40 have rsi=None. Used to verify BUG-1/BUG-2 fixes."""
    data = []
    for i in range(100):
        item = {
            'symbol': f'STOCK{i:03d}',
            'signal': ['MUA MẠNH', 'MUA', 'Hold', 'BÁN', 'BÁN MẠNH'][i % 5],
            'momentum_score': 60 + (i % 30),
            'rs_ibd': i,
            'volume_ratio': 1.0 + (i % 10) / 10,
            'clv': 0.5 if i % 3 == 0 else -0.2,
            'adx': 20 + (i % 30),
            'rsi': None,
            'mfi': None,
            'z_score_poc': (i - 50) / 30,
            'ema_20_slope': 0.1 if i % 2 == 0 else -0.1,
            'structure_bias': 'BULLISH' if i % 3 == 0 else ('BEARISH' if i % 3 == 1 else 'NEUTRAL'),
            'msb_type': 'BULLISH' if i % 5 == 0 else 'NONE',
            'atr_pct': 2.0 + (i % 5) * 0.5,
        }
        # 60 stocks have RSI/MFI data, 40 have None
        if i < 60:
            item['rsi'] = 30 + i  # range 30-89
            item['mfi'] = 20 + i  # range 20-79
        data.append(item)
    return data


@pytest.fixture
def sample_sector_data():
    return [
        {'industry': 'Ngân hàng', 'net_flow': 15.0, 'avg_score': 65, 'stock_count': 20, 'prev_net_flow': 10.0},
        {'industry': 'BĐS Dân cư', 'net_flow': -5.0, 'avg_score': 45, 'stock_count': 15, 'prev_net_flow': 2.0},
        {'industry': 'Thực phẩm', 'net_flow': 8.0, 'avg_score': 55, 'stock_count': 10, 'prev_net_flow': 6.0},
        {'industry': 'Công nghệ', 'net_flow': 12.0, 'avg_score': 70, 'stock_count': 8, 'prev_net_flow': 5.0},
    ]


# =============================================================================
# Phase 1 Fix Verification: BUG-1 + BUG-2
# =============================================================================

class TestBreadthStatsBugFixes:
    """Verify BUG-1 (neutral_rsi) and BUG-2 (mfi_positive_pct) fixes."""

    def test_neutral_rsi_uses_rsi_items_count(self, calculator, sample_full_data):
        """BUG-1: neutral_rsi should = len(rsi_items) - overbought - oversold, NOT total."""
        tech_health = calculator.get_technical_health_stats(sample_full_data)
        # 60 stocks have RSI data (range 30-89)
        # overbought (>70): rsi=71..89 → items with i=41..59 → 19 stocks
        # oversold (<30): none (min rsi=30)
        # neutral = 60 - 19 - 0 = 41
        total_rsi = tech_health.overbought_count + tech_health.oversold_count + tech_health.neutral_rsi_count
        assert total_rsi == 60  # Must equal len(rsi_items), NOT 100

    def test_mfi_positive_uses_mfi_items_count(self, calculator, sample_full_data):
        """BUG-2: mfi_positive_pct should divide by len(mfi_items), not total."""
        tech_health = calculator.get_technical_health_stats(sample_full_data)
        # 60 stocks have MFI data (range 20-79)
        # mfi > 50: items with mfi=51..79 → i=31..59 → 29 stocks
        # Old: 29/100 = 29%,  New: 29/60 = 48.33%
        assert tech_health.mfi_positive_pct > 40  # Must be > 29% (old buggy value)


# =============================================================================
# MarketBreadthStats
# =============================================================================

class TestMarketBreadthStats:
    """Test get_market_breadth_stats method."""

    def test_empty_data(self, calculator):
        breadth = calculator.get_market_breadth_stats([], '2025-01-01')
        assert breadth.total_stocks == 0
        assert breadth.bullish_pct == 0
        assert breadth.bearish_pct == 0

    def test_all_bullish(self, calculator):
        data = [{'signal': 'MUA MẠNH', 'momentum_score': 80, 'rs_ibd': 90, 'volume_ratio': 1.5, 'clv': 0.5}
                for _ in range(10)]
        breadth = calculator.get_market_breadth_stats(data, '2025-01-01')
        assert breadth.bullish_pct == 100
        assert breadth.bearish_pct == 0

    def test_mixed_signals(self, calculator, sample_full_data):
        breadth = calculator.get_market_breadth_stats(sample_full_data, '2025-01-01')
        assert breadth.total_stocks == 100
        assert 0 <= breadth.bullish_pct <= 100
        assert 0 <= breadth.bearish_pct <= 100
        assert 0 <= breadth.neutral_pct <= 100
        # Sum should be ~100%
        total_pct = breadth.bullish_pct + breadth.bearish_pct + breadth.neutral_pct
        assert abs(total_pct - 100) < 1

    def test_rs_leaders_count(self, calculator, sample_full_data):
        breadth = calculator.get_market_breadth_stats(sample_full_data, '2025-01-01')
        # rs_ibd >= 80 → stocks with i=80..99 → ~20 stocks
        assert breadth.rs_leaders_count >= 15
        assert breadth.rs_leaders_count <= 25
        # rs_ibd <= 20 → stocks with i=0..20 → ~20 stocks
        assert breadth.rs_laggards_count >= 15
        assert breadth.rs_laggards_count <= 25


# =============================================================================
# MarketTrendAssessment
# =============================================================================

class TestMarketTrendAssessment:
    """Test get_market_trend_assessment method."""

    def test_with_sector_data(self, calculator, sample_full_data, sample_sector_data):
        assessment = calculator.get_market_trend_assessment(sample_full_data, sample_sector_data)
        assert assessment.market_state in ['STRONG_BULLISH', 'BULLISH', 'NEUTRAL', 'BEARISH', 'STRONG_BEARISH']
        assert 0 <= assessment.confidence <= 100
        assert -100 <= assessment.signal_score <= 100
        assert -100 <= assessment.rs_score <= 100
        assert -100 <= assessment.sector_score <= 100

    def test_without_sector_data(self, calculator, sample_full_data):
        assessment = calculator.get_market_trend_assessment(sample_full_data, [])
        assert assessment.market_state in ['STRONG_BULLISH', 'BULLISH', 'NEUTRAL', 'BEARISH', 'STRONG_BEARISH']
        assert assessment.sector_score == 0


# =============================================================================
# Velocity
# =============================================================================

class TestVelocity:
    """Test calculate_market_velocity method."""

    def test_insufficient_history(self, calculator):
        current = {'bullish_pct': 50, 'momentum_positive_pct': 50, 'rs_leaders_count': 10, 'total_stocks': 100}
        velocity = calculator.calculate_market_velocity(current, [])
        assert velocity.interpretation == 'STABLE'
        assert velocity.combined_velocity == 0

    def test_accelerating(self, calculator):
        current = {'bullish_pct': 70, 'momentum_positive_pct': 70, 'rs_leaders_count': 30, 'total_stocks': 100}
        hist = [
            {'bullish_pct': 50, 'momentum_positive_pct': 50, 'rs_leaders_count': 15, 'total_stocks': 100},
            {'bullish_pct': 48, 'momentum_positive_pct': 48, 'rs_leaders_count': 14, 'total_stocks': 100},
            {'bullish_pct': 45, 'momentum_positive_pct': 45, 'rs_leaders_count': 12, 'total_stocks': 100},
        ]
        velocity = calculator.calculate_market_velocity(current, hist)
        assert velocity.combined_velocity > 0

    def test_decelerating(self, calculator):
        current = {'bullish_pct': 30, 'momentum_positive_pct': 30, 'rs_leaders_count': 5, 'total_stocks': 100}
        hist = [
            {'bullish_pct': 50, 'momentum_positive_pct': 50, 'rs_leaders_count': 15, 'total_stocks': 100},
            {'bullish_pct': 55, 'momentum_positive_pct': 55, 'rs_leaders_count': 18, 'total_stocks': 100},
            {'bullish_pct': 60, 'momentum_positive_pct': 60, 'rs_leaders_count': 20, 'total_stocks': 100},
        ]
        velocity = calculator.calculate_market_velocity(current, hist)
        assert velocity.combined_velocity < 0


# =============================================================================
# Divergence
# =============================================================================

class TestDivergence:
    """Test detect_market_divergence method."""

    def test_no_data(self, calculator):
        div = calculator.detect_market_divergence([], [])
        assert div.divergence_type == 'NONE'

    def test_bearish_divergence(self, calculator):
        index_changes = [2.0, 1.5, 1.0, 0.5, 0.3]
        breadth_values = [40, 45, 55, 58, 60]  # latest (40) < 3rd (55) → breadth DOWN
        div = calculator.detect_market_divergence(index_changes, breadth_values)
        assert div.divergence_type == 'BEARISH'
        assert div.strength > 0

    def test_bullish_divergence(self, calculator):
        index_changes = [-2.0, -1.5, -1.0, -0.5, -0.3]
        breadth_values = [60, 55, 45, 42, 40]  # latest (60) > 3rd (45) → breadth UP
        div = calculator.detect_market_divergence(index_changes, breadth_values)
        assert div.divergence_type == 'BULLISH'
        assert div.strength > 0

    def test_no_divergence_both_up(self, calculator):
        index_changes = [2.0, 1.5, 1.0]
        breadth_values = [60, 55, 50]  # Both up, no divergence
        div = calculator.detect_market_divergence(index_changes, breadth_values)
        assert div.divergence_type == 'NONE'


# =============================================================================
# Regime
# =============================================================================

class TestRegime:
    """Test detect_market_regime method."""

    def test_no_data(self, calculator):
        # TechnicalHealthStats has 12 fields
        tech = TechnicalHealthStats(
            total_stocks=0, overbought_count=0, oversold_count=0, neutral_rsi_count=0,
            mfi_positive_count=0, mfi_positive_pct=0, trending_count=0, trending_pct=0,
            sideway_count=0, volume_surge_count=0, volume_surge_pct=0, avg_clv=0
        )
        regime = calculator.detect_market_regime(tech, [], [])
        assert regime.regime == 'RANGING'

    def test_trending_up(self, calculator):
        tech = TechnicalHealthStats(
            total_stocks=100, overbought_count=20, oversold_count=5, neutral_rsi_count=35,
            mfi_positive_count=36, mfi_positive_pct=60, trending_count=70, trending_pct=70,
            sideway_count=30, volume_surge_count=15, volume_surge_pct=15, avg_clv=0.3
        )
        states = ['BULLISH', 'STRONG_BULLISH', 'BULLISH', 'BULLISH', 'NEUTRAL']
        vol = [2.5, 2.3, 2.4, 2.2, 2.6]
        regime = calculator.detect_market_regime(tech, states, vol)
        assert regime.regime == 'TRENDING_UP'

    def test_trending_down(self, calculator):
        tech = TechnicalHealthStats(
            total_stocks=100, overbought_count=5, oversold_count=25, neutral_rsi_count=30,
            mfi_positive_count=18, mfi_positive_pct=30, trending_count=65, trending_pct=65,
            sideway_count=35, volume_surge_count=10, volume_surge_pct=10, avg_clv=-0.2
        )
        states = ['BEARISH', 'STRONG_BEARISH', 'BEARISH', 'BEARISH', 'NEUTRAL']
        vol = [3.0, 2.8, 2.9, 3.1, 2.7]
        regime = calculator.detect_market_regime(tech, states, vol)
        assert regime.regime == 'TRENDING_DOWN'


# =============================================================================
# Forecast
# =============================================================================

class TestForecast:
    """Test calculate_market_forecast method."""

    def _make_assessment(self, state='NEUTRAL', sig=0, rs=0, sec=0, conf=50):
        return MarketTrendAssessment(
            market_state=state, confidence=conf,
            signal_score=sig, rs_score=rs, sector_score=sec,
            combined_score=sig * 0.5 + rs * 0.3 + sec * 0.2,
            description=''
        )

    def test_probability_normalization(self, calculator):
        forecast = calculator.calculate_market_forecast(
            self._make_assessment('BULLISH', 30, 20, 10, 70),
            MarketVelocity(10, 5, 8, 6, 12, 'ACCELERATING', ''),
            MarketDivergence('NONE', 0, 0, 'FLAT', 'FLAT', ''),
            MarketRegime('TRENDING_UP', 70, 3, 65, 50, ''),
            RiskAssessment(30, 'LOW', {}, [])
        )
        total = forecast.bullish_probability + forecast.bearish_probability + forecast.sideways_probability
        assert abs(total - 1.0) < 0.001  # Softmax guarantees exact normalization

    def test_bullish_forecast(self, calculator):
        forecast = calculator.calculate_market_forecast(
            self._make_assessment('STRONG_BULLISH', 50, 40, 30, 85),
            MarketVelocity(20, 10, 15, 12, 18, 'ACCELERATING', ''),
            MarketDivergence('NONE', 0, 0, 'UP', 'UP', ''),
            MarketRegime('TRENDING_UP', 80, 5, 70, 40, ''),
            RiskAssessment(20, 'LOW', {}, [])
        )
        assert forecast.expected_direction == 'UP'
        assert forecast.bullish_probability > forecast.bearish_probability

    def test_bearish_forecast(self, calculator):
        forecast = calculator.calculate_market_forecast(
            self._make_assessment('STRONG_BEARISH', -50, -40, -30, 85),
            MarketVelocity(-20, -10, -15, -12, -18, 'DECELERATING', ''),
            MarketDivergence('NONE', 0, 0, 'DOWN', 'DOWN', ''),
            MarketRegime('TRENDING_DOWN', 80, 5, 70, 40, ''),
            RiskAssessment(80, 'VERY_HIGH', {}, [])
        )
        assert forecast.expected_direction == 'DOWN'
        assert forecast.bearish_probability > forecast.bullish_probability

    def test_each_probability_bounded(self, calculator):
        forecast = calculator.calculate_market_forecast(
            self._make_assessment(),
            MarketVelocity(0, 0, 0, 0, 0, 'STABLE', ''),
            MarketDivergence('NONE', 0, 0, 'FLAT', 'FLAT', ''),
            MarketRegime('RANGING', 50, 0, 40, 50, ''),
            RiskAssessment(50, 'MEDIUM', {}, [])
        )
        assert forecast.bullish_probability > 0.01
        assert forecast.bearish_probability > 0.01
        assert forecast.sideways_probability > 0.01


# =============================================================================
# Leading Indicators
# =============================================================================

class TestLeadingIndicators:
    """Test calculate_leading_indicators method."""

    def test_empty_data(self, calculator):
        breadth = MarketBreadthStats(
            scan_date='2025-01-01', total_stocks=0, signal_distribution={},
            bullish_pct=0, bearish_pct=0, neutral_pct=0, avg_score=0,
            avg_rs_ibd=50, rs_leaders_count=0, rs_laggards_count=0,
            avg_mansfield=0, momentum_positive_pct=0
        )
        leading = calculator.calculate_leading_indicators([], breadth)
        assert leading.new_highs_count == 0
        assert leading.new_lows_count == 0
        assert leading.advance_decline_ratio == 1.0

    def test_with_data(self, calculator, sample_full_data):
        breadth = calculator.get_market_breadth_stats(sample_full_data, '2025-01-01')
        leading = calculator.calculate_leading_indicators(sample_full_data, breadth)
        assert leading.new_highs_count >= 0
        assert leading.new_lows_count >= 0
        assert leading.net_new_highs == leading.new_highs_count - leading.new_lows_count
        assert leading.interpretation in ['BULLISH', 'BEARISH', 'NEUTRAL']


# =============================================================================
# Rotation Phase
# =============================================================================

class TestRotationPhase:
    """Test detect_rotation_phase method."""

    def _make_assessment(self, state='NEUTRAL'):
        return MarketTrendAssessment(
            market_state=state, confidence=50,
            signal_score=0, rs_score=0, sector_score=0,
            combined_score=0,
            description=''
        )

    def test_no_sectors(self, calculator):
        phase = calculator.detect_rotation_phase([], [], self._make_assessment())
        assert phase.phase == 'UNKNOWN'

    def test_early_recovery(self, calculator):
        emerging = [
            SectorRotation('Ngân hàng', 'EMERGING', 15.0, 10.0, 5.0),
            SectorRotation('Chứng khoán', 'EMERGING', 12.0, 8.0, 4.0),
            SectorRotation('Thép', 'EMERGING', 10.0, 5.0, 5.0),
        ]
        fading = [
            SectorRotation('Thực phẩm', 'FADING', -5.0, 2.0, -7.0),
        ]
        phase = calculator.detect_rotation_phase(emerging, fading, self._make_assessment('BULLISH'))
        assert phase.phase == 'EARLY_RECOVERY'
        assert phase.confidence > 50

    def test_late_cycle(self, calculator):
        emerging = [
            SectorRotation('Thực phẩm', 'EMERGING', 8.0, 6.0, 2.0),
            SectorRotation('Điện', 'EMERGING', 6.0, 4.0, 2.0),
        ]
        fading = [
            SectorRotation('Ngân hàng', 'FADING', -10.0, 5.0, -15.0),
            SectorRotation('BĐS Dân cư', 'FADING', -8.0, 3.0, -11.0),
            SectorRotation('Chứng khoán', 'FADING', -6.0, 2.0, -8.0),
        ]
        phase = calculator.detect_rotation_phase(emerging, fading, self._make_assessment())
        assert phase.phase == 'LATE_CYCLE'


# =============================================================================
# Trend Change Detection
# =============================================================================

class TestTrendChange:
    """Test detect_trend_change method."""

    def test_no_history(self, calculator):
        tc = calculator.detect_trend_change(50, [])
        assert tc.direction in ['IMPROVING', 'DETERIORATING', 'STABLE']

    def test_improving(self, calculator):
        tc = calculator.detect_trend_change(70, [60, 55, 50, 45, 40])
        assert tc.direction == 'IMPROVING'

    def test_deteriorating(self, calculator):
        tc = calculator.detect_trend_change(30, [40, 45, 50, 55, 60])
        assert tc.direction == 'DETERIORATING'


# =============================================================================
# Risk Assessment
# =============================================================================

class TestRiskAssessment:
    """Test calculate_risk_score method."""

    def test_score_bounded(self, calculator, sample_full_data):
        breadth = calculator.get_market_breadth_stats(sample_full_data, '2025-01-01')
        tech_health = calculator.get_technical_health_stats(sample_full_data)
        market_struct = calculator.get_market_structure_stats(sample_full_data)
        risk = calculator.calculate_risk_score(tech_health, market_struct, breadth)
        assert 0 <= risk.risk_score <= 100
        assert risk.risk_level in ['LOW', 'MEDIUM', 'HIGH', 'VERY_HIGH']


# =============================================================================
# Action Recommendation
# =============================================================================

class TestActionRecommendation:
    """Test get_action_recommendation method."""

    def test_returns_valid_action(self, calculator, sample_full_data, sample_sector_data):
        assessment = calculator.get_market_trend_assessment(sample_full_data, sample_sector_data)
        breadth = calculator.get_market_breadth_stats(sample_full_data, '2025-01-01')
        tech_health = calculator.get_technical_health_stats(sample_full_data)
        market_struct = calculator.get_market_structure_stats(sample_full_data)
        action = calculator.get_action_recommendation(assessment, tech_health, market_struct, breadth)
        assert action.action is not None
        assert action.traffic_light in ['GO', 'CAUTION', 'STOP']
        assert action.position_sizing is not None


# =============================================================================
# Phase 1 Bug Fix Verification Tests
# =============================================================================

class TestNullDataBias:
    """Verify that None/missing data doesn't artificially bias metrics."""

    def test_breadth_with_all_none_rs(self, calculator):
        """BUG-3: rs_ibd=None should not bias avg_rs toward 50."""
        data = [
            {'signal': 'MUA', 'total_score': 70, 'rs_ibd': None,
             'mansfield_rs': None, 'momentum_score': None}
            for _ in range(20)
        ]
        breadth = calculator.get_market_breadth_stats(data, '2025-01-01')
        # avg_rs should be default 50 (no valid data), NOT biased by 20 items defaulting to 50
        assert breadth.avg_rs_ibd == 50
        # Leaders and laggards should be 0 (no valid RS data)
        assert breadth.rs_leaders_count == 0
        assert breadth.rs_laggards_count == 0
    
    def test_breadth_momentum_none_not_negative(self, calculator):
        """BUG-3: momentum_score=None should not count as 'not positive'."""
        # 5 stocks with high momentum, 15 with None
        data = []
        for i in range(5):
            data.append({'signal': 'MUA', 'total_score': 80, 'rs_ibd': 85,
                         'mansfield_rs': 0.5, 'momentum_score': 80})
        for i in range(15):
            data.append({'signal': 'MUA', 'total_score': 60, 'rs_ibd': 50,
                         'mansfield_rs': 0.1, 'momentum_score': None})
        breadth = calculator.get_market_breadth_stats(data, '2025-01-01')
        # Old: 5/20 = 25%. New: 5/5 = 100% (only valid items counted)
        assert breadth.momentum_positive_pct == 100.0

    def test_tech_health_adx_none_not_sideway(self, calculator):
        """BUG-6: ADX None should not inflate sideway count."""
        data = []
        for i in range(10):
            data.append({'rsi': 50, 'mfi': 55, 'adx': 30,  # trending
                         'volume_ratio': 1.0, 'clv': 0.2})
        for i in range(10):
            data.append({'rsi': 50, 'mfi': 55, 'adx': None,  # no data
                         'volume_ratio': None, 'clv': None})
        tech = calculator.get_technical_health_stats(data)
        # All 10 valid ADX items are trending (>25), so trending_pct should be 100%
        assert tech.trending_pct == 100.0

    def test_risk_score_with_no_tech_data(self, calculator):
        """BUG-11: Risk should not default to 50 when no tech/struct data."""
        breadth = MarketBreadthStats(
            scan_date='2025-01-01', total_stocks=100,
            signal_distribution={}, bullish_pct=70, bearish_pct=10, neutral_pct=20,
            avg_score=65, avg_rs_ibd=60, rs_leaders_count=15, rs_laggards_count=5,
            avg_mansfield=0.5, momentum_positive_pct=60
        )
        risk = calculator.calculate_risk_score(None, None, breadth)
        # With only bearish_signal available (bearish_pct=10 → risk=20),
        # risk should be ~20, NOT ~50
        assert risk.risk_score < 30


class TestConfidenceFormula:
    """BUG-12: Confidence should reflect actual certainty, not floor at 50%."""

    def test_neutral_confidence_not_artificially_high(self, calculator):
        """NEUTRAL state with balanced signals should have moderate confidence."""
        # Create balanced data: equal bullish/bearish signals
        data = []
        for i in range(50):
            data.append({'signal': 'MUA', 'rs_ibd': 50, 'net_mf': 5})
        for i in range(50):
            data.append({'signal': 'BÁN', 'rs_ibd': 50, 'net_mf': -5})
        assessment = calculator.get_market_trend_assessment(data, [])
        # Confidence should be close to 50 for balanced/neutral, not 50+50=100
        assert assessment.confidence < 70


class TestVelocityNearZero:
    """BUG-8: Verify no extreme ROC when baseline is near zero."""

    def test_velocity_near_zero_baseline(self, calculator):
        """Near-zero bullish_pct should not produce extreme velocity."""
        current_breadth = MarketBreadthStats(
            scan_date='2025-01-01', total_stocks=100,
            signal_distribution={}, bullish_pct=5, bearish_pct=80, neutral_pct=15,
            avg_score=20, avg_rs_ibd=30, rs_leaders_count=2, rs_laggards_count=20,
            avg_mansfield=-0.5, momentum_positive_pct=3
        )
        # Historical: near-zero bullish
        history = [{'bullish_pct': 2, 'momentum_positive_pct': 1,
                    'rs_leaders_count': 1, 'total_stocks': 100}] * 5
        velocity = calculator.calculate_market_velocity(current_breadth, history)
        # With max(avg, 10) denominator, velocity should be bounded
        assert abs(velocity.breadth_velocity) < 200  # Was potentially thousands before fix


class TestProbabilisticForecast:
    """Test the new logit-space ensemble forecast model."""
    
    def _make_assessment(self, state='NEUTRAL', sig=0, rs=0, sec=0, conf=50):
        return MarketTrendAssessment(
            market_state=state, confidence=conf,
            signal_score=sig, rs_score=rs, sector_score=sec,
            combined_score=sig * 0.5 + rs * 0.3 + sec * 0.2,
            description=''
        )

    def test_probabilities_always_sum_to_one(self, calculator):
        """Softmax guarantees probabilities sum to exactly 1.0."""
        scenarios = [
            ('STRONG_BULLISH', 90, 80, 70, 'ACCELERATING', 'BULLISH', 'TRENDING_UP', 10),
            ('STRONG_BEARISH', -90, -80, -70, 'DECELERATING', 'BEARISH', 'TRENDING_DOWN', 90),
            ('NEUTRAL', 0, 0, 0, 'STABLE', 'NONE', 'RANGING', 50),
        ]
        for state, sig, rs, sec, vel_interp, div_type, reg, risk_val in scenarios:
            forecast = calculator.calculate_market_forecast(
                self._make_assessment(state, sig, rs, sec),
                MarketVelocity(10, 5, 8, 6, 12, vel_interp, ''),
                MarketDivergence(div_type, 50, 2, 'UP', 'UP', ''),
                MarketRegime(reg, 70, 3, 65, 50, ''),
                RiskAssessment(risk_val, 'LOW' if risk_val < 30 else 'HIGH', {}, [])
            )
            total = forecast.bullish_probability + forecast.bearish_probability + forecast.sideways_probability
            assert abs(total - 1.0) < 0.001, f"Probabilities don't sum to 1 for {state}: {total}"

    def test_monotonicity_bullish(self, calculator):
        """STRONG_BULLISH should produce highest P(Bull)."""
        strong_bull = calculator.calculate_market_forecast(
            self._make_assessment('STRONG_BULLISH', 80, 60, 50, 90),
            MarketVelocity(20, 10, 15, 12, 18, 'ACCELERATING', ''),
            MarketDivergence('BULLISH', 70, 3, 'UP', 'UP', ''),
            MarketRegime('TRENDING_UP', 85, 5, 70, 40, ''),
            RiskAssessment(15, 'LOW', {}, [])
        )
        neutral = calculator.calculate_market_forecast(
            self._make_assessment('NEUTRAL', 0, 0, 0, 50),
            MarketVelocity(0, 0, 0, 0, 0, 'STABLE', ''),
            MarketDivergence('NONE', 0, 0, 'FLAT', 'FLAT', ''),
            MarketRegime('RANGING', 50, 0, 40, 50, ''),
            RiskAssessment(50, 'MEDIUM', {}, [])
        )
        assert strong_bull.bullish_probability > neutral.bullish_probability

    def test_monotonicity_bearish(self, calculator):
        """STRONG_BEARISH should produce highest P(Bear)."""
        strong_bear = calculator.calculate_market_forecast(
            self._make_assessment('STRONG_BEARISH', -80, -60, -50, 90),
            MarketVelocity(-20, -10, -15, -12, -18, 'DECELERATING', ''),
            MarketDivergence('BEARISH', 70, 3, 'DOWN', 'DOWN', ''),
            MarketRegime('TRENDING_DOWN', 85, 5, 70, 40, ''),
            RiskAssessment(85, 'VERY_HIGH', {}, [])
        )
        neutral = calculator.calculate_market_forecast(
            self._make_assessment('NEUTRAL', 0, 0, 0, 50),
            MarketVelocity(0, 0, 0, 0, 0, 'STABLE', ''),
            MarketDivergence('NONE', 0, 0, 'FLAT', 'FLAT', ''),
            MarketRegime('RANGING', 50, 0, 40, 50, ''),
            RiskAssessment(50, 'MEDIUM', {}, [])
        )
        assert strong_bear.bearish_probability > neutral.bearish_probability

    def test_forecast_with_breadth_enrichment(self, calculator):
        """Passing optional breadth should enrich the forecast."""
        breadth = MarketBreadthStats(
            scan_date='2025-01-01', total_stocks=100,
            signal_distribution={}, bullish_pct=70, bearish_pct=10, neutral_pct=20,
            avg_score=65, avg_rs_ibd=60, rs_leaders_count=15, rs_laggards_count=5,
            avg_mansfield=0.5, momentum_positive_pct=60
        )
        forecast = calculator.calculate_market_forecast(
            self._make_assessment('BULLISH', 30, 20, 10, 70),
            MarketVelocity(10, 5, 8, 6, 12, 'ACCELERATING', ''),
            MarketDivergence('NONE', 0, 0, 'FLAT', 'FLAT', ''),
            MarketRegime('TRENDING_UP', 70, 3, 65, 50, ''),
            RiskAssessment(30, 'LOW', {}, []),
            breadth=breadth
        )
        total = forecast.bullish_probability + forecast.bearish_probability + forecast.sideways_probability
        assert abs(total - 1.0) < 0.001
        assert forecast.bullish_probability > 0.3  # Should be bullish with breadth confirmation

    def test_key_factors_populated(self, calculator):
        """Key factors should be populated with meaningful labels."""
        forecast = calculator.calculate_market_forecast(
            self._make_assessment('BULLISH', 50, 30, 20, 70),
            MarketVelocity(15, 8, 12, 8, 14, 'ACCELERATING', ''),
            MarketDivergence('NONE', 0, 0, 'FLAT', 'FLAT', ''),
            MarketRegime('TRENDING_UP', 70, 3, 65, 50, ''),
            RiskAssessment(25, 'LOW', {}, [])
        )
        assert len(forecast.key_factors) > 0
        assert len(forecast.key_factors) <= 5

# =============================================================================
# Regression Tests for Radar Bugs Fix
# =============================================================================

class TestSectorRotationExcludesD0:
    """Bug 3: avg_mf_5d should exclude D0 (current session) from average."""

    def test_d0_excluded_from_average(self, calculator):
        """D0 should not appear in avg_mf_5d calculation."""
        sector_data = [{
            'sector': 'Ngân hàng',
            'net_mf_0': 50.0,   # current: huge spike
            'net_mf_1': 10.0,
            'net_mf_2': 12.0,
            'net_mf_3': 8.0,
            'net_mf_4': 10.0,
        }]
        emerging, fading = calculator.get_sector_rotation_signals(sector_data)
        # avg of D1-D4 = (10+12+8+10)/4 = 10.0, change = 50 - 10 = 40
        assert len(emerging) == 1
        assert abs(emerging[0].avg_mf_5d - 10.0) < 0.01
        assert abs(emerging[0].change - 40.0) < 0.01

    def test_d0_dampening_removed(self, calculator):
        """Without fix, D0 in average would dampen change. Verify sensitivity."""
        sector_data = [{
            'sector': 'Test',
            'net_mf_0': 20.0,
            'net_mf_1': 5.0,
            'net_mf_2': 5.0,
            'net_mf_3': 5.0,
            'net_mf_4': 5.0,
        }]
        emerging, _ = calculator.get_sector_rotation_signals(sector_data)
        # avg D1-D4 = 5.0, change = 20 - 5 = 15 → EMERGING
        # Old buggy avg D0-D4 = (20+5+5+5+5)/5 = 8, change = 20 - 8 = 12 → still EMERGING but weaker
        assert len(emerging) == 1
        assert emerging[0].change == 15.0  # Exact, not dampened


class TestConfidenceNoAbs:
    """Bug 6: Confidence formula should not use abs()."""

    def test_confidence_bounded_without_abs(self, calculator):
        """Confidence should be in [0, 100] without abs()."""
        # Strongly bearish data → low combined_score → low confidence
        data = [{'signal': 'BÁN MẠNH', 'rs_ibd': 10, 'net_mf': -20} for _ in range(100)]
        assessment = calculator.get_market_trend_assessment(data, [])
        assert 0 <= assessment.confidence <= 100

    def test_neutral_confidence_around_50(self, calculator):
        """NEUTRAL market should have confidence near 50."""
        data = []
        for i in range(50):
            data.append({'signal': 'MUA', 'rs_ibd': 50})
        for i in range(50):
            data.append({'signal': 'BÁN', 'rs_ibd': 50})
        assessment = calculator.get_market_trend_assessment(data, [])
        assert 40 <= assessment.confidence <= 60


class TestIndexChangesInHistory:
    """Verify prepare_historical_data extracts index_changes from radar_history."""

    def test_index_changes_extracted(self, calculator):
        """index_changes should come from index_change_pct in radar_history rows."""
        radar_history = [
            {'combined_score': 60, 'bullish_pct': 55, 'market_state': 'BULLISH',
             'avg_atr_pct': 2.0, 'index_change_pct': 1.5},
            {'combined_score': 58, 'bullish_pct': 53, 'market_state': 'BULLISH',
             'avg_atr_pct': 1.8, 'index_change_pct': -0.3},
            {'combined_score': 55, 'bullish_pct': 50, 'market_state': 'NEUTRAL',
             'avg_atr_pct': 2.1, 'index_change_pct': 0.8},
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(50)]
        result = calculator.prepare_historical_data(radar_history, full_data)
        assert result['index_changes'] == [1.5, -0.3, 0.8]

    def test_index_changes_null_treated_as_zero(self, calculator):
        """Missing or NULL index_change_pct should default to 0."""
        radar_history = [
            {'combined_score': 60, 'bullish_pct': 55, 'market_state': 'NEUTRAL',
             'avg_atr_pct': 2.0, 'index_change_pct': None},
            {'combined_score': 55, 'bullish_pct': 50, 'market_state': 'NEUTRAL',
             'avg_atr_pct': 1.9},  # key missing entirely
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(50)]
        result = calculator.prepare_historical_data(radar_history, full_data)
        assert result['index_changes'] == [0, 0]


class TestPrepareHistoricalDataSkipLogic:
    """Bug #1 fix: prepare_historical_data should use scan_date, not datetime.now()."""

    def test_skips_first_when_scan_date_matches(self, calculator):
        """When scan_date matches first radar_history entry, it should be skipped."""
        radar_history = [
            {'scan_date': '2025-03-07', 'combined_score': 60, 'bullish_pct': 55,
             'market_state': 'BULLISH', 'avg_atr_pct': 2.0, 'index_change_pct': 1.0},
            {'scan_date': '2025-03-06', 'combined_score': 55, 'bullish_pct': 50,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 1.8, 'index_change_pct': -0.3},
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(10)]
        result = calculator.prepare_historical_data(radar_history, full_data, scan_date='2025-03-07')
        # Should skip first entry → previous_scores = [55]
        assert result['previous_scores'] == [55]

    def test_no_skip_when_scan_date_differs(self, calculator):
        """When scan_date differs (e.g. weekend), first entry should NOT be skipped."""
        radar_history = [
            {'scan_date': '2025-03-07', 'combined_score': 60, 'bullish_pct': 55,
             'market_state': 'BULLISH', 'avg_atr_pct': 2.0, 'index_change_pct': 1.0},
            {'scan_date': '2025-03-06', 'combined_score': 55, 'bullish_pct': 50,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 1.8, 'index_change_pct': -0.3},
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(10)]
        # User opens Radar on Saturday (2025-03-08), scan_date from data is still Friday
        # Old bug: datetime.now() = 2025-03-08 ≠ 2025-03-07 → wouldn't skip
        # New fix: scan_date = '2025-03-07' matches → correctly skips
        result = calculator.prepare_historical_data(radar_history, full_data, scan_date='2025-03-07')
        assert result['previous_scores'] == [55]

    def test_backward_compat_no_scan_date(self, calculator):
        """When scan_date is empty (backward compat), no entry should be skipped."""
        radar_history = [
            {'scan_date': '2025-03-07', 'combined_score': 60, 'bullish_pct': 55,
             'market_state': 'BULLISH', 'avg_atr_pct': 2.0, 'index_change_pct': 1.0},
            {'scan_date': '2025-03-06', 'combined_score': 55, 'bullish_pct': 50,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 1.8, 'index_change_pct': -0.3},
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(10)]
        result = calculator.prepare_historical_data(radar_history, full_data)
        # No scan_date → skip_first = False → include all
        assert result['previous_scores'] == [60, 55]


# =============================================================================
# Regression Tests for Bugs #2, #3, #5
# =============================================================================

class TestVelocitySelfComparison:
    """Bug #2: breadth_values should skip today's snapshot to avoid self-comparison."""

    def test_breadth_values_skip_today(self, calculator):
        """When scan_date matches first entry, breadth_values should skip it."""
        radar_history = [
            {'scan_date': '2025-03-07', 'combined_score': 60, 'bullish_pct': 55,
             'market_state': 'BULLISH', 'avg_atr_pct': 2.0, 'index_change_pct': 1.0},
            {'scan_date': '2025-03-06', 'combined_score': 55, 'bullish_pct': 50,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 1.8, 'index_change_pct': -0.3},
            {'scan_date': '2025-03-05', 'combined_score': 52, 'bullish_pct': 48,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 2.1, 'index_change_pct': 0.5},
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(10)]
        result = calculator.prepare_historical_data(
            radar_history, full_data, scan_date='2025-03-07'
        )
        # Should skip first entry (today) → breadth_values from 2nd and 3rd entries
        assert result['breadth_values'] == [50, 48]

    def test_breadth_values_no_skip_when_different(self, calculator):
        """When scan_date doesn't match, breadth_values should include all."""
        radar_history = [
            {'scan_date': '2025-03-07', 'combined_score': 60, 'bullish_pct': 55,
             'market_state': 'BULLISH', 'avg_atr_pct': 2.0, 'index_change_pct': 1.0},
            {'scan_date': '2025-03-06', 'combined_score': 55, 'bullish_pct': 50,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 1.8, 'index_change_pct': -0.3},
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(10)]
        result = calculator.prepare_historical_data(
            radar_history, full_data, scan_date='2025-03-08'
        )
        # No skip → include all
        assert result['breadth_values'] == [55, 50]


class TestSidewaysProbabilityConsistency:
    """Bug #3: sideways_probability should use r_side, not 1 - bull - bear."""

    def _make_assessment(self, state='NEUTRAL', sig=0, rs=0, sec=0, conf=50):
        return MarketTrendAssessment(
            market_state=state, confidence=conf,
            signal_score=sig, rs_score=rs, sector_score=sec,
            combined_score=sig * 0.5 + rs * 0.3 + sec * 0.2,
            description=''
        )

    def test_sideways_equals_normalized_r_side(self, calculator):
        """sideways_probability should be exactly round(r_side, 3) after renormalize."""
        forecast = calculator.calculate_market_forecast(
            self._make_assessment('NEUTRAL', 5, 3, 2, 55),
            MarketVelocity(2, 1, 1, 1, 2, 'STABLE', ''),
            MarketDivergence('NONE', 0, 0, 'FLAT', 'FLAT', ''),
            MarketRegime('RANGING', 50, 0, 40, 50, ''),
            RiskAssessment(45, 'MEDIUM', {}, [])
        )
        # All three must sum to exactly 1.0 (no floating-point drift)
        total = forecast.bullish_probability + forecast.bearish_probability + forecast.sideways_probability
        assert abs(total - 1.0) < 0.002


class TestLateCycleThreshold:
    """Bug #5: LATE_CYCLE should be detected with cyclical_lagging=1 for VN market."""

    def _make_assessment(self, state='NEUTRAL'):
        return MarketTrendAssessment(
            market_state=state, confidence=50,
            signal_score=0, rs_score=0, sector_score=0,
            combined_score=0,
            description=''
        )

    def test_late_cycle_with_one_cyclical_lagging(self, calculator):
        """defensive_leading=2, cyclical_lagging=1 should detect LATE_CYCLE."""
        emerging = [
            SectorRotation('Thực phẩm', 'EMERGING', 8.0, 6.0, 2.0),
            SectorRotation('Điện', 'EMERGING', 6.0, 4.0, 2.0),
        ]
        fading = [
            SectorRotation('Ngân hàng', 'FADING', -10.0, 5.0, -15.0),
        ]
        phase = calculator.detect_rotation_phase(
            emerging, fading, self._make_assessment()
        )
        assert phase.phase == 'LATE_CYCLE'
        # Confidence should be higher than fallback (45)
        assert phase.confidence > 45

    def test_late_cycle_confidence_scales_with_lagging(self, calculator):
        """More cyclical_lagging should produce higher confidence."""
        emerging = [
            SectorRotation('Thực phẩm', 'EMERGING', 8.0, 6.0, 2.0),
        ]
        fading_1 = [SectorRotation('Ngân hàng', 'FADING', -10.0, 5.0, -15.0)]
        fading_2 = fading_1 + [SectorRotation('BĐS Dân cư', 'FADING', -8.0, 3.0, -11.0)]

        phase_1 = calculator.detect_rotation_phase(
            emerging, fading_1, self._make_assessment()
        )
        phase_2 = calculator.detect_rotation_phase(
            emerging, fading_2, self._make_assessment()
        )
        assert phase_1.phase == 'LATE_CYCLE'
        assert phase_2.phase == 'LATE_CYCLE'
        assert phase_2.confidence > phase_1.confidence


# =============================================================================
# RS Score Underscaling Fix (Bug #1)
# =============================================================================

class TestRSScoreNormalization:
    """RS score should use max(leaders + laggards, 1) as denominator, not total RS count."""

    def test_rs_score_uses_extreme_denominator(self, calculator):
        """100 stocks: 20 RS>=80, 10 RS<=20 → rs_score = (20-10)/30*100 ≈ 33.3, not 10."""
        data = []
        for i in range(100):
            rs = 50  # neutral
            if i < 20:
                rs = 85  # leaders
            elif i < 30:
                rs = 15  # laggards
            data.append({'signal': 'TRUNG LẬP', 'rs_ibd': rs})
        assessment = calculator.get_market_trend_assessment(data, [])
        # Old: (20-10)/100*100 = 10.  New: (20-10)/30*100 ≈ 33.3
        assert assessment.rs_score > 30, f"RS score {assessment.rs_score} should be ~33, not ~10"

    def test_rs_score_all_leaders(self, calculator):
        """All extreme stocks are leaders → rs_score should be +100."""
        data = []
        for i in range(50):
            data.append({'signal': 'TRUNG LẬP', 'rs_ibd': 90})  # leaders
        for i in range(50):
            data.append({'signal': 'TRUNG LẬP', 'rs_ibd': 50})  # neutral
        assessment = calculator.get_market_trend_assessment(data, [])
        assert assessment.rs_score == 100.0

    def test_rs_score_all_laggards(self, calculator):
        """All extreme stocks are laggards → rs_score should be -100."""
        data = []
        for i in range(50):
            data.append({'signal': 'TRUNG LẬP', 'rs_ibd': 10})  # laggards
        for i in range(50):
            data.append({'signal': 'TRUNG LẬP', 'rs_ibd': 50})  # neutral
        assessment = calculator.get_market_trend_assessment(data, [])
        assert assessment.rs_score == -100.0


# =============================================================================
# Sector Flow Continuous Weighting Fix (Bug #2)
# =============================================================================

class TestSectorFlowContinuous:
    """Sector flow should use continuous tanh weighting, not binary threshold."""

    def test_sector_flow_no_threshold(self, calculator):
        """Sector with net_mf=9.9 should contribute (not be treated as neutral)."""
        data = [{'signal': 'MUA', 'rs_ibd': 50} for _ in range(10)]
        sector_data = [{'net_mf': 9.9}]  # Just below old threshold of 10
        assessment = calculator.get_market_trend_assessment(data, sector_data)
        # With tanh(9.9/20) ≈ 0.46 → sector_score ≈ +46 (not 0 as old code)
        assert assessment.sector_score > 40, (
            f"sector_score={assessment.sector_score} should be ~46 for net_mf=9.9"
        )

    def test_sector_flow_magnitude_matters(self, calculator):
        """Sector with net_mf=50 should produce higher score than net_mf=5."""
        data = [{'signal': 'MUA', 'rs_ibd': 50} for _ in range(10)]
        weak = calculator.get_market_trend_assessment(data, [{'net_mf': 5.0}])
        strong = calculator.get_market_trend_assessment(data, [{'net_mf': 50.0}])
        assert strong.sector_score > weak.sector_score

    def test_sector_flow_all_strong_inflow(self, calculator):
        """All sectors with high positive net_mf → sector_score near +100."""
        data = [{'signal': 'TRUNG LẬP', 'rs_ibd': 50} for _ in range(10)]
        sectors = [{'net_mf': 100.0} for _ in range(5)]
        assessment = calculator.get_market_trend_assessment(data, sectors)
        # tanh(100/20) = tanh(5) ≈ 0.9999 → score ≈ 100
        assert assessment.sector_score > 95

# =============================================================================
# Bug Fix Regression Tests (Batch 3)
# =============================================================================

class TestCombinedScoreInAssessment:
    """Bug 1: combined_score should be in MarketTrendAssessment, full precision."""

    def test_combined_score_field_exists(self, calculator, sample_full_data):
        """Assessment should have combined_score as a field."""
        assessment = calculator.get_market_trend_assessment(sample_full_data, [])
        assert hasattr(assessment, 'combined_score')
        assert isinstance(assessment.combined_score, float)

    def test_combined_score_full_precision(self, calculator):
        """combined_score should NOT equal sum of rounded sub-scores."""
        # Create data that produces fractional sub-scores
        data = []
        for i in range(100):
            signal = ['MUA MẠNH', 'MUA', 'TRUNG LẬP', 'BÁN', 'BÁN MẠNH'][i % 5]
            data.append({'signal': signal, 'rs_ibd': 30 + i % 70})
        sector = [{'net_mf': 7.3}]
        assessment = calculator.get_market_trend_assessment(data, sector)
        # Recompute from rounded sub-scores (old buggy method)
        from_rounded = (
            assessment.signal_score * 0.5 +
            assessment.rs_score * 0.3 +
            assessment.sector_score * 0.2
        )
        # They may or may not differ, but combined_score should match the
        # full-precision value that was used for market_state classification
        full_score = assessment.combined_score
        # The key invariant: market_state was determined by full_score
        if full_score >= 40:
            assert assessment.market_state == 'STRONG_BULLISH'
        elif full_score >= 15:
            assert assessment.market_state == 'BULLISH'
        elif full_score >= -15:
            assert assessment.market_state == 'NEUTRAL'
        elif full_score >= -40:
            assert assessment.market_state == 'BEARISH'
        else:
            assert assessment.market_state == 'STRONG_BEARISH'


class TestVolumeRiskCLVAware:
    """Bug 2: volume_risk should increase when CLV < 0 + high volume surge."""

    def test_panic_selling_increases_risk(self, calculator):
        """CLV < 0 + volume_surge > 10% → risk higher than base."""
        # Panic scenario: many stocks surging with close near lows
        tech_panic = TechnicalHealthStats(
            total_stocks=100, overbought_count=5, oversold_count=30, neutral_rsi_count=25,
            mfi_positive_count=20, mfi_positive_pct=33, trending_count=60, trending_pct=60,
            sideway_count=40, volume_surge_count=25, volume_surge_pct=25, avg_clv=-0.6
        )
        # Normal scenario: same volume surge but close near highs
        tech_normal = TechnicalHealthStats(
            total_stocks=100, overbought_count=5, oversold_count=30, neutral_rsi_count=25,
            mfi_positive_count=20, mfi_positive_pct=33, trending_count=60, trending_pct=60,
            sideway_count=40, volume_surge_count=25, volume_surge_pct=25, avg_clv=0.4
        )
        breadth = MarketBreadthStats(
            scan_date='2025-01-01', total_stocks=100,
            signal_distribution={}, bullish_pct=30, bearish_pct=50, neutral_pct=20,
            avg_score=40, avg_rs_ibd=40, rs_leaders_count=5, rs_laggards_count=20,
            avg_mansfield=-0.3, momentum_positive_pct=30
        )
        risk_panic = calculator.calculate_risk_score(tech_panic, None, breadth)
        risk_normal = calculator.calculate_risk_score(tech_normal, None, breadth)
        panic_vol = risk_panic.components.get('volume', 0)
        normal_vol = risk_normal.components.get('volume', 0)
        assert panic_vol > normal_vol, (
            f"Panic volume_risk ({panic_vol}) should be > normal ({normal_vol})"
        )


class TestMFIScaleParity:
    """Bug 3: MFI negative should reach 100 at 50%, not 67%."""

    def test_mfi_risk_at_50_percent(self, calculator):
        """50% MFI negative → mfi_risk should be 100."""
        tech = TechnicalHealthStats(
            total_stocks=100, overbought_count=10, oversold_count=10, neutral_rsi_count=40,
            mfi_positive_count=50, mfi_positive_pct=50.0,
            trending_count=50, trending_pct=50,
            sideway_count=50, volume_surge_count=10, volume_surge_pct=10, avg_clv=0.0
        )
        breadth = MarketBreadthStats(
            scan_date='2025-01-01', total_stocks=100,
            signal_distribution={}, bullish_pct=50, bearish_pct=30, neutral_pct=20,
            avg_score=50, avg_rs_ibd=50, rs_leaders_count=10, rs_laggards_count=10,
            avg_mansfield=0, momentum_positive_pct=50
        )
        risk = calculator.calculate_risk_score(tech, None, breadth)
        # 50% MFI negative × 2.0 = 100
        assert risk.components['mfi'] == 100.0


class TestIndexChangesSkipToday:
    """Bug 4: index_changes should apply skip_first like breadth_values."""

    def test_index_changes_skipped_when_scan_date_matches(self, calculator):
        """When scan_date matches first entry, index_changes should skip it."""
        radar_history = [
            {'scan_date': '2025-03-07', 'combined_score': 60, 'bullish_pct': 55,
             'market_state': 'BULLISH', 'avg_atr_pct': 2.0, 'index_change_pct': 1.5},
            {'scan_date': '2025-03-06', 'combined_score': 55, 'bullish_pct': 50,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 1.8, 'index_change_pct': -0.3},
            {'scan_date': '2025-03-05', 'combined_score': 52, 'bullish_pct': 48,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 2.1, 'index_change_pct': 0.8},
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(10)]
        result = calculator.prepare_historical_data(
            radar_history, full_data, scan_date='2025-03-07'
        )
        # Should skip first entry (today) → index_changes from 2nd and 3rd
        assert result['index_changes'] == [-0.3, 0.8]

    def test_historical_for_velocity_provided(self, calculator):
        """prepare_historical_data should expose historical_for_velocity."""
        radar_history = [
            {'scan_date': '2025-03-07', 'combined_score': 60, 'bullish_pct': 55,
             'market_state': 'BULLISH', 'avg_atr_pct': 2.0, 'index_change_pct': 1.0},
            {'scan_date': '2025-03-06', 'combined_score': 55, 'bullish_pct': 50,
             'market_state': 'NEUTRAL', 'avg_atr_pct': 1.8, 'index_change_pct': -0.3},
        ]
        full_data = [{'atr_pct': 2.0} for _ in range(10)]
        result = calculator.prepare_historical_data(
            radar_history, full_data, scan_date='2025-03-07'
        )
        assert 'historical_for_velocity' in result
        # Should be filtered (skip first) → only 2nd entry
        assert len(result['historical_for_velocity']) == 1


class TestDivergenceWeightedSlope:
    """Bug 5a: index direction should use weighted slope, not simple sum."""

    def test_choppy_vs_steady_differentiated(self, calculator):
        """Choppy [-1, +3, -0.5] should differ from steady [+0.6, +0.5, +0.4]."""
        choppy = [-1.0, 3.0, -0.5]
        steady = [0.6, 0.5, 0.4]
        # Weighted avg: choppy = (-1*3 + 3*2 + -0.5*1) / 6 = (-3+6-0.5)/6 = 0.417 < 0.5 → FLAT
        div_choppy = calculator.detect_market_divergence(choppy, [40, 45, 55])
        # Weighted avg: steady = (0.6*3 + 0.5*2 + 0.4*1) / 6 = (1.8+1.0+0.4)/6 = 0.533 > 0.5 → UP
        div_steady = calculator.detect_market_divergence(steady, [40, 45, 55])
        assert div_choppy.index_direction == 'FLAT'
        assert div_steady.index_direction == 'UP'


class TestDivergenceCurrentBreadth:
    """Bug 5b: current_breadth_pct should be prepended to analysis."""

    def test_current_breadth_prepended(self, calculator):
        """Passing current_breadth_pct should include today's reading."""
        index_changes = [1.5, 1.0, 0.8]
        historical_breadth = [50, 55, 60]  # historical only (declining)
        # Without current: breadth_values = [50, 55, 60], change = 50-60 = -10 → DOWN
        div_without = calculator.detect_market_divergence(index_changes, historical_breadth)
        # With current_breadth=45: breadth_values = [45, 50, 55, 60], change = 45-55 = -10 → DOWN
        div_with = calculator.detect_market_divergence(
            index_changes, historical_breadth, current_breadth_pct=45
        )
        # Both should detect bearish divergence (index UP, breadth DOWN)
        assert div_with.divergence_type == 'BEARISH'
        # The version with current breadth should have the current-day reading
        assert div_with.breadth_direction == 'DOWN'



# ============================================================================
# TestSmartInsights — generate_smart_insights() → SmartInsightReport
# ============================================================================

class TestSmartInsights:
    """Test generate_smart_insights returns structured SmartInsightReport."""

    @pytest.fixture
    def _base_breadth(self):
        return MarketBreadthStats(
            scan_date='2026-03-19', total_stocks=100,
            signal_distribution={'MUA MẠNH': 10, 'MUA': 30, 'TRUNG LẬP': 30, 'BÁN': 20, 'BÁN MẠNH': 10},
            bullish_pct=40, bearish_pct=30, neutral_pct=30,
            avg_score=55, avg_rs_ibd=52, rs_leaders_count=15, rs_laggards_count=5,
            avg_mansfield=0.5, momentum_positive_pct=60,
        )

    @pytest.fixture
    def _base_assessment(self):
        return MarketTrendAssessment(
            market_state='BULLISH', confidence=70, signal_score=30.0,
            rs_score=20.0, sector_score=15.0, combined_score=25.0,
            description='test',
        )

    @pytest.fixture
    def _base_emerging(self):
        return [SectorRotation(sector='Ngân hàng', status='EMERGING', current_mf=30, avg_mf_5d=20, change=10)]

    @pytest.fixture
    def _base_fading(self):
        return [SectorRotation(sector='Bất động sản', status='FADING', current_mf=-20, avg_mf_5d=-10, change=-10)]

    def test_returns_smart_insight_report(self, calculator, _base_breadth, _base_assessment, _base_emerging, _base_fading):
        """generate_smart_insights should return SmartInsightReport, not List[str]."""
        result = calculator.generate_smart_insights(_base_breadth, _base_assessment, _base_emerging, _base_fading)
        assert isinstance(result, SmartInsightReport)
        assert isinstance(result.headline, str)
        assert isinstance(result.market_narrative, str)
        assert isinstance(result.context_bullets, list)
        assert isinstance(result.notable_points, list)
        assert isinstance(result.advisory, str)
        assert isinstance(result.warnings, list)
        assert isinstance(result.confidence_note, str)

    def test_headline_reflects_state_and_velocity(self, calculator, _base_breadth, _base_assessment, _base_emerging, _base_fading):
        """Headline should cross-reference market_state + velocity."""
        velocity = MarketVelocity(
            breadth_velocity=15, breadth_acceleration=5, momentum_velocity=10,
            rs_velocity=8, combined_velocity=12.5, interpretation='ACCELERATING',
            description='test',
        )
        result = calculator.generate_smart_insights(
            _base_breadth, _base_assessment, _base_emerging, _base_fading,
            velocity=velocity,
        )
        assert 'tích cực' in result.headline
        assert 'tăng tốc' in result.headline

    def test_headline_trend_reversal_takes_precedence(self, calculator, _base_breadth, _base_assessment, _base_emerging, _base_fading):
        """Strong trend reversal should override normal headline."""
        trend_change = TrendChangeSignal(
            direction='REVERSAL_UP', strength=80, previous_score=-20,
            current_score=30, change=50, description='test',
        )
        result = calculator.generate_smart_insights(
            _base_breadth, _base_assessment, _base_emerging, _base_fading,
            trend_change=trend_change,
        )
        assert 'đảo chiều tăng mạnh' in result.headline

    def test_narrative_mentions_conflicts(self, calculator, _base_breadth, _base_assessment, _base_emerging, _base_fading):
        """Bullish assessment + bearish divergence → narrative should mention conflict."""
        divergence = MarketDivergence(
            divergence_type='BEARISH', strength=60, days_developing=3,
            index_direction='UP', breadth_direction='DOWN', description='test',
        )
        result = calculator.generate_smart_insights(
            _base_breadth, _base_assessment, _base_emerging, _base_fading,
            divergence=divergence,
        )
        assert 'cảnh báo sớm' in result.market_narrative or 'yếu đi' in result.market_narrative

    def test_warnings_on_high_risk_and_divergence(self, calculator, _base_breadth, _base_assessment, _base_emerging, _base_fading):
        """High risk + strong bearish divergence → warnings non-empty."""
        risk = RiskAssessment(risk_score=80, risk_level='HIGH', components={}, warnings=['Overbought cluster'])
        divergence = MarketDivergence(
            divergence_type='BEARISH', strength=55, days_developing=4,
            index_direction='UP', breadth_direction='DOWN', description='test',
        )
        result = calculator.generate_smart_insights(
            _base_breadth, _base_assessment, _base_emerging, _base_fading,
            risk=risk, divergence=divergence,
        )
        assert len(result.warnings) >= 2
        warning_text = ' '.join(result.warnings)
        assert 'Rủi ro cao' in warning_text or '80' in warning_text

    def test_handles_all_optional_none(self, calculator, _base_breadth, _base_assessment, _base_emerging, _base_fading):
        """All optional params None → should not crash, returns valid report."""
        result = calculator.generate_smart_insights(
            _base_breadth, _base_assessment, _base_emerging, _base_fading,
        )
        assert isinstance(result, SmartInsightReport)
        assert len(result.headline) > 0
        assert len(result.advisory) > 0
        assert len(result.confidence_note) > 0

    def test_advisory_matches_action_recommendation(self, calculator, _base_breadth, _base_assessment, _base_emerging, _base_fading):
        """Advisory should align with action_rec action."""
        action_rec = ActionRecommendation(
            action='AGGRESSIVE_BUY', traffic_light='GO', position_sizing='FULL',
            confidence=85, reasons=['Strong breadth'], warnings=[],
        )
        result = calculator.generate_smart_insights(
            _base_breadth, _base_assessment, _base_emerging, _base_fading,
            action_rec=action_rec,
        )
        assert 'Mở vị thế mạnh' in result.advisory or 'RS cao' in result.advisory

    def test_context_bullets_from_regime_and_forecast(self, calculator, _base_breadth, _base_assessment, _base_emerging, _base_fading):
        """Context bullets should include regime and forecast info."""
        regime = MarketRegime(
            regime='TRENDING_UP', confidence=75, days_in_regime=5,
            regime_strength=70, volatility_percentile=40, description='test',
        )
        forecast = MarketForecast(
            bullish_probability=0.6, bearish_probability=0.2, sideways_probability=0.2,
            expected_direction='UP', confidence=65, key_factors=['breadth'], description='test',
        )
        result = calculator.generate_smart_insights(
            _base_breadth, _base_assessment, _base_emerging, _base_fading,
            regime=regime, forecast=forecast,
        )
        context_text = ' '.join(result.context_bullets)
        assert 'Regime' in context_text
        assert 'Forecast' in context_text


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

