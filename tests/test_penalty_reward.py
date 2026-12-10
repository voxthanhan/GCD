#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for PenaltyRewardEngine

Tests all penalty/reward adjustment logic extracted from screener._compute_score()
"""

import pytest
from core.data.penalty_reward import (
    PenaltyRewardEngine, PenaltyRewardContext, get_penalty_reward_engine
)


class TestPenaltyRewardContext:
    """Test context dataclass creation"""
    
    def test_default_context(self):
        """Test default context values"""
        ctx = PenaltyRewardContext()
        assert ctx.z_poc == 0.0
        assert ctx.extension_dir == 'NEUTRAL'
        assert ctx.trend_score == 50.0
        assert ctx.rs_ibd == 50
        assert ctx.leader_status == 'NEUTRAL'
    
    def test_custom_context(self):
        """Test custom context values"""
        ctx = PenaltyRewardContext(
            z_poc=2.0,
            extension_dir='UPSIDE',
            rs_ibd=90,
            mansfield_rs=5.0,
            mansfield_slope=0.5
        )
        assert ctx.z_poc == 2.0
        assert ctx.extension_dir == 'UPSIDE'
        assert ctx.rs_ibd == 90


class TestEngineInitialization:
    """Test engine initialization and config loading"""
    
    def test_singleton_instance(self):
        """Test singleton pattern"""
        engine1 = get_penalty_reward_engine()
        engine2 = get_penalty_reward_engine()
        assert engine1 is engine2
    
    def test_default_config(self):
        """Test default config loaded"""
        engine = PenaltyRewardEngine()
        assert 'extension' in engine.config
        assert 'rs_penalty_reduction' in engine.config
        assert 'leadership' in engine.config


class TestExtensionAdjustment:
    """Test upside/downside extension penalty/bonus"""
    
    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()
    
    def test_no_extension_no_adjustment(self, engine):
        """No extension (z=0) = no adjustment"""
        ctx = PenaltyRewardContext(z_poc=0.0, extension_dir='NEUTRAL')
        score, breakdown = engine.compute_all_adjustments(ctx, 65.0)
        ext_adj = breakdown['extension']['final_adjustment']
        assert ext_adj == 0.0
    
    def test_upside_extension_penalty(self, engine):
        """High z-score upside = penalty"""
        ctx = PenaltyRewardContext(
            z_poc=2.5,
            extension_dir='UPSIDE',
            trend_score=50,  # Not strong uptrend
            msb_type='NONE',
            volume_ratio=1.0,
            adx=20
        )
        score, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        ext_adj = breakdown['extension']['final_adjustment']
        assert ext_adj < 0, "Upside extension should cause penalty"
    
    def test_downside_extension_bonus(self, engine):
        """Low z-score downside = bonus"""
        ctx = PenaltyRewardContext(
            z_poc=-2.5,
            extension_dir='DOWNSIDE',
            trend_score=50,  # Not strong downtrend
            msb_type='NONE',
            volume_ratio=1.0,
            adx=20
        )
        score, breakdown = engine.compute_all_adjustments(ctx, 40.0)
        ext_adj = breakdown['extension']['final_adjustment']
        assert ext_adj > 0, "Downside extension should give bonus"
    
    def test_strong_uptrend_skips_penalty(self, engine):
        """Strong uptrend should skip extension penalty"""
        ctx = PenaltyRewardContext(
            z_poc=2.5,
            extension_dir='UPSIDE',
            trend_score=75,
            msb_type='BULLISH',
            volume_ratio=2.0,
            adx=30
        )
        score, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        ext_adj = breakdown['extension']['final_adjustment']
        assert ext_adj == 0.0, "Strong uptrend should skip penalty"
        assert breakdown['extension']['skip_reason'] == 'strong_uptrend'
    
    def test_demand_zone_skips_penalty(self, engine):
        """High zone_test_score in demand zone should skip penalty"""
        ctx = PenaltyRewardContext(
            z_poc=2.0,
            extension_dir='UPSIDE',
            current_zone='DEMAND',
            zone_test_score=80,
            trend_score=50,
            msb_type='NONE'
        )
        score, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        assert breakdown['extension']['skip_reason'] == 'demand_zone_high_test'
    
    def test_lvn_reduces_penalty(self, engine):
        """Liquidity void should reduce penalty"""
        z_threshold = engine.config['extension']['upside']['z_threshold']
        z_poc = max(2.0, z_threshold + 0.5)
        base_ctx = PenaltyRewardContext(
            z_poc=z_poc,
            extension_dir='UPSIDE',
            trend_score=50,
            msb_type='NONE',
            in_liquidity_void=False
        )
        lvn_ctx = PenaltyRewardContext(
            z_poc=z_poc,
            extension_dir='UPSIDE',
            trend_score=50,
            msb_type='NONE',
            in_liquidity_void=True
        )
        
        _, base_breakdown = engine.compute_all_adjustments(base_ctx, 70.0)
        _, lvn_breakdown = engine.compute_all_adjustments(lvn_ctx, 70.0)
        
        base_penalty = abs(base_breakdown['extension']['final_adjustment'])
        lvn_penalty = abs(lvn_breakdown['extension']['final_adjustment'])
        
        assert lvn_penalty < base_penalty, "LVN should reduce penalty"


class TestRSPenaltyReduction:
    """Test RS-based penalty reduction for leaders"""
    
    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()
    
    def test_super_leader_70pct_reduction(self, engine):
        """Super leader gets configured RS penalty reduction."""
        expected_factor = engine.config['rs_penalty_reduction']['super_leader']['penalty_factor']
        ctx = PenaltyRewardContext(
            z_poc=2.0,
            extension_dir='UPSIDE',
            leader_status='SUPER_LEADER',
            rs_ibd=90,
            mansfield_rs=5.0,
            mansfield_slope=0.5
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        assert breakdown['rs_status'] == 'SUPER_LEADER'
        assert breakdown['rs_penalty_factor'] == pytest.approx(expected_factor)
        assert 0.0 < breakdown['rs_penalty_factor'] < 1.0
    
    def test_leader_50pct_reduction(self, engine):
        """Leader gets configured RS penalty reduction."""
        expected_factor = engine.config['rs_penalty_reduction']['leader']['penalty_factor']
        ctx = PenaltyRewardContext(
            leader_status='LEADER',
            rs_ibd=75,
            mansfield_rs=3.0,
            mansfield_slope=0
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        assert breakdown['rs_status'] == 'LEADER'
        assert breakdown['rs_penalty_factor'] == pytest.approx(expected_factor)
        assert 0.0 < breakdown['rs_penalty_factor'] < 1.0
    
    def test_outperformer_25pct_reduction(self, engine):
        """Outperformer gets 25% penalty reduction"""
        ctx = PenaltyRewardContext(
            leader_status='OUTPERFORMER',
            rs_ibd=55,
            mansfield_rs=2.0
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        assert breakdown['rs_status'] == 'OUTPERFORMER'
        assert breakdown['rs_penalty_factor'] == 0.75
    
    def test_full_penalty_when_very_extended(self, engine):
        """Very extended (z>2.5) = full penalty regardless of RS"""
        ctx = PenaltyRewardContext(
            z_poc=3.0,  # Very extended
            extension_dir='UPSIDE',
            rs_ibd=90,
            mansfield_rs=5.0,
            mansfield_slope=0.5,
            trend_score=50,
            msb_type='NONE'
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        # RS reduction should not be applied
        assert not breakdown['extension'].get('rs_reduction_applied', True)


class TestIndustryAdjustment:
    """Test industry flow multiplier and veto"""
    
    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()
    
    def test_strong_positive_flow_boosts(self, engine):
        """Strong positive industry flow should boost score"""
        ctx = PenaltyRewardContext(
            industry_flow=25,
            industry_trend=10
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['industry_multiplier']['multiplier'] > 1.0
    
    def test_strong_negative_flow_reduces(self, engine):
        """Strong negative industry flow should reduce score"""
        ctx = PenaltyRewardContext(
            industry_flow=-25,
            industry_trend=-10
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['industry_multiplier']['multiplier'] < 1.0
    
    def test_weak_flow_no_adjustment(self, engine):
        """Weak flow (|flow| < threshold) = no adjustment"""
        ctx = PenaltyRewardContext(industry_flow=3)
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['industry_multiplier']['multiplier'] == 1.0
    
    def test_industry_veto(self, engine):
        """Strong negative flow + falling POC = extra penalty"""
        ctx = PenaltyRewardContext(
            industry_flow=-25,
            poc_slope=-0.8
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['industry_veto']['final_penalty'] < 0
    
    def test_diverged_positive_flow_negative_trend_dampens(self, engine):
        """Regression: diverged flow+ trend- must dampen (mult < 1.0), not boost"""
        ctx = PenaltyRewardContext(
            industry_flow=30,
            industry_trend=-10
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        mult = breakdown['industry_multiplier']['multiplier']
        assert mult < 1.0, f"Diverged flow+ trend- should dampen, got {mult}"
        assert breakdown['industry_multiplier']['type'] == 'diverged'
    
    def test_diverged_negative_flow_positive_trend_dampens(self, engine):
        """Regression: diverged flow- trend+ must dampen (mult > 1.0 or closer to 1.0)"""
        ctx = PenaltyRewardContext(
            industry_flow=-30,
            industry_trend=10
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        mult = breakdown['industry_multiplier']['multiplier']
        assert mult > 1.0, f"Diverged flow- trend+ should counter-dampen, got {mult}"
        assert breakdown['industry_multiplier']['type'] == 'diverged'
    
    def test_no_trend_uses_no_trend_type(self, engine):
        """Regression: industry_trend=0 should classify as 'no_trend', not 'diverged'"""
        ctx = PenaltyRewardContext(
            industry_flow=30,
            industry_trend=0
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['industry_multiplier']['type'] == 'no_trend', \
            f"Expected 'no_trend', got '{breakdown['industry_multiplier']['type']}'"
    
    def test_diverged_multiplier_closer_to_neutral_than_aligned(self, engine):
        """Regression: diverged effect should be weaker than aligned"""
        ctx_aligned = PenaltyRewardContext(industry_flow=30, industry_trend=10)
        ctx_diverged = PenaltyRewardContext(industry_flow=30, industry_trend=-10)
        _, bd_aligned = engine.compute_all_adjustments(ctx_aligned, 60.0)
        _, bd_diverged = engine.compute_all_adjustments(ctx_diverged, 60.0)
        aligned_dist = abs(bd_aligned['industry_multiplier']['multiplier'] - 1.0)
        diverged_dist = abs(bd_diverged['industry_multiplier']['multiplier'] - 1.0)
        assert diverged_dist < aligned_dist, \
            f"Diverged effect ({diverged_dist:.4f}) should be smaller than aligned ({aligned_dist:.4f})"


class TestLeadershipMultiplier:
    """Test leadership bonus multiplier"""
    
    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()
    
    def test_super_leader_gets_bonus(self, engine):
        """Super leader with high score gets bonus multiplier"""
        ctx = PenaltyRewardContext(
            leader_status='SUPER_LEADER',
            leadership_score=80
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['leadership_multiplier']['total_multiplier'] > 1.0
    
    def test_laggard_no_bonus(self, engine):
        """Laggard gets no leadership bonus"""
        ctx = PenaltyRewardContext(
            leader_status='LAGGARD',
            leadership_score=30
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['leadership_multiplier']['leadership_bonus'] == 0.0
    
    def test_breakout_bonus(self, engine):
        """Early breakout with high confidence gets bonus"""
        ctx = PenaltyRewardContext(
            leader_status='LEADER',
            leadership_score=70,
            is_early_breakout=True,
            breakout_confidence=80
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['leadership_multiplier']['breakout_bonus'] > 0
    
    def test_breakout_excluded_for_laggard(self, engine):
        """Laggard doesn't get breakout bonus"""
        ctx = PenaltyRewardContext(
            leader_status='LAGGARD',
            is_early_breakout=True,
            breakout_confidence=90
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['leadership_multiplier']['breakout_bonus'] == 0.0


class TestEntryAdjustment:
    """Test entry quality adjustments"""
    
    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()
    
    def test_good_entry_zone_bonus(self, engine):
        """Good entry zone (score >= 70) gets bonus"""
        ctx = PenaltyRewardContext(entry_zone_score=85)
        score, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['entry_adjustment']['zone_adjustment'] > 0
    
    def test_poor_entry_zone_penalty(self, engine):
        """Poor entry zone (score <= 35) gets penalty"""
        ctx = PenaltyRewardContext(entry_zone_score=20)
        score, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['entry_adjustment']['zone_adjustment'] < 0
    
    def test_pullback_entry_bonus(self, engine):
        """Quality pullback entry gets bonus"""
        ctx = PenaltyRewardContext(
            is_pullback_entry=True,
            pullback_quality=80
        )
        score, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['entry_adjustment']['pullback_adjustment'] > 0
    
    def test_low_quality_pullback_no_bonus(self, engine):
        """Low quality pullback doesn't get bonus"""
        ctx = PenaltyRewardContext(
            is_pullback_entry=True,
            pullback_quality=40  # Below threshold
        )
        score, breakdown = engine.compute_all_adjustments(ctx, 60.0)
        assert breakdown['entry_adjustment']['pullback_adjustment'] == 0


class TestScoreBounds:
    """Test score bounds (0-100)"""
    
    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()
    
    def test_score_never_below_zero(self, engine):
        """Score should never go below 0"""
        ctx = PenaltyRewardContext(
            z_poc=4.0,  # Very extended
            extension_dir='UPSIDE',
            industry_flow=-50,
            poc_slope=-1.0,
            entry_zone_score=10
        )
        score, _ = engine.compute_all_adjustments(ctx, 10.0)
        assert score >= 0
    
    def test_score_never_above_hundred(self, engine):
        """Score should never exceed 100"""
        ctx = PenaltyRewardContext(
            z_poc=-4.0,  # Very oversold
            extension_dir='DOWNSIDE',
            structure_bias='BULLISH',
            industry_flow=50,
            leader_status='SUPER_LEADER',
            leadership_score=100,
            is_early_breakout=True,
            breakout_confidence=100,
            entry_zone_score=100,
            is_pullback_entry=True,
            pullback_quality=100
        )
        score, _ = engine.compute_all_adjustments(ctx, 95.0)
        assert score <= 100


class TestConfluenceVeto:
    """Test confluence veto penalty"""
    
    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()
    
    def test_confluence_veto_applies(self, engine):
        """High Z + falling POC + no bullish MSB = veto penalty"""
        ctx = PenaltyRewardContext(
            z_poc=2.5,
            extension_dir='NEUTRAL',  # Won't trigger extension adj
            poc_slope=-0.8,
            msb_type='BEARISH',
            trend_score=50,
            volume_ratio=1.0,
            adx=20
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        assert breakdown['confluence_veto'] < 0
    
    def test_confluence_veto_skipped_for_strong_uptrend(self, engine):
        """Strong uptrend skips confluence veto"""
        ctx = PenaltyRewardContext(
            z_poc=2.5,
            poc_slope=-0.8,
            msb_type='BULLISH',
            trend_score=75,
            volume_ratio=2.0,
            adx=30
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        assert breakdown['confluence_veto'] == 0


class TestEntryStackingCap:
    """Regression test: Bug 1 - prevent double-counting entry stacking"""

    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()

    def test_entry_stacking_capped(self, engine):
        """Combined good_zone + pullback should be capped at combined_cap"""
        ctx = PenaltyRewardContext(
            entry_zone_score=90,
            is_pullback_entry=True,
            pullback_quality=90,
            momentum_score=75,
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        total_entry = breakdown['entry_adjustment']['total_adjustment']
        cap = engine.config['entry'].get('combined_cap', 12)
        assert total_entry <= cap, \
            f"Entry total {total_entry} exceeds cap {cap}"
        assert breakdown['entry_adjustment'].get('capped', False), \
            "Expected 'capped' flag to be True when both zone + pullback fire"

    def test_entry_no_cap_when_single_source(self, engine):
        """Single entry source (zone only, no pullback) should not be capped"""
        ctx = PenaltyRewardContext(
            entry_zone_score=80,
            is_pullback_entry=False,
        )
        _, breakdown = engine.compute_all_adjustments(ctx, 70.0)
        assert not breakdown['entry_adjustment'].get('capped', False), \
            "Should not cap when only one source fires"


class TestLeadershipOrderIndependence:
    """Regression test: Bug 2 - leadership bonus independent of industry penalty"""

    @pytest.fixture
    def engine(self):
        return PenaltyRewardEngine()

    def test_leadership_bonus_independent_of_industry(self, engine):
        """Leadership bonus should be the same regardless of industry penalty"""
        ctx_bad_ind = PenaltyRewardContext(
            leader_status='LEADER',
            leadership_score=80,
            industry_flow=-25,
            industry_trend=-10,
        )
        ctx_neutral = PenaltyRewardContext(
            leader_status='LEADER',
            leadership_score=80,
        )
        _, bd_bad = engine.compute_all_adjustments(ctx_bad_ind, 70.0)
        _, bd_neutral = engine.compute_all_adjustments(ctx_neutral, 70.0)

        bonus_bad = bd_bad['leadership_multiplier'].get('bonus_points', 0)
        bonus_neutral = bd_neutral['leadership_multiplier'].get('bonus_points', 0)
        assert bonus_bad == bonus_neutral, \
            f"Leadership bonus should be same regardless of industry: {bonus_bad} vs {bonus_neutral}"

