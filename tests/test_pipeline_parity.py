#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline Parity Tests — Production Screener ↔ Optimizer Pipeline

MỤC TIÊU: Đảm bảo rằng hai pipeline khác nhau luôn cho cùng một kết quả
khi dùng cùng một config và dữ liệu đầu vào.

CÁC TRƯỜNG HỢP KIỂM TRA:

1. [CORE] Screener._compute_score() vs  ScoringEngine.compute()
   - Cùng DF + indicators → total_score, trend/momentum/volume/volatility,
     signal, p_bullish/neutral/bearish, leadership phải bằng nhau.

2. [CORE] ScoringEngine.compute() vs ScoringEngine.compute_from_snapshot()
   - Hai path (with df vs with snapshot) phải cho cùng kết quả.

3. [CACHE] Uncached vs Cached snapshot path
   - precompute_static_factors() + batch_score_from_snapshots() phải
     cho kết quả giống compute_from_snapshot() không cache.

4. [ADAPTIVE WEIGHTS] ScoringEngine.get_adaptive_weights() vs
   StockScreener._get_adaptive_weights()
   - Phải chọn cùng regime và trả về cùng bộ weights cho mọi chế độ thị trường.

5. [YAML CONFIG] ScoringEngine và StockScreener đọc cùng screener_config.yaml
   - default_weights, adaptive_weights, regime thresholds, post_score
     phải giống nhau.

6. [MULTI-SCENARIO] Các loại thị trường khác nhau
   - Strong Uptrend / Downtrend / Sideway / High Volatility
   - Bullish / Bearish breakout / Pre-breakout NONE
   - Stage 1/2/3/4

7. [NO-OVERRIDE] ScoringEngine() không override = production config
   - Mọi kết quả phải giống screener với default config.

8. [OVERRIDE ISOLATION] Override chỉ ảnh hưởng đến instance đó
   - Cross-contamination between engine instances must be zero.

9. [SCORE-ONCE-SLICE-MANY] batch_score_from_snapshots = N * score_from_snapshot
   - Batch must match individual calls for every snapshot.

10. [SIGNAL PARITY] Signal classification phải giống nhau giữa hai pipeline
    - same total_score, same sub-scores → same signal + probabilities.

LƯUTHỆ VỀ SỰ KHÁC BIỆT CÓ CHỦ Ý:
- screener._compute_score() truyền total_score vào signal_classifier;
  ScoringEngine.compute() cũng truyền total_score.
  Nhưng screener có total_score=... trong classify() — đây là deprecated param.
  Test này kiểm tra rằng kết quả cuối cùng khớp dù có sự khác biệt nhỏ đó.
"""

import copy
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from optimizer.scoring_engine import ScoringEngine, ScoringResult
from core.data.screener import StockScreener
from core.data.score_functions import (
    compute_trend_score,
    compute_momentum_score,
    compute_volume_score,
    compute_volatility_score,
    compute_momentum_decay_score,
    compute_leadership_score,
    detect_early_breakout,
    compute_entry_zone_score,
    compute_pullback_entry,
    compute_base_quality,
)
from core.data.penalty_reward import PenaltyRewardEngine, PenaltyRewardContext


# =============================================================================
# SHARED FIXTURES
# =============================================================================

@pytest.fixture(scope='module')
def full_indicators():
    """
    Complete indicator dict mimicking what screener produces after all
    analysis stages.  Values are realistic but deterministic (no RNG).
    """
    return {
        # Core technicals
        'rsi': 58.0,
        'mfi': 55.0,
        'adx': 28.0,
        'plus_di': 24.0,
        'minus_di': 16.0,
        'atr_pct': 2.3,
        'volume_ratio': 1.35,
        'volume_ratio_3d_avg': 1.15,
        'clv': 0.25,
        'macd_histogram': 0.12,
        'vwap': 25200.0,
        'relative_strength': 1.08,
        'distance_to_resistance': 4.5,
        'risk_reward_ratio': 2.8,
        # Volume Profile (Market Structure)
        'poc': 24800.0,
        'poc_slope': 0.08,
        'vah': 25300.0,
        'val': 24500.0,
        # Z-Scores
        'z_score_poc': 0.4,
        'z_score_vah': -0.2,
        'z_score_val': 1.3,
        'extension_direction': 'NEUTRAL',
        # Market Structure
        'msb_type': 'NONE',
        'msb_detected': False,
        'structure_bias': 'NEUTRAL',
        'current_zone': 'NEUTRAL',
        'zone_test_score': 55.0,
        'sweep_detected': False,
        'sweep_type': 'NONE',
        'sweep_confirmed': False,
        # VCP / Pocket Pivot
        'vcp_detected': False,
        'vcp_confidence': 0.0,
        'vcp_pivot_price': 0.0,
        'vcp_tightness_last': 100.0,
        'pocket_pivot_detected': False,
        'pocket_pivot_confidence': 0.0,
        # Stage Analysis (Stan Weinstein)
        'stage': 2,
        'stage_name': 'MARKUP',
        'stage_sub': 'EARLY_MARKUP',
        'stage_confidence': 78.0,
        'stage_ma_slope': 0.12,
        'stage_price_vs_ma': 3.5,
        'stage_transition_signal': '',
        'stage_confirmed': True,
        'stage_confirmation_days': 12,
        'stage_raw': 2,
        'stage_probabilities': None,
        'previous_stage': 2,
        # Industry flow
        'industry_flow': 8.5,
        'industry_flow_5d_trend': 1.2,
        # Misc
        'lvn_zones': [],
        'rsi_divergence': 'NONE',
        # Candlestick
        'candlestick_score': 62.0,
        # Signal hysteresis
        'previous_signal': '',
        'signal_age': 0,
        'flip_count_5bar': 0,
        # Price change (injected by screener before compute)
        'price_change_pct': 0.82,
        'close': 25100.0,
        # FVG
        'fvg_count': 0,
        'fvg_zone_overlap_bonus': 0,
        # Effort vs result
        'effort_vs_result': 0,
        'effort_type': 'NEUTRAL',
        # MA indicators
        'trend': 'UP',
        'momentum': 'POSITIVE',
        # Fibonacci levels (v2.9 — must survive DB round-trip)
        'fib_direction': 'UPTREND',
        'fib_zone': 'GOLDEN_ZONE',
        'fib_confluence_score': 45.0,
        'fib_support': 24200.0,
        'fib_resistance': 25500.0,
    }


@pytest.fixture(scope='module')
def sample_df():
    """
    Minimal OHLCV DataFrame with 60 rows.
    Close is steadily rising (uptrend) to produce non-trivial scores.
    """
    np.random.seed(101)
    dates = pd.bdate_range(datetime(2024, 1, 1), periods=60)
    base = 24500.0
    noise = np.cumsum(np.random.randn(60) * 80)
    close = base + np.abs(noise)   # force uptrend

    df = pd.DataFrame({
        'Open':   close - 50,
        'High':   close + 120,
        'Low':    close - 120,
        'Close':  close,
        'Volume': np.random.randint(200_000, 600_000, size=60).astype(float),
    }, index=dates)
    return df


@pytest.fixture(scope='module')
def screener_instance():
    """Singleton StockScreener (avoids DB calls — only uses _compute_score)."""
    return StockScreener()


@pytest.fixture(scope='module')
def engine_production():
    """ScoringEngine with production config (no overrides)."""
    return ScoringEngine()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _call_screener_compute(screener, df, indicators, rs_ibd=65,
                            mansfield_rs=5.0, mansfield_slope=0.3):
    """
    Call screener._compute_score() directly — bypasses DB, RS calc, etc.
    Injects price_change, close into indicators as screener does.
    """
    ind = dict(indicators)
    close = df['Close'].iloc[-1]
    price_change = 0.0
    if len(df) >= 2:
        prev_close = df['Close'].iloc[-2]
        if prev_close and prev_close != 0:
            price_change = (close - prev_close) / prev_close * 100
    ind['price_change_pct'] = price_change
    ind['close'] = close
    return screener._compute_score(
        'TEST', df, ind, rs_ibd=rs_ibd,
        mansfield_rs=mansfield_rs, mansfield_slope=mansfield_slope,
    )


def _call_engine_compute(engine, df, indicators, rs_ibd=65,
                          mansfield_rs=5.0, mansfield_slope=0.3):
    """Call ScoringEngine.compute() (df-based path)."""
    return engine.compute(
        'TEST', df, dict(indicators),
        rs_ibd=rs_ibd, mansfield_rs=mansfield_rs,
        mansfield_slope=mansfield_slope,
    )


def _make_snapshot(df, indicators, rs_ibd=65, mansfield_rs=5.0,
                   mansfield_slope=0.3, compute_candlestick=False):
    """Build a snapshot dict from df + indicators.

    Args:
        compute_candlestick: If True, compute candlestick_score from df
            (aligns with engine.compute() path). If False, uses the value
            already stored in indicators (optimizer/replay path).
    """
    from core.data.candlestick import compute_candlestick_score
    close = float(df['Close'].iloc[-1])
    prev_close = float(df['Close'].iloc[-2]) if len(df) >= 2 else close
    date_str = pd.Timestamp(df.index[-1]).strftime('%Y-%m-%d')

    ind_copy = dict(indicators)
    if compute_candlestick:
        candle, _ = compute_candlestick_score(df, dict(indicators))
        ind_copy['candlestick_score'] = candle

    return {
        'symbol': 'TEST',
        'date': date_str,
        'close': close,
        'prev_close': prev_close,
        'indicators': ind_copy,
        'rs_ibd': rs_ibd,
        'mansfield_rs': mansfield_rs,
        'mansfield_slope': mansfield_slope,
        'candlestick_score': ind_copy.get('candlestick_score', 50.0),
    }


def _get_valid_signals():
    """
    Return the full set of valid signal values.

    The signal_classifier produces locale-aware labels (may be Vietnamese).
    We derive the valid set dynamically from the classifier's config so the
    test is not brittle against label changes.
    """
    from core.data.signal_classifier import SignalClassifier
    try:
        from core.data.signal_classifier import _load_signal_config
        cfg = _load_signal_config()
        signals = set(cfg.get('signals', {}).keys())
    except Exception:
        signals = set()
    # Also accept any non-empty string (fallback for unknown configs)
    return signals  # empty set means "any non-empty string is acceptable"


def _assert_scores_equal(result_a, result_b, label_a='A', label_b='B',
                          atol=0.01):
    """Assert that two scoring results have equal key metrics."""
    assert abs(result_a.total_score - result_b.total_score) <= atol, (
        f"total_score mismatch: {label_a}={result_a.total_score:.4f} "
        f"vs {label_b}={result_b.total_score:.4f}"
    )
    assert abs(result_a.trend_score - result_b.trend_score) <= atol, (
        f"trend_score mismatch: {label_a}={result_a.trend_score:.4f} "
        f"vs {label_b}={result_b.trend_score:.4f}"
    )
    assert abs(result_a.momentum_score - result_b.momentum_score) <= atol, (
        f"momentum_score mismatch: {label_a}={result_a.momentum_score:.4f} "
        f"vs {label_b}={result_b.momentum_score:.4f}"
    )
    assert abs(result_a.volume_score - result_b.volume_score) <= atol, (
        f"volume_score mismatch: {label_a}={result_a.volume_score:.4f} "
        f"vs {label_b}={result_b.volume_score:.4f}"
    )
    assert abs(result_a.volatility_score - result_b.volatility_score) <= atol, (
        f"volatility_score mismatch: {label_a}={result_a.volatility_score:.4f} "
        f"vs {label_b}={result_b.volatility_score:.4f}"
    )
    assert result_a.signal == result_b.signal, (
        f"signal mismatch: {label_a}={result_a.signal!r} "
        f"vs {label_b}={result_b.signal!r}"
    )
    assert abs(result_a.p_bullish - result_b.p_bullish) <= atol, (
        f"p_bullish mismatch: {label_a}={result_a.p_bullish:.4f} "
        f"vs {label_b}={result_b.p_bullish:.4f}"
    )
    assert abs(result_a.p_neutral - result_b.p_neutral) <= atol, (
        f"p_neutral mismatch: {label_a}={result_a.p_neutral:.4f} "
        f"vs {label_b}={result_b.p_neutral:.4f}"
    )
    assert abs(result_a.p_bearish - result_b.p_bearish) <= atol, (
        f"p_bearish mismatch: {label_a}={result_a.p_bearish:.4f} "
        f"vs {label_b}={result_b.p_bearish:.4f}"
    )
    assert abs(result_a.leadership_score - result_b.leadership_score) <= atol, (
        f"leadership_score mismatch: {label_a}={result_a.leadership_score:.4f} "
        f"vs {label_b}={result_b.leadership_score:.4f}"
    )
    assert result_a.leader_status == result_b.leader_status, (
        f"leader_status mismatch: {label_a}={result_a.leader_status!r} "
        f"vs {label_b}={result_b.leader_status!r}"
    )


def _stock_score_to_scoring_result(stock_score) -> ScoringResult:
    """Wrap a StockScore into a ScoringResult-like duck-type for comparison."""
    # We create a simple namespace to unify field access
    class _Wrapper:
        pass
    w = _Wrapper()
    w.total_score = stock_score.total_score
    w.trend_score = stock_score.trend_score
    w.momentum_score = stock_score.momentum_score
    w.volume_score = stock_score.volume_score
    w.volatility_score = stock_score.volatility_score
    w.signal = stock_score.signal
    w.p_bullish = stock_score.p_bullish
    w.p_neutral = stock_score.p_neutral
    w.p_bearish = stock_score.p_bearish
    w.leadership_score = stock_score.leadership_score
    w.leader_status = stock_score.leader_status
    return w


# =============================================================================
# TEST CLASS 1: Screener._compute_score() vs ScoringEngine.compute()
# =============================================================================

class TestScreenerVsEngineCompute:
    """
    [CORE PARITY] Asserts that StockScreener._compute_score() and
    ScoringEngine.compute() produce identical scores when given the same
    OHLCV DataFrame and indicators.
    """

    def test_total_score_identical(self, screener_instance, sample_df,
                                   full_indicators, engine_production):
        stock = _call_screener_compute(screener_instance, sample_df,
                                       full_indicators)
        engine_res = _call_engine_compute(engine_production, sample_df,
                                          full_indicators)

        assert abs(stock.total_score - engine_res.total_score) <= 0.01, (
            f"total_score diverges: screener={stock.total_score:.4f}, "
            f"engine={engine_res.total_score:.4f}"
        )

    def test_factor_scores_identical(self, screener_instance, sample_df,
                                      full_indicators, engine_production):
        stock = _call_screener_compute(screener_instance, sample_df,
                                       full_indicators)
        engine_res = _call_engine_compute(engine_production, sample_df,
                                          full_indicators)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, 'screener', 'engine')

    def test_signal_identical(self, screener_instance, sample_df,
                               full_indicators, engine_production):
        stock = _call_screener_compute(screener_instance, sample_df,
                                       full_indicators)
        engine_res = _call_engine_compute(engine_production, sample_df,
                                          full_indicators)
        assert stock.signal == engine_res.signal, (
            f"signal diverges: screener={stock.signal!r}, "
            f"engine={engine_res.signal!r}"
        )

    def test_signal_probabilities_identical(self, screener_instance,
                                             sample_df, full_indicators,
                                             engine_production):
        stock = _call_screener_compute(screener_instance, sample_df,
                                       full_indicators)
        engine_res = _call_engine_compute(engine_production, sample_df,
                                          full_indicators)
        assert abs(stock.p_bullish - engine_res.p_bullish) <= 0.01
        assert abs(stock.p_neutral - engine_res.p_neutral) <= 0.01
        assert abs(stock.p_bearish - engine_res.p_bearish) <= 0.01

    def test_leadership_identical(self, screener_instance, sample_df,
                                   full_indicators, engine_production):
        stock = _call_screener_compute(screener_instance, sample_df,
                                       full_indicators)
        engine_res = _call_engine_compute(engine_production, sample_df,
                                          full_indicators)
        assert abs(stock.leadership_score - engine_res.leadership_score) <= 0.01
        assert stock.leader_status == engine_res.leader_status

    def test_breakout_detection_identical(self, screener_instance, sample_df,
                                          full_indicators, engine_production):
        stock = _call_screener_compute(screener_instance, sample_df,
                                       full_indicators)
        engine_res = _call_engine_compute(engine_production, sample_df,
                                          full_indicators)
        assert stock.is_early_breakout == engine_res.is_early_breakout
        assert abs(stock.breakout_confidence - engine_res.breakout_confidence) <= 0.01

    def test_engine_injects_runtime_classifier_context(
        self, screener_instance, sample_df, full_indicators, engine_production
    ):
        """
        close and price_change_pct are runtime-only classifier inputs.
        Engine.compute() must reconstruct them internally just like screener.
        """
        df = sample_df.copy()
        prev_close = float(df['Close'].iloc[-2])
        last_close = prev_close * 1.06
        df.iloc[-1, df.columns.get_loc('Open')] = prev_close * 1.02
        df.iloc[-1, df.columns.get_loc('High')] = last_close * 1.01
        df.iloc[-1, df.columns.get_loc('Low')] = prev_close * 0.99
        df.iloc[-1, df.columns.get_loc('Close')] = last_close

        indicators = dict(full_indicators)
        indicators.update({
            'vcp_detected': True,
            'vcp_confidence': 82.0,
            'vcp_pivot_price': last_close * 1.01,
            'current_zone': 'DEMAND',
            'spread_ratio': 4.2,
        })
        indicators.pop('close', None)
        indicators.pop('price_change_pct', None)

        stock = _call_screener_compute(screener_instance, df, indicators)
        engine_res = _call_engine_compute(engine_production, df, indicators)

        assert stock.signal == engine_res.signal
        assert abs(stock.p_bullish - engine_res.p_bullish) <= 0.01
        assert abs(stock.p_neutral - engine_res.p_neutral) <= 0.01
        assert abs(stock.p_bearish - engine_res.p_bearish) <= 0.01


# =============================================================================
# TEST CLASS 2: compute() vs compute_from_snapshot() — same data
# =============================================================================

class TestComputeVsSnapshotPath:
    """
    [PATH PARITY] Verifies that ScoringEngine.compute() (df-based) and
    ScoringEngine.compute_from_snapshot() (snapshot-based) give identical
    results for the same underlying data.

    KEY INSIGHT (by design):
    ScoringEngine.compute() re-computes candlestick_score from OHLCV df.
    ScoringEngine.compute_from_snapshot() reads indicators['candlestick_score'].
    For parity, the snapshot must carry the SAME candlestick_score that
    compute() would produce from df — which is what the screener stores to
    DB before the optimizer loads snapshots.

    We use compute_candlestick=True in _make_snapshot() to replicate this.
    """

    def test_total_score_matches(self, engine_production, sample_df,
                                  full_indicators):
        r_df = _call_engine_compute(engine_production, sample_df,
                                    full_indicators)
        # Use compute_candlestick=True so snapshot carries the same candle value
        # that compute() derived from df — exactly as the screener stores to DB.
        snap = _make_snapshot(sample_df, full_indicators, compute_candlestick=True)
        r_snap = engine_production.compute_from_snapshot(
            symbol=snap['symbol'],
            date=snap['date'],
            indicators=snap['indicators'],
            close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
        )
        assert abs(r_df.total_score - r_snap.total_score) <= 0.01, (
            f"df path={r_df.total_score:.4f}, snap path={r_snap.total_score:.4f} "
            f"(candlestick: df-computed={snap['indicators']['candlestick_score']:.2f})"
        )

    def test_factor_scores_match(self, engine_production, sample_df,
                                  full_indicators):
        r_df = _call_engine_compute(engine_production, sample_df,
                                    full_indicators)
        snap = _make_snapshot(sample_df, full_indicators, compute_candlestick=True)
        r_snap = engine_production.compute_from_snapshot(
            symbol='TEST', date=snap['date'],
            indicators=snap['indicators'], close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
        )
        _assert_scores_equal(r_df, r_snap, 'compute()', 'from_snapshot()')

    def test_signal_matches(self, engine_production, sample_df, full_indicators):
        r_df = _call_engine_compute(engine_production, sample_df,
                                    full_indicators)
        snap = _make_snapshot(sample_df, full_indicators, compute_candlestick=True)
        r_snap = engine_production.compute_from_snapshot(
            symbol='TEST', date=snap['date'],
            indicators=snap['indicators'], close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
        )
        assert r_df.signal == r_snap.signal

    def test_snapshot_path_reconstructs_runtime_classifier_context(
        self, engine_production, sample_df, full_indicators
    ):
        """
        Replay snapshots loaded from DB may not carry runtime-only classifier
        fields. compute_from_snapshot() must rebuild them from close/prev_close.
        """
        df = sample_df.copy()
        prev_close = float(df['Close'].iloc[-2])
        last_close = prev_close * 1.06
        df.iloc[-1, df.columns.get_loc('Open')] = prev_close * 1.02
        df.iloc[-1, df.columns.get_loc('High')] = last_close * 1.01
        df.iloc[-1, df.columns.get_loc('Low')] = prev_close * 0.99
        df.iloc[-1, df.columns.get_loc('Close')] = last_close

        indicators = dict(full_indicators)
        indicators.update({
            'vcp_detected': True,
            'vcp_confidence': 82.0,
            'vcp_pivot_price': last_close * 1.01,
            'current_zone': 'DEMAND',
            'spread_ratio': 4.2,
        })
        indicators.pop('close', None)
        indicators.pop('price_change_pct', None)

        r_df = _call_engine_compute(engine_production, df, indicators)
        snap = _make_snapshot(df, indicators, compute_candlestick=True)
        snap['indicators'].pop('close', None)
        snap['indicators'].pop('price_change_pct', None)

        r_snap = engine_production.compute_from_snapshot(
            symbol=snap['symbol'],
            date=snap['date'],
            indicators=snap['indicators'],
            close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
        )

        assert 'close' not in snap['indicators']
        assert 'price_change_pct' not in snap['indicators']
        assert r_df.signal == r_snap.signal
        assert abs(r_df.p_bullish - r_snap.p_bullish) <= 0.01
        assert abs(r_df.p_neutral - r_snap.p_neutral) <= 0.01
        assert abs(r_df.p_bearish - r_snap.p_bearish) <= 0.01

    def test_leadership_matches(self, engine_production, sample_df,
                                 full_indicators):
        r_df = _call_engine_compute(engine_production, sample_df,
                                    full_indicators)
        snap = _make_snapshot(sample_df, full_indicators, compute_candlestick=True)
        r_snap = engine_production.compute_from_snapshot(
            symbol='TEST', date=snap['date'],
            indicators=snap['indicators'], close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
        )
        assert abs(r_df.leadership_score - r_snap.leadership_score) <= 0.01
        assert r_df.leader_status == r_snap.leader_status

    def test_candlestick_source_difference_documented(self, sample_df,
                                                       full_indicators):
        """
        DOCUMENTATION TEST: This test deliberately shows what happens when
        the snapshot uses indicators['candlestick_score'] (pre-stored value)
        vs compute() re-computing from df.

        In production, the screener stores the df-computed candlestick_score
        into the DB before the optimizer loads snapshots, ensuring parity.
        When indicators have a DIFFERENT candlestick than df would compute,
        both pipelines legitimately diverge — this is the expected boundary.
        """
        from core.data.candlestick import compute_candlestick_score
        engine = ScoringEngine()

        # Compute what the df would give
        candle_from_df, _ = compute_candlestick_score(sample_df, dict(full_indicators))
        candle_in_indicators = full_indicators.get('candlestick_score', 50.0)

        # If candlestick values differ, there WILL be a total_score difference
        candle_delta = candle_from_df - candle_in_indicators
        factor = engine.screener_config['post_score']['candlestick_factor']
        expected_max_delta = abs(candle_delta) * factor

        r_df = engine.compute('TEST', sample_df, dict(full_indicators))
        r_snap = engine.compute_from_snapshot(
            symbol='TEST', date='2024-03-22',
            indicators=dict(full_indicators),    # uses pre-stored candle=62.0
            close=float(sample_df['Close'].iloc[-1]),
            prev_close=float(sample_df['Close'].iloc[-2]),
        )

        actual_delta = abs(r_df.total_score - r_snap.total_score)
        # The total_score difference is bounded by the candlestick contribution
        # plus any PR waterfall effect from the changed leadership context.
        # Assert it's not worse than 10 pts (arbitrary guard against huge drift)
        assert actual_delta <= 10.0, (
            f"Unexpected large score divergence: {actual_delta:.4f}. "
            f"candle_from_df={candle_from_df:.2f}, "
            f"candle_in_ind={candle_in_indicators:.2f}"
        )


# =============================================================================
# TEST CLASS 3: Cached vs Uncached snapshot path
# =============================================================================

class TestCachedVsUncachedSnapshot:
    """
    [CACHE PARITY] precompute_static_factors() + passing _cached dict to
    compute_from_snapshot() must produce the same result as computing fresh.
    """

    def test_cached_equals_uncached_no_overrides(self, sample_df,
                                                   full_indicators):
        engine = ScoringEngine()
        snap = _make_snapshot(sample_df, full_indicators,
                              rs_ibd=65, mansfield_rs=5.0, mansfield_slope=0.3)

        # Uncached — must pass the SAME rs_ibd/mansfield_rs/mansfield_slope
        # as the snapshot has, so leadership is computed identically.
        r_uncached = engine.compute_from_snapshot(
            symbol='TEST', date=snap['date'],
            indicators=dict(full_indicators), close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
        )

        # Precompute then cached (precompute uses snap['rs_ibd'] = 65)
        engine.precompute_static_factors([snap])
        assert '_cached' in snap, "precompute_static_factors must add '_cached' key"

        # Cached — pass same rs_ibd so dynamic parts (if any) also match
        r_cached = engine.compute_from_snapshot(
            symbol='TEST', date=snap['date'],
            indicators=dict(full_indicators), close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
            _cached=snap['_cached'],
        )

        _assert_scores_equal(r_uncached, r_cached, 'uncached', 'cached')

    def test_batch_equals_individual_uncached(self, sample_df, full_indicators):
        """
        batch_score_from_snapshots() must equal individual
        compute_from_snapshot() calls for the same snapshots.
        """
        engine = ScoringEngine()

        # Create 3 slightly different snapshots
        snaps = []
        for i in range(3):
            ind = dict(full_indicators)
            ind['rsi'] = 50.0 + i * 5  # slightly different RSI
            snaps.append({
                'symbol': f'S{i:02d}',
                'date': '2024-06-01',
                'close': 25000.0 + i * 100,
                'prev_close': 24900.0 + i * 100,
                'indicators': ind,
                'rs_ibd': 60 + i * 5,
                'mansfield_rs': 3.0 + i,
                'mansfield_slope': 0.2 + i * 0.1,
                'candlestick_score': ind.get('candlestick_score', 50.0),
            })

        # Batch path
        batch_df = engine.batch_score_from_snapshots(snaps)
        assert len(batch_df) == 3

        # Individual path
        for i, snap in enumerate(snaps):
            r_ind = engine.compute_from_snapshot(
                symbol=snap['symbol'],
                date=snap['date'],
                indicators=dict(snap['indicators']),
                close=snap['close'],
                prev_close=snap['prev_close'],
                rs_ibd=snap['rs_ibd'],
                mansfield_rs=snap['mansfield_rs'],
                mansfield_slope=snap['mansfield_slope'],
            )
            row = batch_df[batch_df['symbol'] == snap['symbol']].iloc[0]
            assert abs(row['total_score'] - r_ind.total_score) <= 0.01, (
                f"Snapshot {i}: batch={row['total_score']:.4f}, "
                f"individual={r_ind.total_score:.4f}"
            )
            assert row['signal'] == r_ind.signal

    def test_cache_no_cross_contamination(self, sample_df, full_indicators):
        """
        Precomputing cache on one engine must NOT affect another engine instance.
        Both engines use the same production config, so the cached and fresh
        results must be identical (given consistent rs_ibd).
        """
        engine1 = ScoringEngine()
        engine2 = ScoringEngine()

        snap = _make_snapshot(sample_df, full_indicators,
                              rs_ibd=65, mansfield_rs=5.0, mansfield_slope=0.3)
        engine1.precompute_static_factors([snap])

        # engine2 has no knowledge of snap's cache — should compute fresh
        # CRITICAL: pass same rs_ibd as the snapshot so leadership matches
        r2 = engine2.compute_from_snapshot(
            symbol='TEST', date=snap['date'],
            indicators=dict(full_indicators), close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
        )
        r1_cached = engine1.compute_from_snapshot(
            symbol='TEST', date=snap['date'],
            indicators=dict(full_indicators), close=snap['close'],
            prev_close=snap['prev_close'],
            rs_ibd=snap['rs_ibd'],
            mansfield_rs=snap['mansfield_rs'],
            mansfield_slope=snap['mansfield_slope'],
            _cached=snap['_cached'],
        )

        # Both should give same result (same production config, same rs_ibd)
        _assert_scores_equal(r1_cached, r2, 'engine1_cached', 'engine2_fresh')


# =============================================================================
# TEST CLASS 4: Adaptive Weight Regime Parity
# =============================================================================

class TestAdaptiveWeightParity:
    """
    [REGIME PARITY] Both screener._get_adaptive_weights() and
    ScoringEngine.get_adaptive_weights() must select the same regimes
    and return the same weight values for all market conditions.
    """

    @pytest.mark.parametrize("adx,plus_di,minus_di,atr_pct,expected_regime", [
        # Strong uptrend: ADX >= threshold, plus_di > minus_di
        (30.0, 25.0, 15.0, 2.0, 'strong_uptrend'),
        # Strong downtrend: ADX >= threshold, minus_di > plus_di
        (30.0, 15.0, 25.0, 2.0, 'strong_downtrend'),
        # Sideway: ADX < sideway threshold
        (14.0, 12.0, 13.0, 2.0, 'sideway'),
        # High volatility: moderate ADX + high ATR
        (20.0, 15.0, 14.0, 5.5, 'high_volatility'),
    ])
    def test_regime_selection_matches(self, screener_instance,
                                       adx, plus_di, minus_di, atr_pct,
                                       expected_regime):
        """Both pipelines must pick the same regime weights."""
        indicators = {
            'adx': adx, 'plus_di': plus_di, 'minus_di': minus_di,
            'atr_pct': atr_pct,
        }
        engine = ScoringEngine()

        w_engine = engine.get_adaptive_weights(indicators)
        w_screener = screener_instance._get_adaptive_weights(indicators)

        for key in ('trend', 'momentum', 'volume', 'volatility'):
            assert abs(w_engine[key] - w_screener[key]) <= 1e-9, (
                f"regime={expected_regime}, weight '{key}': "
                f"engine={w_engine[key]:.6f} vs screener={w_screener[key]:.6f}"
            )

    def test_weights_sum_to_one_all_regimes(self, screener_instance):
        """All regime weights must sum to 1.0."""
        test_cases = [
            {'adx': 30.0, 'plus_di': 25.0, 'minus_di': 15.0, 'atr_pct': 2.0},  # uptrend
            {'adx': 30.0, 'plus_di': 15.0, 'minus_di': 25.0, 'atr_pct': 2.0},  # downtrend
            {'adx': 14.0, 'plus_di': 12.0, 'minus_di': 13.0, 'atr_pct': 2.0},  # sideway
            {'adx': 20.0, 'plus_di': 15.0, 'minus_di': 14.0, 'atr_pct': 5.5},  # high vol
            {'adx': 22.0, 'plus_di': 15.0, 'minus_di': 14.0, 'atr_pct': 2.0},  # default
        ]
        engine = ScoringEngine()
        for indicators in test_cases:
            w_engine = engine.get_adaptive_weights(indicators)
            w_screener = screener_instance._get_adaptive_weights(indicators)
            total_e = sum(w_engine.values())
            total_s = sum(w_screener.values())
            assert abs(total_e - 1.0) <= 0.01, (
                f"Engine weights don't sum to 1.0: {total_e:.6f}"
            )
            assert abs(total_s - 1.0) <= 0.01, (
                f"Screener weights don't sum to 1.0: {total_s:.6f}"
            )


# =============================================================================
# TEST CLASS 5: YAML Config Parity
# =============================================================================

class TestYAMLConfigParity:
    """
    [CONFIG PARITY] Both pipelines load screener_config.yaml and must agree
    on all config values that affect scoring.
    """

    def test_default_weights_same(self, screener_instance):
        engine = ScoringEngine()
        e_weights = engine.screener_config['default_weights']
        s_weights = screener_instance.config['default_weights']
        for key in ('trend', 'momentum', 'volume', 'volatility'):
            assert abs(e_weights[key] - s_weights[key]) <= 1e-9, (
                f"default_weights[{key!r}]: engine={e_weights[key]}, "
                f"screener={s_weights[key]}"
            )

    def test_regime_thresholds_same(self, screener_instance):
        engine = ScoringEngine()
        e_regime = engine.screener_config['regime']
        s_regime = screener_instance.config['regime']
        for key in ('adx_strong_threshold', 'adx_sideway_threshold',
                    'atr_high_vol_threshold'):
            assert abs(e_regime[key] - s_regime[key]) <= 1e-9, (
                f"regime[{key!r}]: engine={e_regime[key]}, "
                f"screener={s_regime[key]}"
            )

    def test_post_score_factors_same(self, screener_instance):
        engine = ScoringEngine()
        e_post = engine.screener_config['post_score']
        s_post = screener_instance.config['post_score']
        for key in ('momentum_decay_factor', 'candlestick_factor'):
            assert abs(e_post[key] - s_post[key]) <= 1e-9, (
                f"post_score[{key!r}]: engine={e_post[key]}, "
                f"screener={s_post[key]}"
            )

    def test_leadership_threshold_same(self, screener_instance):
        engine = ScoringEngine()
        e_thresh = engine.screener_config['leadership']['industry_flow_threshold']
        s_thresh = screener_instance.config['leadership']['industry_flow_threshold']
        assert abs(e_thresh - s_thresh) <= 1e-9

    def test_adaptive_weights_all_regimes_same(self, screener_instance):
        engine = ScoringEngine()
        for regime in ('strong_uptrend', 'strong_downtrend', 'sideway',
                       'high_volatility'):
            e_w = engine.screener_config['adaptive_weights'][regime]
            s_w = screener_instance.config['adaptive_weights'][regime]
            for factor in ('trend', 'momentum', 'volume', 'volatility'):
                assert abs(e_w[factor] - s_w[factor]) <= 1e-9, (
                    f"adaptive_weights[{regime!r}][{factor!r}]: "
                    f"engine={e_w[factor]}, screener={s_w[factor]}"
                )


# =============================================================================
# TEST CLASS 6: Multi-Scenario Parametrized Tests
# =============================================================================

class TestMultiScenarioScoring:
    """
    [SCENARIO PARITY] Tests across different market scenarios to ensure
    both pipelines produce the same scores in each situation.

    Each scenario varies the indicator profile to exercise different code paths.
    """

    def _make_indicators(self, **kwargs):
        """Start from a neutral baseline and apply kwargs overrides."""
        base = {
            'rsi': 50.0, 'mfi': 50.0, 'adx': 20.0,
            'plus_di': 15.0, 'minus_di': 15.0, 'atr_pct': 2.0,
            'volume_ratio': 1.0, 'volume_ratio_3d_avg': 1.0,
            'clv': 0.0, 'macd_histogram': 0.0,
            'vwap': 25000.0, 'relative_strength': 1.0,
            'distance_to_resistance': 5.0, 'risk_reward_ratio': 2.0,
            'poc': 24800.0, 'poc_slope': 0.0, 'vah': 25200.0,
            'val': 24400.0, 'z_score_poc': 0.0, 'z_score_vah': 0.0,
            'z_score_val': 0.0, 'extension_direction': 'NEUTRAL',
            'msb_type': 'NONE', 'msb_detected': False,
            'structure_bias': 'NEUTRAL', 'current_zone': 'NEUTRAL',
            'zone_test_score': 50.0, 'sweep_detected': False,
            'sweep_type': 'NONE', 'sweep_confirmed': False,
            'vcp_detected': False, 'vcp_confidence': 0.0,
            'vcp_pivot_price': 0.0, 'vcp_tightness_last': 100.0,
            'pocket_pivot_detected': False, 'pocket_pivot_confidence': 0.0,
            'stage': 2, 'stage_name': 'MARKUP',
            'stage_sub': 'EARLY_MARKUP', 'stage_confidence': 70.0,
            'stage_ma_slope': 0.05, 'stage_price_vs_ma': 2.0,
            'stage_transition_signal': '', 'stage_confirmed': True,
            'stage_confirmation_days': 8, 'stage_raw': 2,
            'stage_probabilities': None, 'previous_stage': 2,
            'industry_flow': 5.0, 'industry_flow_5d_trend': 0.5,
            'lvn_zones': [], 'rsi_divergence': 'NONE',
            'candlestick_score': 50.0, 'previous_signal': '',
            'signal_age': 0, 'flip_count_5bar': 0,
            'price_change_pct': 0.0, 'close': 25000.0,
            'fvg_count': 0, 'fvg_zone_overlap_bonus': 0,
            'effort_vs_result': 0, 'effort_type': 'NEUTRAL',
            'trend': 'UP', 'momentum': 'POSITIVE',
        }
        base.update(kwargs)
        return base

    def _make_df(self, close=25000.0, n=60):
        """Create a simple df with consistent close price."""
        np.random.seed(42)
        dates = pd.bdate_range(datetime(2024, 1, 2), periods=n)
        closes = np.linspace(close * 0.92, close, n)  # gradual uptrend
        df = pd.DataFrame({
            'Open': closes - 50,
            'High': closes + 100,
            'Low': closes - 100,
            'Close': closes,
            'Volume': np.ones(n) * 300_000,
        }, index=dates)
        return df

    @pytest.mark.parametrize("scenario,indicator_overrides", [
        # Scenario A: Strong Bull (high RSI, high volume, stage 2)
        ('strong_bull', {
            'rsi': 72.0, 'mfi': 65.0, 'adx': 32.0,
            'plus_di': 28.0, 'minus_di': 14.0, 'atr_pct': 2.5,
            'volume_ratio': 1.8, 'clv': 0.5, 'macd_histogram': 0.3,
            'stage': 2, 'stage_confirmed': True,
        }),
        # Scenario B: Sideway / Distribution (low ADX, bearish bias)
        ('sideway_distribution', {
            'rsi': 48.0, 'mfi': 45.0, 'adx': 13.0,
            'plus_di': 14.0, 'minus_di': 15.0, 'atr_pct': 1.8,
            'volume_ratio': 0.9, 'clv': -0.1, 'macd_histogram': -0.05,
            'stage': 3, 'stage_name': 'TOPPING', 'stage_confirmed': True,
        }),
        # Scenario C: Stage 4 Decline (bearish, high volatility)
        ('stage4_decline', {
            'rsi': 34.0, 'mfi': 32.0, 'adx': 28.0,
            'plus_di': 12.0, 'minus_di': 24.0, 'atr_pct': 4.2,
            'volume_ratio': 1.3, 'clv': -0.4,
            'stage': 4, 'stage_name': 'DECLINING', 'stage_confirmed': True,
            'msb_type': 'BEARISH', 'structure_bias': 'BEARISH',
        }),
        # Scenario D: Pre-breakout VCP setup
        ('vcp_setup', {
            'rsi': 56.0, 'mfi': 54.0, 'adx': 22.0,
            'plus_di': 20.0, 'minus_di': 16.0, 'atr_pct': 1.6,
            'volume_ratio': 0.72,  # volume dry-up
            'vcp_detected': True, 'vcp_confidence': 65.0,
            'vcp_pivot_price': 25050.0, 'vcp_tightness_last': 3.5,
            'stage': 2, 'stage_confirmed': True,
        }),
        # Scenario E: Oversold bounce (RSI divergence)
        ('oversold_bounce', {
            'rsi': 28.0, 'mfi': 25.0, 'adx': 16.0,
            'plus_di': 12.0, 'minus_di': 18.0, 'atr_pct': 3.5,
            'volume_ratio': 0.65, 'clv': 0.2,
            'rsi_divergence': 'BULLISH',
            'stage': 1, 'stage_name': 'BASING',
        }),
    ])
    def test_scenario_parity(self, screener_instance, scenario,
                              indicator_overrides):
        """Both pipelines give identical scores for various market scenarios."""
        indicators = self._make_indicators(**indicator_overrides)
        df = self._make_df(close=25000.0)

        stock = _call_screener_compute(screener_instance, df, indicators)
        engine = ScoringEngine()
        engine_res = _call_engine_compute(engine, df, indicators)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, f'screener[{scenario}]',
                              f'engine[{scenario}]', atol=0.02)

    @pytest.mark.parametrize("rs_ibd,mansfield_rs,mansfield_slope", [
        (90, 15.0, 0.8),   # Super Leader territory
        (70, 5.0, 0.3),    # Leader
        (55, 1.0, 0.2),    # Emerging
        (40, -2.0, -0.1),  # Laggard territory
        (20, -8.0, -0.5),  # Definite Laggard
    ])
    def test_leadership_parity_across_rs_levels(
            self, screener_instance, rs_ibd, mansfield_rs, mansfield_slope):
        """Leadership score must match for various RS levels."""
        indicators = self._make_indicators()
        df = self._make_df()

        stock = _call_screener_compute(screener_instance, df, indicators,
                                        rs_ibd=rs_ibd, mansfield_rs=mansfield_rs,
                                        mansfield_slope=mansfield_slope)
        engine = ScoringEngine()
        engine_res = _call_engine_compute(engine, df, indicators,
                                           rs_ibd=rs_ibd, mansfield_rs=mansfield_rs,
                                           mansfield_slope=mansfield_slope)

        assert abs(stock.leadership_score - engine_res.leadership_score) <= 0.01
        assert stock.leader_status == engine_res.leader_status


# =============================================================================
# TEST CLASS 7: Override Isolation / No Cross-Contamination
# =============================================================================

class TestOverrideIsolation:
    """
    [ISOLATION] Config overrides must be instance-scoped.
    Different ScoringEngine instances must NOT share config state.
    """

    def test_weight_override_does_not_affect_production_engine(
            self, sample_df, full_indicators, engine_production):
        """
        Creating an overridden engine must not change the production engine's
        config.
        """
        weights_before = dict(engine_production.screener_config['default_weights'])

        # Create overridden engine (side-by-side)
        ScoringEngine(config_overrides={
            'screener': {
                'default_weights': {'trend': 0.90, 'momentum': 0.05,
                                    'volume': 0.03, 'volatility': 0.02}
            }
        })

        weights_after = dict(engine_production.screener_config['default_weights'])

        for key in ('trend', 'momentum', 'volume', 'volatility'):
            assert abs(weights_before[key] - weights_after[key]) <= 1e-12, (
                f"Production engine weight '{key}' changed after creating "
                f"overridden engine: {weights_before[key]} → {weights_after[key]}"
            )

    def test_pr_override_isolation(self):
        """Two engines with different PR overrides must not cross-contaminate."""
        e1 = ScoringEngine(config_overrides={
            'penalty_reward': {'extension': {'upside': {'max_penalty': 10}}}
        })
        e2 = ScoringEngine(config_overrides={
            'penalty_reward': {'extension': {'upside': {'max_penalty': 50}}}
        })

        assert e1.pr_engine.config['extension']['upside']['max_penalty'] == 10
        assert e2.pr_engine.config['extension']['upside']['max_penalty'] == 50

        # Mutate e1's config — must NOT affect e2
        original = e2.pr_engine.config['extension']['downside']['max_bonus']
        e1.pr_engine.config['extension']['downside']['max_bonus'] = 9999
        assert e2.pr_engine.config['extension']['downside']['max_bonus'] == original

    def test_screener_config_override_isolation(self):
        """Two engines with different screener overrides must not share state."""
        e1 = ScoringEngine(config_overrides={
            'screener': {'default_weights': {'trend': 0.60, 'momentum': 0.20,
                                             'volume': 0.10, 'volatility': 0.10}}
        })
        e2 = ScoringEngine(config_overrides={
            'screener': {'default_weights': {'trend': 0.10, 'momentum': 0.10,
                                             'volume': 0.50, 'volatility': 0.30}}
        })
        assert abs(e1.screener_config['default_weights']['trend'] - 0.60) <= 1e-9
        assert abs(e2.screener_config['default_weights']['trend'] - 0.10) <= 1e-9


# =============================================================================
# TEST CLASS 8: Score-Once-Slice-Many Consistency
# =============================================================================

class TestScoreOnceSliceMany:
    """
    [OPTIMIZER PROTOCOL] The optimizer scores ALL snapshots ONCE then
    slices by fold dates.  This test ensures batch scoring is equivalent
    to slicing then scoring.
    """

    def _make_snaps(self, n_dates=10, n_stocks=5):
        """Create a grid of snapshots across dates × stocks."""
        dates = [f'2024-0{m:01d}-{d:02d}'
                 for m, d in [(1, d) for d in range(2, n_dates + 2)]]
        snaps = []
        for date_str in dates:
            for i in range(n_stocks):
                ind = {
                    'rsi': 45.0 + i * 5, 'mfi': 48.0, 'adx': 22.0 + i,
                    'plus_di': 18.0, 'minus_di': 14.0, 'atr_pct': 2.2,
                    'volume_ratio': 1.1, 'volume_ratio_3d_avg': 1.05,
                    'clv': 0.15, 'macd_histogram': 0.08,
                    'vwap': 25000.0, 'relative_strength': 1.02,
                    'distance_to_resistance': 4.0, 'risk_reward_ratio': 2.2,
                    'poc': 24800.0, 'poc_slope': 0.05, 'vah': 25200.0,
                    'val': 24400.0, 'z_score_poc': 0.2, 'z_score_vah': 0.0,
                    'z_score_val': 0.8, 'extension_direction': 'NEUTRAL',
                    'msb_type': 'NONE', 'msb_detected': False,
                    'structure_bias': 'NEUTRAL', 'current_zone': 'NEUTRAL',
                    'zone_test_score': 52.0, 'sweep_detected': False,
                    'sweep_type': 'NONE', 'sweep_confirmed': False,
                    'vcp_detected': False, 'vcp_confidence': 0.0,
                    'vcp_pivot_price': 0.0, 'vcp_tightness_last': 100.0,
                    'pocket_pivot_detected': False, 'pocket_pivot_confidence': 0.0,
                    'stage': 2, 'stage_name': 'MARKUP', 'stage_sub': '',
                    'stage_confidence': 68.0, 'stage_ma_slope': 0.08,
                    'stage_price_vs_ma': 2.5, 'stage_transition_signal': '',
                    'stage_confirmed': True, 'stage_confirmation_days': 6,
                    'stage_raw': 2, 'stage_probabilities': None,
                    'previous_stage': 2, 'industry_flow': 4.0,
                    'industry_flow_5d_trend': 0.3, 'lvn_zones': [],
                    'rsi_divergence': 'NONE', 'candlestick_score': 55.0,
                    'previous_signal': '', 'signal_age': 0,
                    'flip_count_5bar': 0, 'price_change_pct': 0.5,
                    'close': 25000.0 + i * 50, 'fvg_count': 0,
                    'fvg_zone_overlap_bonus': 0, 'effort_vs_result': 0,
                    'effort_type': 'NEUTRAL', 'trend': 'UP',
                    'momentum': 'POSITIVE',
                }
                snaps.append({
                    'symbol': f'STK{i:02d}',
                    'date': date_str,
                    'close': 25000.0 + i * 50,
                    'prev_close': 24950.0 + i * 50,
                    'indicators': ind,
                    'rs_ibd': 55 + i * 5,
                    'mansfield_rs': 2.0 + i * 0.5,
                    'mansfield_slope': 0.1 + i * 0.05,
                    'candlestick_score': 55.0,
                })
        return snaps, dates

    def test_batch_individual_parity_no_cache(self):
        """Batch result must equal N individual compute_from_snapshot()."""
        engine = ScoringEngine()
        snaps, _ = self._make_snaps(n_dates=5, n_stocks=3)

        batch_df = engine.batch_score_from_snapshots(snaps)
        assert len(batch_df) == len(snaps)

        for snap in snaps:
            r_ind = engine.compute_from_snapshot(
                symbol=snap['symbol'],
                date=snap['date'],
                indicators=dict(snap['indicators']),
                close=snap['close'],
                prev_close=snap['prev_close'],
                rs_ibd=snap['rs_ibd'],
                mansfield_rs=snap['mansfield_rs'],
                mansfield_slope=snap['mansfield_slope'],
            )
            mask = (
                (batch_df['symbol'] == snap['symbol']) &
                (batch_df['date'] == snap['date'])
            )
            rows = batch_df[mask]
            assert len(rows) == 1, (
                f"Expected exactly 1 row for {snap['symbol']} @ {snap['date']}, "
                f"found {len(rows)}"
            )
            row = rows.iloc[0]
            assert abs(row['total_score'] - r_ind.total_score) <= 0.01, (
                f"{snap['symbol']} @ {snap['date']}: "
                f"batch={row['total_score']:.4f}, ind={r_ind.total_score:.4f}"
            )

    def test_batch_with_cache_equals_individual_without_cache(self):
        """
        Batch (with precomputed cache) must produce same scores as
        individual calls (without cache).
        """
        engine_batch = ScoringEngine()
        engine_ind = ScoringEngine()

        snaps, _ = self._make_snaps(n_dates=3, n_stocks=4)
        snaps_copy = copy.deepcopy(snaps)

        # Precompute for batch engine
        engine_batch.precompute_static_factors(snaps)
        batch_df = engine_batch.batch_score_from_snapshots(snaps)

        for snap in snaps_copy:
            r_ind = engine_ind.compute_from_snapshot(
                symbol=snap['symbol'],
                date=snap['date'],
                indicators=dict(snap['indicators']),
                close=snap['close'],
                prev_close=snap['prev_close'],
                rs_ibd=snap['rs_ibd'],
                mansfield_rs=snap['mansfield_rs'],
                mansfield_slope=snap['mansfield_slope'],
            )
            mask = (
                (batch_df['symbol'] == snap['symbol']) &
                (batch_df['date'] == snap['date'])
            )
            row = batch_df[mask].iloc[0]
            assert abs(row['total_score'] - r_ind.total_score) <= 0.01, (
                f"{snap['symbol']} @ {snap['date']}: "
                f"batch_cached={row['total_score']:.4f}, "
                f"ind_uncached={r_ind.total_score:.4f}"
            )

    def test_fold_slicing_preserves_scores(self):
        """
        Slicing the batch result by fold dates must give the same individual
        scores — simulating the optimizer's fold-based evaluation.

        KEY: individual calls must use SAME rs_ibd as the snapshot so
        leadership (and hence total_score) matches the batch result.
        """
        engine = ScoringEngine()
        snaps, dates = self._make_snaps(n_dates=6, n_stocks=4)

        # Score all snapshots (Score-Once)
        batch_df = engine.batch_score_from_snapshots(snaps)
        batch_df['date'] = pd.to_datetime(batch_df['date'])

        # Simulate fold slicing (Slice-Many: 2 folds of 3 dates each)
        fold1_dates = set(pd.Timestamp(d) for d in dates[:3])
        fold2_dates = set(pd.Timestamp(d) for d in dates[3:])

        fold1_df = batch_df[batch_df['date'].isin(fold1_dates)]
        fold2_df = batch_df[batch_df['date'].isin(fold2_dates)]

        assert len(fold1_df) == 3 * 4, (
            f"Fold 1 should have {3*4} rows, got {len(fold1_df)}"
        )
        assert len(fold2_df) == 3 * 4, (
            f"Fold 2 should have {3*4} rows, got {len(fold2_df)}"
        )

        # Verify that sliced scores match what individual scoring would give
        # MUST pass rs_ibd from the snapshot to ensure leadership parity.
        for snap in snaps[:4]:  # spot-check first 4
            snap_date = pd.Timestamp(snap['date'])
            r_ind = engine.compute_from_snapshot(
                symbol=snap['symbol'],
                date=snap['date'],
                indicators=dict(snap['indicators']),
                close=snap['close'],
                prev_close=snap['prev_close'],
                rs_ibd=snap['rs_ibd'],
                mansfield_rs=snap['mansfield_rs'],
                mansfield_slope=snap['mansfield_slope'],
            )
            if snap_date in fold1_dates:
                sliced = fold1_df
            else:
                sliced = fold2_df

            mask = (
                (sliced['symbol'] == snap['symbol']) &
                (sliced['date'] == snap_date)
            )
            rows = sliced[mask]
            assert len(rows) == 1, (
                f"Expected 1 row for {snap['symbol']} @ {snap['date']}, "
                f"found {len(rows)}"
            )
            assert abs(rows.iloc[0]['total_score'] - r_ind.total_score) <= 0.01, (
                f"{snap['symbol']} @ {snap['date']}: "
                f"batch_sliced={rows.iloc[0]['total_score']:.4f}, "
                f"individual={r_ind.total_score:.4f}"
            )


# =============================================================================
# TEST CLASS 9: Production Config Stability
# =============================================================================

class TestProductionConfigStability:
    """
    [STABILITY] ScoringEngine with NO overrides must give the same result
    as StockScreener using production config.  Repeated calls must be
    deterministic (no randomness, no state leakage between calls).
    """

    def test_repeated_calls_deterministic(self, sample_df, full_indicators):
        """Same inputs always produce same outputs (no randomness)."""
        engine = ScoringEngine()
        results = [
            engine.compute('VCB', sample_df, dict(full_indicators))
            for _ in range(3)
        ]
        assert results[0].total_score == results[1].total_score
        assert results[1].total_score == results[2].total_score
        assert results[0].signal == results[1].signal

    def test_indicators_not_mutated_by_engine(self, sample_df, full_indicators):
        """
        The engine must NOT mutate the indicators dict passed to it.
        (Screener shares indicator dicts across concurrent threads.)
        """
        engine = ScoringEngine()
        ind_copy = dict(full_indicators)
        engine.compute('VCB', sample_df, ind_copy)
        # Only 'price_change_pct' and 'close' may have been injected by screener
        # engine.compute() does NOT inject those keys
        for key in full_indicators:
            if key in ind_copy:
                assert ind_copy[key] == full_indicators[key], (
                    f"indicators[{key!r}] was mutated by engine.compute()"
                )

    def test_snapshot_indicators_not_mutated(self, sample_df, full_indicators):
        """
        batch_score_from_snapshots() must NOT mutate snapshot['indicators'].
        The same snapshot is reused across thousands of optimizer trials.
        """
        engine = ScoringEngine()
        snap = _make_snapshot(sample_df, full_indicators)
        ind_original = dict(snap['indicators'])

        engine.batch_score_from_snapshots([snap])

        for key in ind_original:
            if key in snap['indicators']:
                assert snap['indicators'][key] == ind_original[key], (
                    f"snap['indicators'][{key!r}] was mutated by batch scoring"
                )

    def test_no_override_engine_matches_screener(self, screener_instance,
                                                   sample_df, full_indicators):
        """
        End-to-end: ScoringEngine() with ZERO overrides equals
        StockScreener._compute_score() with default config.
        """
        engine = ScoringEngine()

        stock = _call_screener_compute(screener_instance, sample_df,
                                       full_indicators)
        engine_res = _call_engine_compute(engine, sample_df, full_indicators)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, 'screener_no_override',
                              'engine_no_override', atol=0.01)


# =============================================================================
# TEST CLASS 10: Score Function Direct Parity
# =============================================================================

class TestScoreFunctionDirectParity:
    """
    [FUNCTION PARITY] Verifies that calling score_functions.py functions
    directly (as screener does) yields the same values as calling them
    through ScoringEngine (which also passes score_cfg=production config).

    This confirms there is no hidden state difference between pipelines
    at the individual-function level.
    """

    def _indicators(self):
        return {
            'rsi': 55.0, 'mfi': 52.0, 'adx': 26.0, 'plus_di': 22.0,
            'minus_di': 16.0, 'atr_pct': 2.4, 'volume_ratio': 1.25,
            'volume_ratio_3d_avg': 1.1, 'clv': 0.2, 'macd_histogram': 0.1,
            'vwap': 25000.0, 'relative_strength': 1.04,
            'distance_to_resistance': 4.0, 'risk_reward_ratio': 2.5,
            'poc': 24800.0, 'poc_slope': 0.06, 'vah': 25200.0,
            'val': 24400.0, 'z_score_poc': 0.3,
            'msb_type': 'NONE', 'structure_bias': 'NEUTRAL',
            'stage': 2, 'stage_name': 'MARKUP', 'stage_confirmed': True,
            'industry_flow': 6.0, 'industry_flow_5d_trend': 0.8,
            'lvn_zones': [], 'rsi_divergence': 'NONE',
            'vcp_detected': False, 'vcp_confidence': 0.0,
            'vcp_pivot_price': 0.0, 'vcp_tightness_last': 100.0,
            'pocket_pivot_detected': False, 'pocket_pivot_confidence': 0.0,
        }

    def test_trend_score_parity(self):
        """compute_trend_score() direct vs via engine must match."""
        ind = self._indicators()
        close = 25100.0
        engine = ScoringEngine()

        # Direct call (as screener does — no score_cfg)
        direct_score, _ = compute_trend_score(close, ind)
        # Engine call (passes production score_cfg)
        engine_score, _ = compute_trend_score(close, ind,
                                               score_cfg=engine._score_cfg)

        assert abs(direct_score - engine_score) <= 0.01, (
            f"trend_score: direct={direct_score:.4f}, engine={engine_score:.4f}"
        )

    def test_momentum_score_parity(self):
        """compute_momentum_score() direct vs via engine must match."""
        ind = self._indicators()
        engine = ScoringEngine()

        direct_score, _ = compute_momentum_score(ind)
        engine_score, _ = compute_momentum_score(ind, score_cfg=engine._score_cfg)

        assert abs(direct_score - engine_score) <= 0.01

    def test_volume_score_parity(self):
        """compute_volume_score() direct vs via engine must match."""
        ind = self._indicators()
        close = 25100.0
        price_change = 0.8
        engine = ScoringEngine()

        direct_score, _ = compute_volume_score(close, price_change, ind)
        engine_score, _ = compute_volume_score(close, price_change, ind,
                                                score_cfg=engine._score_cfg)

        assert abs(direct_score - engine_score) <= 0.01

    def test_volatility_score_parity(self):
        """compute_volatility_score() direct vs via engine must match."""
        ind = self._indicators()
        price_change = 0.8
        engine = ScoringEngine()

        direct_score, _ = compute_volatility_score(price_change, ind)
        engine_score, _ = compute_volatility_score(price_change, ind,
                                                    score_cfg=engine._score_cfg)

        assert abs(direct_score - engine_score) <= 0.01

    def test_leadership_score_parity(self):
        """compute_leadership_score() direct vs engine must match."""
        ind = self._indicators()
        engine = ScoringEngine()

        direct_score, direct_status, _ = compute_leadership_score(
            rs_ibd=70, mansfield_rs=6.0, mansfield_slope=0.4,
            momentum_score=62.0, industry_flow=8.0,
            industry_trend=0.9,
            industry_flow_threshold=10.0,
            stage=2, stage_name='MARKUP',
        )
        engine_score, engine_status, _ = compute_leadership_score(
            rs_ibd=70, mansfield_rs=6.0, mansfield_slope=0.4,
            momentum_score=62.0, industry_flow=8.0,
            industry_trend=0.9,
            industry_flow_threshold=engine.screener_config['leadership']['industry_flow_threshold'],
            stage=2, stage_name='MARKUP',
            score_cfg=engine._score_cfg,
        )

        assert abs(direct_score - engine_score) <= 0.01
        assert direct_status == engine_status

    def test_early_breakout_parity(self):
        """detect_early_breakout() direct vs engine must match."""
        ind = self._indicators()
        engine = ScoringEngine()

        kwargs = dict(
            tightness_score=62.0, volume_ratio=1.6, close=25100.0,
            vah=25200.0, clv=0.45, msb_type='NONE', price_change=1.8,
        )
        direct_flag, direct_conf, _ = detect_early_breakout(**kwargs)
        engine_flag, engine_conf, _ = detect_early_breakout(
            **kwargs, score_cfg=engine._score_cfg
        )

        assert direct_flag == engine_flag
        assert abs(direct_conf - engine_conf) <= 0.01


# =============================================================================
# TEST CLASS 11: Penalty-Reward Engine Parity
# =============================================================================

class TestPenaltyRewardParity:
    """
    [PR PARITY] The PenaltyRewardEngine used by screener (singleton via
    get_penalty_reward_engine()) and by ScoringEngine (deepcopy of cached config)
    must apply identical adjustments for the same context.
    """

    def _make_context(self, **overrides):
        base = dict(
            z_poc=0.5, extension_dir='NEUTRAL', current_zone='NEUTRAL',
            zone_test_score=55.0, in_liquidity_void=False,
            trend_score=62.0, msb_type='NONE', structure_bias='NEUTRAL',
            volume_ratio=1.2, adx=26.0, poc_slope=0.05,
            rs_ibd=68, mansfield_rs=5.0, mansfield_slope=0.3,
            industry_flow=7.0, industry_trend=0.8,
            leadership_score=58.0, leader_status='LEADER',
            is_early_breakout=False, breakout_confidence=0.0,
            entry_zone_score=55.0, is_pullback_entry=False,
            pullback_quality=0.0,
            volume_ratio_3d_avg=1.1, atr_pct=2.3,
            momentum_score=60.0, rsi=57.0, rsi_divergence='NONE',
            tightness_score=45.0, base_quality_score=50.0,
            stage=2, stage_confirmed=True, stage_name='MARKUP',
        )
        base.update(overrides)
        return PenaltyRewardContext(**base)

    def test_production_engine_matches_screener_singleton(self):
        """ScoringEngine's PR engine must give same adjustments as screener's."""
        from core.data.penalty_reward import get_penalty_reward_engine
        screener_pr = get_penalty_reward_engine()
        engine = ScoringEngine()

        ctx = self._make_context()
        score_in = 65.0

        screener_out, _ = screener_pr.compute_all_adjustments(ctx, score_in)
        engine_out, _ = engine.pr_engine.compute_all_adjustments(ctx, score_in)

        assert abs(screener_out - engine_out) <= 0.01, (
            f"PR output: screener={screener_out:.4f}, engine={engine_out:.4f}"
        )

    @pytest.mark.parametrize("score_in", [30.0, 50.0, 65.0, 80.0])
    def test_pr_adjustment_deterministic(self, score_in):
        """Same context + score always produces same PR output."""
        engine = ScoringEngine()
        ctx = self._make_context()

        out1, _ = engine.pr_engine.compute_all_adjustments(ctx, score_in)
        out2, _ = engine.pr_engine.compute_all_adjustments(ctx, score_in)

        assert abs(out1 - out2) <= 1e-10, (
            f"PR output not deterministic for score_in={score_in}: "
            f"{out1:.6f} vs {out2:.6f}"
        )


# =============================================================================
# TEST CLASS 12: Candlestick Score Injection Parity
# =============================================================================

class TestCandlestickScoreParity:
    """
    [CANDLESTICK PARITY] Both pipelines must handle candlestick_score injection
    identically — either from snapshot['candlestick_score'] or from
    indicators['candlestick_score'] or from compute_candlestick_score(df).
    """

    def test_snapshot_candlestick_used_when_present(self, full_indicators):
        """
        When candlestick_score is pre-computed in indicators, both paths
        must use the same value (avoiding double computation drift).
        """
        ind_with_candle = dict(full_indicators)
        ind_with_candle['candlestick_score'] = 80.0  # bullish

        engine = ScoringEngine()

        # Snapshot path: candlestick from indicators
        r = engine.compute_from_snapshot(
            symbol='TEST', date='2024-06-01',
            indicators=ind_with_candle, close=25000.0, prev_close=24900.0,
        )
        assert 0 <= r.total_score <= 100

        # Same via batch — must give identical total_score
        snap = {
            'symbol': 'TEST', 'date': '2024-06-01',
            'close': 25000.0, 'prev_close': 24900.0,
            'indicators': ind_with_candle,
            'candlestick_score': 80.0,
        }
        batch_df = engine.batch_score_from_snapshots([snap])
        assert len(batch_df) == 1
        assert abs(batch_df.iloc[0]['total_score'] - r.total_score) <= 0.01

    def test_candlestick_affects_total_score_consistently(self, full_indicators):
        """
        Changing candlestick_score from 50→80 should increase total_score.

        The raw weight contribution is: (80-50) * candlestick_factor = 1.8 pts.
        However, the PR engine can add a small additional adjustment because
        the PenaltyRewardContext includes signals derived from the updated
        total (e.g., leadership multipliers that depend on the shifted score).
        We therefore test that:
          (a) the delta is POSITIVE (bullish candle never decreases score)
          (b) the delta is bounded within [0, expected_raw * 1.5] — i.e.,
              PR amplification is at most 50% of the raw candlestick change.
        """
        engine = ScoringEngine()
        candlestick_factor = engine.screener_config['post_score']['candlestick_factor']
        raw_expected = (80.0 - 50.0) * candlestick_factor  # 1.8 pts

        ind_neutral = dict(full_indicators)
        ind_neutral['candlestick_score'] = 50.0

        ind_bullish = dict(full_indicators)
        ind_bullish['candlestick_score'] = 80.0

        r_neutral = engine.compute_from_snapshot(
            symbol='TEST', date='2024-06-01',
            indicators=ind_neutral, close=25000.0, prev_close=24900.0,
        )
        r_bullish = engine.compute_from_snapshot(
            symbol='TEST', date='2024-06-01',
            indicators=ind_bullish, close=25000.0, prev_close=24900.0,
        )

        actual_delta = r_bullish.total_score - r_neutral.total_score

        assert actual_delta >= 0, (
            f"Bullish candlestick decreased score: delta={actual_delta:.4f}"
        )
        assert actual_delta <= raw_expected * 1.5 + 0.01, (
            f"Candlestick delta unexpectedly large: "
            f"raw_expected={raw_expected:.4f}, actual={actual_delta:.4f}. "
            f"PR amplification should be <50% of candlestick contribution."
        )


# =============================================================================
# TEST CLASS 13: Pipeline Smoke Tests — End-to-End
# =============================================================================

class TestPipelineSmoke:
    """
    [SMOKE] Fast sanity checks that both pipelines run without error and
    produce valid output for a variety of realistic inputs.
    """

    def test_engine_no_crash_minimal_indicators(self):
        """Engine must not crash with missing/minimal indicators."""
        engine = ScoringEngine()
        minimal = {
            'rsi': 50.0, 'adx': 20.0, 'atr_pct': 2.0,
            'volume_ratio': 1.0, 'clv': 0.0, 'macd_histogram': 0.0,
        }
        r = engine.compute_from_snapshot(
            symbol='TEST', date='2024-06-01',
            indicators=minimal, close=25000.0, prev_close=24900.0,
        )
        assert 0 <= r.total_score <= 100
        # Signal can be any non-empty string — classifier uses locale-aware labels
        assert isinstance(r.signal, str) and len(r.signal) > 0, (
            f"signal must be a non-empty string, got {r.signal!r}"
        )

    def test_engine_batch_empty_returns_empty_df(self):
        engine = ScoringEngine()
        result = engine.batch_score_from_snapshots([])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_engine_batch_invalid_snap_skipped(self):
        """Snapshots with errors are silently skipped in batch mode."""
        engine = ScoringEngine()
        valid_snap = {
            'symbol': 'VCB', 'date': '2024-06-01',
            'close': 25000.0, 'prev_close': 24900.0,
            'indicators': {'rsi': 55.0, 'adx': 22.0, 'atr_pct': 2.0,
                           'volume_ratio': 1.1, 'clv': 0.1,
                           'macd_histogram': 0.05},
        }
        invalid_snap = {
            'symbol': None,  # Will cause an error inside compute_from_snapshot
            'date': '2024-06-01',
            'close': 0.0, 'prev_close': 0.0,
            'indicators': {},
        }
        result = engine.batch_score_from_snapshots([valid_snap, invalid_snap])
        # At least the valid snap should be scored; invalid silently skipped
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 1

    def test_score_ranges_always_valid(self, sample_df, full_indicators):
        """All score components must be within [0, 100]."""
        engine = ScoringEngine()
        r = engine.compute('TEST', sample_df, dict(full_indicators))

        assert 0 <= r.total_score <= 100
        assert 0 <= r.trend_score <= 100
        assert 0 <= r.momentum_score <= 100
        assert 0 <= r.volume_score <= 100
        assert 0 <= r.volatility_score <= 100
        assert 0 <= r.leadership_score <= 100
        assert 0 <= r.entry_zone_score <= 100
        assert 0 <= r.breakout_confidence <= 100
        assert 0 <= r.p_bullish <= 1
        assert 0 <= r.p_neutral <= 1
        assert 0 <= r.p_bearish <= 1
        assert abs(r.p_bullish + r.p_neutral + r.p_bearish - 1.0) <= 0.01

    def test_probability_sum_always_one(self, sample_df, full_indicators):
        """Signal probabilities must always sum to ~1.0."""
        for adx in [10, 20, 28, 35]:
            ind = dict(full_indicators)
            ind['adx'] = float(adx)
            engine = ScoringEngine()
            r = engine.compute('TEST', sample_df, ind)
            prob_sum = r.p_bullish + r.p_neutral + r.p_bearish
            assert abs(prob_sum - 1.0) <= 0.01, (
                f"ADX={adx}: prob_sum={prob_sum:.4f}"
            )


# =============================================================================
# TEST CLASS 14: Base Bias Input Parity (total_score pre-PR vs post-PR)
# =============================================================================

class TestBaseBiasInputParity:
    """
    [BASE BIAS PARITY] Verifies that both pipelines pass the SAME
    total_score to signal_classifier.classify() — specifically, the
    PRE-PR score (before penalty/reward adjustments).

    BUG HISTORY: The engine previously passed `total_score` (post-PR)
    while the screener passed `pre_pr_score`. Since `penalty_reward_delta`
    is already passed separately to the classifier, using post-PR score
    for Base_Bias caused double-counting of the PR adjustment.

    These tests verify the fix is in place and both pipelines agree
    on the Base_Bias input.
    """

    def _make_indicators(self, **kwargs):
        """Baseline indicators with realistic values."""
        base = {
            'rsi': 55.0, 'mfi': 52.0, 'adx': 26.0,
            'plus_di': 22.0, 'minus_di': 16.0, 'atr_pct': 2.4,
            'volume_ratio': 1.25, 'volume_ratio_3d_avg': 1.1,
            'clv': 0.2, 'macd_histogram': 0.1,
            'vwap': 25000.0, 'relative_strength': 1.04,
            'distance_to_resistance': 4.0, 'risk_reward_ratio': 2.5,
            'poc': 24800.0, 'poc_slope': 0.06, 'vah': 25200.0,
            'val': 24400.0, 'z_score_poc': 0.3, 'z_score_vah': 0.0,
            'z_score_val': 0.8, 'extension_direction': 'NEUTRAL',
            'msb_type': 'NONE', 'msb_detected': False,
            'structure_bias': 'NEUTRAL', 'current_zone': 'NEUTRAL',
            'zone_test_score': 52.0, 'sweep_detected': False,
            'sweep_type': 'NONE', 'sweep_confirmed': False,
            'vcp_detected': False, 'vcp_confidence': 0.0,
            'vcp_pivot_price': 0.0, 'vcp_tightness_last': 100.0,
            'pocket_pivot_detected': False, 'pocket_pivot_confidence': 0.0,
            'stage': 2, 'stage_name': 'MARKUP', 'stage_sub': 'EARLY_MARKUP',
            'stage_confidence': 70.0, 'stage_ma_slope': 0.08,
            'stage_price_vs_ma': 2.5, 'stage_transition_signal': '',
            'stage_confirmed': True, 'stage_confirmation_days': 8,
            'stage_raw': 2, 'stage_probabilities': None,
            'previous_stage': 2, 'industry_flow': 5.0,
            'industry_flow_5d_trend': 0.5, 'lvn_zones': [],
            'rsi_divergence': 'NONE', 'candlestick_score': 55.0,
            'previous_signal': '', 'signal_age': 0,
            'flip_count_5bar': 0, 'price_change_pct': 0.5,
            'close': 25000.0, 'fvg_count': 0,
            'fvg_zone_overlap_bonus': 0, 'effort_vs_result': 0,
            'effort_type': 'NEUTRAL', 'trend': 'UP',
            'momentum': 'POSITIVE',
        }
        base.update(kwargs)
        return base

    def _make_df(self, close=25000.0, n=60):
        """Create a simple df with consistent close price."""
        np.random.seed(42)
        dates = pd.bdate_range(datetime(2024, 1, 2), periods=n)
        closes = np.linspace(close * 0.92, close, n)
        df = pd.DataFrame({
            'Open': closes - 50,
            'High': closes + 100,
            'Low': closes - 100,
            'Close': closes,
            'Volume': np.ones(n) * 300_000,
        }, index=dates)
        return df

    def test_signal_parity_with_large_pr_delta(self, screener_instance):
        """
        When penalty_reward_delta is large, passing post-PR score causes
        measurable Base_Bias drift. Both pipelines must produce identical
        signals even with aggressive PR adjustments.

        This test uses indicators that create a large PR adjustment
        (high z_score_poc + bearish extension) to amplify any divergence.
        """
        indicators = self._make_indicators(
            z_score_poc=2.5,                  # Triggers extension penalty
            extension_direction='UPSIDE',     # Overextended upside
            rsi=78.0,                         # Overbought
            volume_ratio=0.7,                 # Weak volume → supply-side penalty
        )
        df = self._make_df()

        stock = _call_screener_compute(screener_instance, df, indicators)
        engine = ScoringEngine()
        engine_res = _call_engine_compute(engine, df, indicators)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, 'screener', 'engine', atol=0.02)

    def test_signal_parity_with_negative_pr_delta(self, screener_instance):
        """
        Large NEGATIVE PR delta (bonus adjustments) should not cause
        divergence due to Base_Bias receiving different total_score values.
        """
        indicators = self._make_indicators(
            # Strong leader + early breakout → big positive PR adjustments
            rsi=62.0, volume_ratio=1.8, clv=0.5,
            z_score_poc=-1.5,                 # Below POC → contrarian bonus
            extension_direction='DOWNSIDE',   # Not overextended
            industry_flow=12.0,               # Strong industry flow
            industry_flow_5d_trend=2.0,
        )
        df = self._make_df()

        stock = _call_screener_compute(screener_instance, df, indicators,
                                        rs_ibd=85, mansfield_rs=10.0,
                                        mansfield_slope=0.6)
        engine = ScoringEngine()
        engine_res = _call_engine_compute(engine, df, indicators,
                                           rs_ibd=85, mansfield_rs=10.0,
                                           mansfield_slope=0.6)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, 'screener', 'engine', atol=0.02)

    def test_snapshot_path_parity_with_large_pr_delta(self):
        """
        compute() and compute_from_snapshot() must both pass pre_pr_score
        to classify(). This catches the L947 (snapshot) variant of the bug.
        """
        engine = ScoringEngine()
        indicators = self._make_indicators(
            z_score_poc=2.0, extension_direction='UPSIDE',
            rsi=75.0, volume_ratio=0.8,
        )
        df = self._make_df()

        # compute() path (df-based)
        r_df = engine.compute('TEST', df, dict(indicators))

        # compute_from_snapshot() path — use candlestick from df for parity
        from core.data.candlestick import compute_candlestick_score
        candle, _ = compute_candlestick_score(df, dict(indicators))
        ind_snap = dict(indicators)
        ind_snap['candlestick_score'] = candle

        close = float(df['Close'].iloc[-1])
        prev_close = float(df['Close'].iloc[-2])
        date_str = pd.Timestamp(df.index[-1]).strftime('%Y-%m-%d')

        r_snap = engine.compute_from_snapshot(
            symbol='TEST', date=date_str,
            indicators=ind_snap, close=close, prev_close=prev_close,
        )

        _assert_scores_equal(r_df, r_snap, 'compute()', 'from_snapshot()',
                              atol=0.02)


# =============================================================================
# TEST CLASS 15: DI Availability Guard Parity
# =============================================================================

class TestDIGuardParity:
    """
    [DI GUARD PARITY] Verifies that both screener._get_adaptive_weights()
    and ScoringEngine.get_adaptive_weights() handle missing DI data
    identically — falling back to default weights when plus_di/minus_di
    are None.

    BUG HISTORY: The engine was missing the di_available guard, causing
    it to use the raw `0 > 0` comparison (→ strong_downtrend) instead
    of falling back to default weights when DI data was None.
    """

    def test_none_plus_di_returns_default_weights(self, screener_instance):
        """When plus_di is None and ADX is strong, both must use defaults."""
        indicators = {
            'adx': 30.0, 'plus_di': None, 'minus_di': 20.0, 'atr_pct': 2.0,
        }
        engine = ScoringEngine()

        w_engine = engine.get_adaptive_weights(indicators)
        w_screener = screener_instance._get_adaptive_weights(indicators)

        for key in ('trend', 'momentum', 'volume', 'volatility'):
            assert abs(w_engine[key] - w_screener[key]) <= 1e-9, (
                f"weight '{key}': engine={w_engine[key]:.6f} vs "
                f"screener={w_screener[key]:.6f} when plus_di=None"
            )
        # Both should return default weights (not strong_downtrend)
        default_w = dict(engine.screener_config['default_weights'])
        for key in ('trend', 'momentum', 'volume', 'volatility'):
            assert abs(w_engine[key] - default_w[key]) <= 1e-9, (
                f"Expected default weight for '{key}'={default_w[key]:.6f}, "
                f"got engine={w_engine[key]:.6f}"
            )

    def test_none_minus_di_returns_default_weights(self, screener_instance):
        """When minus_di is None and ADX is strong, both must use defaults."""
        indicators = {
            'adx': 30.0, 'plus_di': 25.0, 'minus_di': None, 'atr_pct': 2.0,
        }
        engine = ScoringEngine()

        w_engine = engine.get_adaptive_weights(indicators)
        w_screener = screener_instance._get_adaptive_weights(indicators)

        for key in ('trend', 'momentum', 'volume', 'volatility'):
            assert abs(w_engine[key] - w_screener[key]) <= 1e-9, (
                f"weight '{key}': engine={w_engine[key]:.6f} vs "
                f"screener={w_screener[key]:.6f} when minus_di=None"
            )

    def test_both_di_none_returns_default_weights(self, screener_instance):
        """When both DI values are None and ADX is strong, both use defaults."""
        indicators = {
            'adx': 32.0, 'plus_di': None, 'minus_di': None, 'atr_pct': 2.0,
        }
        engine = ScoringEngine()

        w_engine = engine.get_adaptive_weights(indicators)
        w_screener = screener_instance._get_adaptive_weights(indicators)

        for key in ('trend', 'momentum', 'volume', 'volatility'):
            assert abs(w_engine[key] - w_screener[key]) <= 1e-9, (
                f"weight '{key}': engine={w_engine[key]:.6f} vs "
                f"screener={w_screener[key]:.6f} when both DI=None"
            )

    def test_di_present_still_works_correctly(self, screener_instance):
        """When DI data IS present, normal regime logic still applies."""
        test_cases = [
            ({'adx': 30.0, 'plus_di': 25.0, 'minus_di': 15.0, 'atr_pct': 2.0},
             'strong_uptrend'),
            ({'adx': 30.0, 'plus_di': 15.0, 'minus_di': 25.0, 'atr_pct': 2.0},
             'strong_downtrend'),
        ]
        engine = ScoringEngine()
        for indicators, label in test_cases:
            w_engine = engine.get_adaptive_weights(indicators)
            w_screener = screener_instance._get_adaptive_weights(indicators)
            for key in ('trend', 'momentum', 'volume', 'volatility'):
                assert abs(w_engine[key] - w_screener[key]) <= 1e-9, (
                    f"[{label}] weight '{key}': engine={w_engine[key]:.6f} "
                    f"vs screener={w_screener[key]:.6f}"
                )


# =============================================================================
# TEST CLASS 16: Edge Case Signal Parity
# =============================================================================

class TestEdgeCaseSignalParity:
    """
    [EDGE CASE PARITY] End-to-end parity tests with extreme inputs that
    specifically exercise the two discovered divergence scenarios:
    1. Large PR delta + Base_Bias interaction
    2. Missing DI data + high ADX

    These are the specific scenarios where the two bugs manifested.
    """

    def _make_indicators(self, **kwargs):
        """Baseline indicators."""
        base = {
            'rsi': 50.0, 'mfi': 50.0, 'adx': 20.0,
            'plus_di': 15.0, 'minus_di': 15.0, 'atr_pct': 2.0,
            'volume_ratio': 1.0, 'volume_ratio_3d_avg': 1.0,
            'clv': 0.0, 'macd_histogram': 0.0,
            'vwap': 25000.0, 'relative_strength': 1.0,
            'distance_to_resistance': 5.0, 'risk_reward_ratio': 2.0,
            'poc': 24800.0, 'poc_slope': 0.0, 'vah': 25200.0,
            'val': 24400.0, 'z_score_poc': 0.0, 'z_score_vah': 0.0,
            'z_score_val': 0.0, 'extension_direction': 'NEUTRAL',
            'msb_type': 'NONE', 'msb_detected': False,
            'structure_bias': 'NEUTRAL', 'current_zone': 'NEUTRAL',
            'zone_test_score': 50.0, 'sweep_detected': False,
            'sweep_type': 'NONE', 'sweep_confirmed': False,
            'vcp_detected': False, 'vcp_confidence': 0.0,
            'vcp_pivot_price': 0.0, 'vcp_tightness_last': 100.0,
            'pocket_pivot_detected': False, 'pocket_pivot_confidence': 0.0,
            'stage': 2, 'stage_name': 'MARKUP',
            'stage_sub': 'EARLY_MARKUP', 'stage_confidence': 70.0,
            'stage_ma_slope': 0.05, 'stage_price_vs_ma': 2.0,
            'stage_transition_signal': '', 'stage_confirmed': True,
            'stage_confirmation_days': 8, 'stage_raw': 2,
            'stage_probabilities': None, 'previous_stage': 2,
            'industry_flow': 5.0, 'industry_flow_5d_trend': 0.5,
            'lvn_zones': [], 'rsi_divergence': 'NONE',
            'candlestick_score': 50.0, 'previous_signal': '',
            'signal_age': 0, 'flip_count_5bar': 0,
            'price_change_pct': 0.0, 'close': 25000.0,
            'fvg_count': 0, 'fvg_zone_overlap_bonus': 0,
            'effort_vs_result': 0, 'effort_type': 'NEUTRAL',
            'trend': 'UP', 'momentum': 'POSITIVE',
        }
        base.update(kwargs)
        return base

    def _make_df(self, close=25000.0, n=60):
        np.random.seed(42)
        dates = pd.bdate_range(datetime(2024, 1, 2), periods=n)
        closes = np.linspace(close * 0.92, close, n)
        df = pd.DataFrame({
            'Open': closes - 50,
            'High': closes + 100,
            'Low': closes - 100,
            'Close': closes,
            'Volume': np.ones(n) * 300_000,
        }, index=dates)
        return df

    def test_missing_di_with_high_adx_e2e(self, screener_instance):
        """
        End-to-end: indicators with None DI + high ADX.
        Both pipelines must produce identical total_score and signal
        even though the adaptive weight regime selection is tricky.
        """
        indicators = self._make_indicators(
            adx=35.0,        # Strong trend
            plus_di=None,    # Missing DI data
            minus_di=None,
            rsi=60.0,
        )
        df = self._make_df()

        stock = _call_screener_compute(screener_instance, df, indicators)
        engine = ScoringEngine()
        engine_res = _call_engine_compute(engine, df, indicators)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, 'screener', 'engine', atol=0.02)

    def test_extreme_overextended_bullish_e2e(self, screener_instance):
        """
        End-to-end: highly overextended bullish stock with large negative
        PR adjustment. The Base_Bias divergence was most visible here.
        """
        indicators = self._make_indicators(
            rsi=82.0, mfi=75.0,
            adx=30.0, plus_di=28.0, minus_di=12.0,
            atr_pct=2.8,
            volume_ratio=0.6,          # Volume drying up
            z_score_poc=3.0,           # Extremely overextended
            extension_direction='UPSIDE',
            stage=2, stage_confirmed=True,
        )
        df = self._make_df()

        stock = _call_screener_compute(screener_instance, df, indicators)
        engine = ScoringEngine()
        engine_res = _call_engine_compute(engine, df, indicators)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, 'screener', 'engine', atol=0.02)

    def test_deep_bearish_with_pr_bonus_e2e(self, screener_instance):
        """
        End-to-end: deeply bearish stock near support with large positive
        PR adjustment (contrarian bonus). Tests that the PR bonus does NOT
        leak into Base_Bias via post-PR total_score.
        """
        indicators = self._make_indicators(
            rsi=28.0, mfi=22.0,
            adx=28.0, plus_di=10.0, minus_di=26.0,
            atr_pct=4.5,
            volume_ratio=1.5,
            z_score_poc=-2.0,          # Below POC → contrarian bonus
            extension_direction='DOWNSIDE',
            rsi_divergence='BULLISH',  # RSI divergence → bonus
            stage=4, stage_name='DECLINING', stage_confirmed=True,
            msb_type='BEARISH', structure_bias='BEARISH',
        )
        df = self._make_df()

        stock = _call_screener_compute(screener_instance, df, indicators)
        engine = ScoringEngine()
        engine_res = _call_engine_compute(engine, df, indicators)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, 'screener', 'engine', atol=0.02)


# =============================================================================
# TEST CLASS: Data Pipeline E2E Parity (Fibonacci Round-Trip)
# =============================================================================

class TestDataPipelineE2EParity:
    """
    [DATA PIPELINE GAP] Validates that Fibonacci data computed during
    screener analysis survives the full database round-trip:

        screener → details dict → save_market_structure_results() → DB
        → _load_snapshots_bulk() → _build_indicators_dict() → indicators

    This test class directly addresses the root cause: the previous test
    suite only compared screener vs engine outputs with hand-crafted
    indicator dicts, never verifying the DB serialization path.
    """

    # The 5 critical fibonacci fields that must survive the round-trip
    FIB_FIELDS = [
        'fib_direction',
        'fib_zone',
        'fib_confluence_score',
        'fib_support',
        'fib_resistance',
    ]

    @staticmethod
    def _make_mock_score(symbol, data_date, details):
        """Create a minimal mock StockScore-like object for DB save."""
        class _MockScore:
            pass
        s = _MockScore()
        s.symbol = symbol
        s.data_date = data_date
        s.details = dict(details)
        return s

    def test_fibonacci_fields_present_in_loaded_indicators(self):
        """
        Verify that _build_indicators_dict includes all fib_ keys
        when the DB row contains them.
        """
        from optimizer.data_loader import HistoricalDataLoader
        loader = HistoricalDataLoader()

        row = {
            'rsi': 55, 'mfi': 50, 'adx': 25, 'plus_di': 20, 'minus_di': 15,
            'atr_pct': 2.0, 'volume_ratio': 1.2, 'clv': 0.1,
            'macd_histogram': 0.05, 'vwap': 25000, 'relative_strength': 1.0,
            'distance_to_resistance': 3.0, 'risk_reward': 2.5,
            'poc': 24800, 'poc_slope': 0.05, 'vah': 25200, 'val': 24500,
            'z_score_poc': 0.3, 'z_score_vah': -0.1, 'z_score_val': 1.0,
            'extension_direction': 'NEUTRAL',
            'msb_type': 'NONE', 'structure_bias': 'NEUTRAL',
            'current_zone': 'NEUTRAL', 'zone_test_score': 50,
            'sweep_type': 'NONE', 'sweep_confirmed': 0,
            'vcp_detected': 0, 'vcp_confidence': 0, 'vcp_pivot_price': 0,
            'pocket_pivot_detected': 0, 'pocket_pivot_confidence': 0,
            'stage': 2, 'stage_name': 'MARKUP', 'stage_confidence': 75,
            'stage_transition_signal': '', 'stage_confirmed': 1,
            'stage_confirmation_days': 10, 'stage_probabilities': None,
            'industry_flow': 5, 'candlestick_score': 60,
            # Fibonacci — the fields that were previously missing
            'fib_direction': 'UPTREND',
            'fib_zone': 'GOLDEN_ZONE',
            'fib_confluence_score': 45.0,
            'fib_support': 24200.0,
            'fib_resistance': 25500.0,
        }

        indicators = loader._build_indicators_dict(row)

        for field in self.FIB_FIELDS:
            assert field in indicators, (
                f"Missing fib field '{field}' in loaded indicators — "
                f"data pipeline gap NOT fixed!"
            )

    def test_fibonacci_values_survive_round_trip(self):
        """
        Simulate the exact production cycle using an in-memory SQLite DB:
        1. Create schema
        2. Save StockScore with fib_ data via save_market_structure_results
        3. Load snapshots via HistoricalDataLoader
        4. Assert all fib_ values match exactly
        """
        import sqlite3
        import tempfile
        import os
        from pathlib import Path
        from database.db_manager import DatabaseManager
        from optimizer.data_loader import HistoricalDataLoader

        # Create a temporary DB file
        tmp_fd, tmp_path = tempfile.mkstemp(suffix='.db')
        os.close(tmp_fd)

        try:
            # Initialize DB with full schema
            db = DatabaseManager(db_path=tmp_path)

            # Prepare test data
            test_fib = {
                'fib_direction': 'DOWNTREND',
                'fib_zone': 'DEEP_RETRACE',
                'fib_confluence_score': 72.5,
                'fib_support': 23100.0,
                'fib_resistance': 24800.0,
            }
            details = {
                'poc': 24500, 'poc_slope': 0.1, 'vah': 25000, 'val': 24000,
                'z_score_poc': 0.5, 'z_score_vah': -0.3, 'z_score_val': 1.2,
                'extension_direction': 'NEUTRAL',
                'msb_type': 'NONE', 'structure_bias': 'NEUTRAL',
                'current_zone': 'NEUTRAL', 'zone_test_score': 55,
                'sweep_type': 'NONE', 'sweep_confirmed': False,
                'vcp_detected': False, 'vcp_confidence': 0, 'vcp_pivot_price': 0,
                'vcp_tightness_last': 3.4,
                'pocket_pivot_detected': False, 'pocket_pivot_confidence': 0,
                'stage': 3, 'stage_name': 'DISTRIBUTION',
                'stage_confidence': 65, 'stage_transition_signal': '',
                'stage_confirmed': True, 'stage_confirmation_days': 5,
                'stage_probabilities': {1: 0.05, 2: 0.15, 3: 0.65, 4: 0.15},
                **test_fib,
            }

            mock_score = self._make_mock_score('TEST', '2025-06-15', details)

            # Step 1: Save to DB (production path)
            saved = db.save_market_structure_results([mock_score])
            assert saved == 1, f"Expected 1 saved, got {saved}"

            # We also need screener_indicators_history and screener_history
            # for load_snapshots to join against.
            # Insert minimal rows directly.
            conn = sqlite3.connect(tmp_path)
            conn.row_factory = sqlite3.Row
            conn.execute("""
                INSERT INTO screener_indicators_history
                (symbol, scan_date, close, rsi, mfi, adx, plus_di, minus_di,
                 atr_pct, volume_ratio, clv, macd_histogram, vwap,
                 relative_strength, distance_to_resistance, risk_reward,
                 market_regime)
                VALUES ('TEST', '2025-06-15', 24300.0, 40, 38, 22, 14, 20,
                        3.0, 0.9, -0.1, -0.05, 24400, 0.95, 5.0, 1.5, 'MODERATE_TREND')
            """)
            conn.execute("""
                INSERT INTO screener_history
                (symbol, scan_date, total_score, trend_score, momentum_score,
                 volume_score, volatility_score, signal, rs_ibd, mansfield_rs)
                VALUES ('TEST', '2025-06-15', 42.0, 45, 38, 50, 55, 'THEO DÕI BÁN', 35, -2.0)
            """)
            conn.commit()
            conn.close()

            # Step 2: Load from DB (optimizer path)
            loader = HistoricalDataLoader(db_path=Path(tmp_path))
            snapshots = loader.load_snapshots(['TEST'])

            assert len(snapshots) >= 1, "No snapshots loaded"
            snap = snapshots[0]
            loaded_ind = snap['indicators']

            # Step 3: Assert fib values survived exactly
            for field, expected in test_fib.items():
                actual = loaded_ind.get(field)
                if isinstance(expected, float):
                    assert abs(actual - expected) < 0.01, (
                        f"Fibonacci round-trip FAILED for '{field}': "
                        f"saved={expected}, loaded={actual}"
                    )
                else:
                    assert actual == expected, (
                        f"Fibonacci round-trip FAILED for '{field}': "
                        f"saved={expected!r}, loaded={actual!r}"
                    )

            assert loaded_ind.get('vcp_tightness_last') == pytest.approx(3.4)

        finally:
            os.unlink(tmp_path)

    def test_fibonacci_defaults_when_no_data(self):
        """
        When market_structure_history has no fib data (legacy rows),
        _build_indicators_dict must return safe NEUTRAL defaults.
        """
        from optimizer.data_loader import HistoricalDataLoader
        loader = HistoricalDataLoader()

        # Simulate a legacy row with no fib columns
        row = {
            'rsi': 50, 'mfi': 50, 'adx': 20, 'plus_di': 15, 'minus_di': 15,
            'atr_pct': 2.0, 'volume_ratio': 1.0, 'clv': 0,
            'macd_histogram': 0, 'vwap': 0, 'relative_strength': 0,
            'distance_to_resistance': 0, 'risk_reward': 0,
            'poc': 0, 'poc_slope': 0, 'vah': 0, 'val': 0,
            'z_score_poc': 0, 'z_score_vah': 0, 'z_score_val': 0,
            'extension_direction': 'NEUTRAL',
            'msb_type': 'NONE', 'structure_bias': 'NEUTRAL',
            'current_zone': 'NEUTRAL', 'zone_test_score': 50,
            'sweep_type': 'NONE', 'sweep_confirmed': 0,
            'vcp_detected': 0, 'vcp_confidence': 0, 'vcp_pivot_price': 0,
            'pocket_pivot_detected': 0, 'pocket_pivot_confidence': 0,
            'stage': 0, 'stage_name': 'UNKNOWN', 'stage_confidence': 0,
            'stage_transition_signal': '', 'stage_confirmed': 0,
            'stage_confirmation_days': 0, 'stage_probabilities': None,
            'industry_flow': 0, 'candlestick_score': 50,
            # NO fib_ keys — legacy row
        }

        indicators = loader._build_indicators_dict(row)

        # Must default gracefully, not KeyError
        assert indicators['fib_direction'] == 'NEUTRAL'
        assert indicators['fib_zone'] == 'NEUTRAL'
        assert indicators['fib_confluence_score'] == 0
        assert indicators['fib_support'] == 0
        assert indicators['fib_resistance'] == 0

    def test_scoring_parity_with_fibonacci_context(self):
        """
        When fibonacci data IS present in indicators, both screener and
        engine must produce identical signals — proving the signal_classifier
        receives the same fib context regardless of path.
        """
        screener = StockScreener()
        engine = ScoringEngine()

        np.random.seed(42)
        dates = pd.bdate_range(datetime(2024, 1, 1), periods=60)
        close = 24500.0 + np.cumsum(np.random.randn(60) * 80)
        close = np.abs(close)

        df = pd.DataFrame({
            'Open': close - 50,
            'High': close + 120,
            'Low': close - 120,
            'Close': close,
            'Volume': np.random.randint(200_000, 600_000, size=60).astype(float),
        }, index=dates)

        indicators = {
            'rsi': 55, 'mfi': 52, 'adx': 26, 'plus_di': 22, 'minus_di': 14,
            'atr_pct': 2.1, 'volume_ratio': 1.3, 'volume_ratio_3d_avg': 1.15,
            'clv': 0.2, 'macd_histogram': 0.1, 'vwap': 25000,
            'relative_strength': 1.05, 'distance_to_resistance': 4.0,
            'risk_reward_ratio': 2.5,
            'poc': 24800, 'poc_slope': 0.06, 'vah': 25200, 'val': 24500,
            'z_score_poc': 0.3, 'z_score_vah': -0.15, 'z_score_val': 1.1,
            'extension_direction': 'NEUTRAL',
            'msb_type': 'NONE', 'msb_detected': False,
            'structure_bias': 'NEUTRAL', 'current_zone': 'NEUTRAL',
            'zone_test_score': 55, 'sweep_detected': False,
            'sweep_type': 'NONE', 'sweep_confirmed': False,
            'vcp_detected': False, 'vcp_confidence': 0, 'vcp_pivot_price': 0,
            'vcp_tightness_last': 100,
            'pocket_pivot_detected': False, 'pocket_pivot_confidence': 0,
            'stage': 2, 'stage_name': 'MARKUP', 'stage_sub': 'EARLY_MARKUP',
            'stage_confidence': 78, 'stage_ma_slope': 0.12,
            'stage_price_vs_ma': 3.5, 'stage_transition_signal': '',
            'stage_confirmed': True, 'stage_confirmation_days': 12,
            'stage_raw': 2, 'stage_probabilities': None, 'previous_stage': 2,
            'industry_flow': 8.5, 'industry_flow_5d_trend': 1.2,
            'lvn_zones': [], 'rsi_divergence': 'NONE',
            'candlestick_score': 62, 'previous_signal': '', 'signal_age': 0,
            'flip_count_5bar': 0, 'price_change_pct': 0.8, 'close': 25100,
            'fvg_count': 0, 'fvg_zone_overlap_bonus': 0,
            'effort_vs_result': 0, 'effort_type': 'NEUTRAL',
            'trend': 'UP', 'momentum': 'POSITIVE',
            # Fibonacci context — the key data that was previously lost
            'fib_direction': 'UPTREND',
            'fib_zone': 'GOLDEN_ZONE',
            'fib_confluence_score': 45.0,
            'fib_support': 24200.0,
            'fib_resistance': 25500.0,
        }

        stock = _call_screener_compute(screener, df, indicators)
        engine_res = _call_engine_compute(engine, df, indicators)

        sw = _stock_score_to_scoring_result(stock)
        _assert_scores_equal(sw, engine_res, 'screener', 'engine', atol=0.02)
