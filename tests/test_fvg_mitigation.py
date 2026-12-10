#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regression Tests for FVG Mitigation Logic

Validates two bugs fixed in detect_fvg:
1. Historical mitigation: FVG is mitigated if price ever entered the zone (not just current price)
2. Off-by-one prevention: Formation candle (i+2) must not self-mitigate the FVG
"""

import pytest
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.data.market_structure import MarketStructure, FVGZone


def _make_df(ohlcv_rows: list) -> pd.DataFrame:
    """
    Build DataFrame from explicit OHLCV rows.
    
    Args:
        ohlcv_rows: List of (Open, High, Low, Close, Volume) tuples
        
    Returns:
        DataFrame with DatetimeIndex
    """
    dates = pd.date_range(end=datetime.now(), periods=len(ohlcv_rows), freq='B')
    data = {
        'Open':   [r[0] for r in ohlcv_rows],
        'High':   [r[1] for r in ohlcv_rows],
        'Low':    [r[2] for r in ohlcv_rows],
        'Close':  [r[3] for r in ohlcv_rows],
        'Volume': [r[4] for r in ohlcv_rows],
    }
    return pd.DataFrame(data, index=dates)


def _make_base_rows(n: int = 30, base_price: float = 100.0) -> list:
    """Generate N rows of flat base candles (no FVG, no gap)."""
    rows = []
    for i in range(n):
        p = base_price + i * 0.1
        rows.append((p, p + 0.5, p - 0.5, p, 1_000_000))
    return rows


class TestFVGHistoricalMitigation:
    """Bug 1: FVG should be mitigated if price EVER entered the zone after formation."""

    def setup_method(self):
        self.ms = MarketStructure()

    def test_bullish_fvg_mitigated_by_past_dip(self):
        """
        Scenario: Bullish FVG formed, price later dips INTO zone, then rallies back.
        Expected: FVG should NOT appear in results (mitigated).
        
        Candle layout:
          [0..29]: flat base ~100
          [30]: candle 1 — high=103 (defines FVG bottom)
          [31]: candle 2 — impulse candle (middle)
          [32]: candle 3 — low=106 (defines FVG top), creates gap [103, 106]
          [33]: price stays above gap (high=110, low=107)
          [34]: price DIPS into gap (low=104, enters [103,106] zone) — MITIGATION
          [35..39]: price rallies back above (close=112)
        """
        rows = _make_base_rows(30)
        # Candle i=30: high=103
        rows.append((100, 103, 99, 102, 2_000_000))
        # Candle i=31: impulse (middle candle of FVG triplet)
        rows.append((103, 108, 103, 107, 5_000_000))
        # Candle i=32: low=106 > high[30]=103 → Bullish FVG zone [103, 106]
        rows.append((107, 110, 106, 109, 3_000_000))
        # Candle i=33: stays above
        rows.append((109, 111, 107, 110, 2_000_000))
        # Candle i=34: DIPS into FVG zone (low=104 <= 106=price_high)
        rows.append((110, 111, 104, 108, 2_500_000))
        # Candles 35-39: rallies back above
        for j in range(5):
            p = 110 + j
            rows.append((p, p + 2, p - 1, p + 1, 2_000_000))

        df = _make_df(rows)
        result = self.ms.detect_fvg(df, lookback=30)

        # The Bullish FVG [103, 106] was mitigated at candle 34 → should NOT be in results
        bullish_fvgs = [f for f in result if f.type == 'BULLISH'
                        and f.price_low <= 103.5 and f.price_high >= 105.5]
        assert len(bullish_fvgs) == 0, \
            f"Bullish FVG [103,106] should be mitigated by past dip, got {bullish_fvgs}"

    def test_bullish_fvg_never_mitigated(self):
        """
        Scenario: Bullish FVG formed, price stays above zone forever.
        Expected: FVG should appear in results (unfilled).
        """
        rows = _make_base_rows(30)
        # Candle i=30: high=103
        rows.append((100, 103, 99, 102, 2_000_000))
        # Candle i=31: impulse
        rows.append((103, 108, 103, 107, 5_000_000))
        # Candle i=32: low=106 > high[30]=103 → Bullish FVG [103, 106]
        rows.append((107, 110, 106, 109, 3_000_000))
        # Candles 33-39: all stay ABOVE 106 (never mitigated)
        for j in range(7):
            p = 110 + j
            rows.append((p, p + 2, p + 0.5, p + 1, 2_000_000))

        df = _make_df(rows)
        result = self.ms.detect_fvg(df, lookback=30)

        bullish_fvgs = [f for f in result if f.type == 'BULLISH'
                        and f.price_low <= 103.5 and f.price_high >= 105.5]
        assert len(bullish_fvgs) >= 1, \
            f"Bullish FVG [103,106] should be unfilled (price never dipped back), got {result}"

    def test_bearish_fvg_mitigated_by_past_rally(self):
        """
        Scenario: Bearish FVG formed, price later rallies INTO zone, then drops back.
        Expected: FVG should NOT appear in results (mitigated).
        
        Candle layout:
          [30]: candle 1 — low=107 (defines FVG top)
          [31]: impulse down
          [32]: candle 3 — high=104 < low[30]=107 → Bearish FVG [104, 107]
          [33]: stays below
          [34]: RALLIES into zone (high=105, enters [104,107]) — MITIGATION
          [35..39]: drops back below
        """
        rows = _make_base_rows(30, base_price=110)
        # Candle 30: low=107
        rows.append((110, 111, 107, 108, 2_000_000))
        # Candle 31: impulse down
        rows.append((107, 107, 102, 103, 5_000_000))
        # Candle 32: high=104 < low[30]=107 → Bearish FVG [104, 107]
        rows.append((103, 104, 100, 101, 3_000_000))
        # Candle 33: stays below
        rows.append((101, 103, 99, 100, 2_000_000))
        # Candle 34: RALLIES into zone (high=105 >= price_low=104) — MITIGATION
        rows.append((100, 105, 99, 102, 2_500_000))
        # Candles 35-39: drops back
        for j in range(5):
            p = 98 - j
            rows.append((p, p + 1, p - 1, p, 2_000_000))

        df = _make_df(rows)
        result = self.ms.detect_fvg(df, lookback=30)

        bearish_fvgs = [f for f in result if f.type == 'BEARISH'
                        and f.price_low <= 104.5 and f.price_high >= 106.5]
        assert len(bearish_fvgs) == 0, \
            f"Bearish FVG [104,107] should be mitigated by past rally, got {bearish_fvgs}"

    def test_bearish_fvg_never_mitigated(self):
        """
        Scenario: Bearish FVG formed, price stays below zone forever.
        Expected: FVG should appear in results (unfilled).
        """
        rows = _make_base_rows(30, base_price=110)
        # Candle 30: low=107
        rows.append((110, 111, 107, 108, 2_000_000))
        # Candle 31: impulse down
        rows.append((107, 107, 102, 103, 5_000_000))
        # Candle 32: high=104 < low[30]=107 → Bearish FVG [104, 107]
        rows.append((103, 104, 100, 101, 3_000_000))
        # Candles 33-39: all stay BELOW 104 (never mitigated)
        for j in range(7):
            p = 98 - j
            rows.append((p, p + 1, p - 1, p, 2_000_000))

        df = _make_df(rows)
        result = self.ms.detect_fvg(df, lookback=30)

        bearish_fvgs = [f for f in result if f.type == 'BEARISH'
                        and f.price_low <= 104.5 and f.price_high >= 106.5]
        assert len(bearish_fvgs) >= 1, \
            f"Bearish FVG [104,107] should be unfilled, got {result}"


class TestFVGSelfMitigation:
    """Bug 2: Formation candle must not self-mitigate the FVG (off-by-one)."""

    def setup_method(self):
        self.ms = MarketStructure()

    def test_bullish_fvg_not_self_mitigated(self):
        """
        Scenario: Bullish FVG formed at the VERY LAST 3 candles of the window.
        No candles exist after formation to mitigate it.
        Expected: FVG should be in results (NOT self-mitigated).
        
        This is the EXACT regression test for the off-by-one where
        candle i+2's low == fvg.price_high would self-mitigate.
        """
        rows = _make_base_rows(30)
        # Last 3 candles form a Bullish FVG
        # Candle i=30: high=103
        rows.append((100, 103, 99, 102, 2_000_000))
        # Candle i=31: impulse (middle)
        rows.append((103, 108, 103, 107, 5_000_000))
        # Candle i=32: low=106 > high[30]=103 → FVG [103, 106]
        # This is the LAST candle — no subsequent candles
        rows.append((107, 110, 106, 109, 3_000_000))

        df = _make_df(rows)
        result = self.ms.detect_fvg(df, lookback=30)

        bullish_fvgs = [f for f in result if f.type == 'BULLISH'
                        and f.price_low <= 103.5 and f.price_high >= 105.5]
        assert len(bullish_fvgs) >= 1, \
            f"Freshly formed Bullish FVG must NOT self-mitigate (off-by-one bug), got {result}"

    def test_bearish_fvg_not_self_mitigated(self):
        """
        Same test for Bearish FVG at the last 3 candles.
        """
        rows = _make_base_rows(30, base_price=110)
        # Last 3 candles form a Bearish FVG
        rows.append((110, 111, 107, 108, 2_000_000))
        rows.append((107, 107, 102, 103, 5_000_000))
        # high[32]=104 < low[30]=107 → Bearish FVG [104, 107]
        rows.append((103, 104, 100, 101, 3_000_000))

        df = _make_df(rows)
        result = self.ms.detect_fvg(df, lookback=30)

        bearish_fvgs = [f for f in result if f.type == 'BEARISH'
                        and f.price_low <= 104.5 and f.price_high >= 106.5]
        assert len(bearish_fvgs) >= 1, \
            f"Freshly formed Bearish FVG must NOT self-mitigate, got {result}"


class TestFVGPartialMitigation:
    """Wick touching zone edge = mitigation (price entered the zone)."""

    def setup_method(self):
        self.ms = MarketStructure()

    def test_wick_into_bullish_fvg_counts_as_mitigation(self):
        """
        Candle wick dips to exactly fvg.price_high (zone edge).
        low[j] <= price_high → mitigated.
        """
        rows = _make_base_rows(30)
        rows.append((100, 103, 99, 102, 2_000_000))    # i=30
        rows.append((103, 108, 103, 107, 5_000_000))    # i=31
        rows.append((107, 110, 106, 109, 3_000_000))    # i=32: FVG [103, 106]
        # Candle 33: wick touches exactly 106 (low=106 <= price_high=106) → mitigated
        rows.append((109, 111, 106, 110, 2_000_000))
        # Candles 34-38: rally
        for j in range(5):
            p = 112 + j
            rows.append((p, p + 2, p + 0.5, p + 1, 2_000_000))

        df = _make_df(rows)
        result = self.ms.detect_fvg(df, lookback=30)

        bullish_fvgs = [f for f in result if f.type == 'BULLISH'
                        and f.price_low <= 103.5 and f.price_high >= 105.5]
        assert len(bullish_fvgs) == 0, \
            f"Wick touching zone edge should mitigate FVG, got {bullish_fvgs}"


class TestFVGHelperDirect:
    """Direct unit tests for _is_fvg_mitigated helper."""

    def setup_method(self):
        self.ms = MarketStructure()

    def test_bullish_no_subsequent_bars(self):
        """FVG at end of data → not mitigated (no bars to scan)."""
        fvg = FVGZone(price_low=100, price_high=105, type='BULLISH',
                      strength=50, candle_idx=8)  # i+1=8, so scan_start=10
        high = np.array([100] * 10, dtype=float)  # only 10 bars total
        low = np.array([99] * 10, dtype=float)

        result = self.ms._is_fvg_mitigated(fvg, high, low, total_bars=10)
        assert result is False, "No bars after formation → not mitigated"

    def test_bullish_mitigated_by_low(self):
        """Bar after formation has low <= price_high → mitigated."""
        fvg = FVGZone(price_low=100, price_high=105, type='BULLISH',
                      strength=50, candle_idx=3)  # scan_start=5
        high = np.array([110] * 10, dtype=float)
        low = np.array([107] * 10, dtype=float)
        low[6] = 104  # bar 6 dips into zone (104 <= 105)

        result = self.ms._is_fvg_mitigated(fvg, high, low, total_bars=10)
        assert result is True, "Low entering zone should mitigate"

    def test_bearish_mitigated_by_high(self):
        """Bar after formation has high >= price_low → mitigated."""
        fvg = FVGZone(price_low=100, price_high=105, type='BEARISH',
                      strength=50, candle_idx=3)  # scan_start=5
        high = np.array([98] * 10, dtype=float)
        low = np.array([95] * 10, dtype=float)
        high[7] = 101  # bar 7 rallies into zone (101 >= 100)

        result = self.ms._is_fvg_mitigated(fvg, high, low, total_bars=10)
        assert result is True, "High entering zone should mitigate"

    def test_scan_skips_formation_candle(self):
        """
        Verify scan_start = candle_idx + 2 skips the formation candle.
        candle_idx=3 → scan_start=5. Bar 4 (= i+2, formation candle)
        should NOT be checked even if its low <= price_high.
        """
        fvg = FVGZone(price_low=100, price_high=105, type='BULLISH',
                      strength=50, candle_idx=3)
        high = np.array([110] * 10, dtype=float)
        low = np.array([107] * 10, dtype=float)
        # Bar 4 (formation candle i+2): low=105 <= price_high=105
        # This SHOULD be skipped (off-by-one prevention)
        low[4] = 105

        result = self.ms._is_fvg_mitigated(fvg, high, low, total_bars=10)
        assert result is False, \
            "Formation candle (candle_idx+1) must be skipped to prevent self-mitigation"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
