# -*- coding: utf-8 -*-
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from database.db_manager import DatabaseManager
from optimizer.data_loader import HistoricalDataLoader


def _make_temp_db() -> str:
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    return path


def test_replay_fields_round_trip_and_hysteresis_derivation():
    tmp_path = _make_temp_db()

    try:
        DatabaseManager(db_path=tmp_path)
        conn = sqlite3.connect(tmp_path)

        indicator_rows = [
            ('2025-06-10', 100.0, 1.10, 1.05, 'NONE'),
            ('2025-06-11', 101.0, 1.20, 1.10, 'NONE'),
            ('2025-06-12', 102.0, 0.95, 0.90, 'NONE'),
            ('2025-06-13', 103.0, 0.88, 0.84, 'NONE'),
            ('2025-06-16', 104.0, 0.82, 0.62, 'BULLISH_DIVERGENCE'),
        ]
        conn.executemany(
            """
            INSERT INTO screener_indicators_history (
                symbol, scan_date, close, open, high, low, rsi, mfi, adx,
                plus_di, minus_di, atr_pct, volume_ratio, volume_ratio_3d_avg,
                clv, macd_histogram, rsi_divergence, vwap, relative_strength,
                distance_to_resistance, risk_reward, market_regime
            ) VALUES (
                'TEST', ?, ?, ?, ?, ?, 55, 52, 24, 20, 14, 2.1, ?, ?, 0.1,
                0.05, ?, 100.0, 1.02, 4.0, 2.5, 'MODERATE_TREND'
            )
            """,
            [
                (
                    scan_date,
                    close,
                    close - 0.5,
                    close + 1.0,
                    close - 1.0,
                    volume_ratio,
                    volume_ratio_3d_avg,
                    rsi_divergence,
                )
                for (
                    scan_date,
                    close,
                    volume_ratio,
                    volume_ratio_3d_avg,
                    rsi_divergence,
                ) in indicator_rows
            ],
        )

        lvn_zones = [(99.5, 100.5), (102.5, 103.0)]
        conn.executemany(
            """
            INSERT INTO market_structure_history (
                symbol, scan_date, poc, poc_slope, vah, val, lvn_zones,
                z_score_poc, z_score_vah, z_score_val, extension_direction,
                msb_type, structure_bias, current_zone, zone_test_score,
                sweep_type, sweep_confirmed, vcp_detected, vcp_confidence,
                vcp_pivot_price, vcp_tightness_last,
                pocket_pivot_detected, pocket_pivot_confidence,
                stage, stage_name, stage_confidence, stage_transition_signal,
                stage_confirmed, stage_confirmation_days, stage_probabilities,
                fib_direction, fib_zone, fib_confluence_score,
                fib_support, fib_resistance
            ) VALUES (
                'TEST', ?, 101.0, 0.03, 105.0, 99.0, ?, 0.2, -0.1, 0.8,
                'NEUTRAL', 'NONE', 'NEUTRAL', 'NEUTRAL', 55.0, 'NONE', 0,
                0, 0.0, 0.0, ?, 0, 0.0, 2, 'MARKUP', 72.0, '', 1, 7, NULL,
                'UPTREND', 'BETWEEN', 35.0, 98.0, 106.0
            )
            """,
            [
                (
                    scan_date,
                    json.dumps(lvn_zones if scan_date == '2025-06-16' else []),
                    3.4 if scan_date == '2025-06-16' else 100.0,
                )
                for scan_date, *_ in indicator_rows
            ],
        )

        signal_rows = [
            ('2025-06-10', 'MUA'),
            ('2025-06-11', 'BÁN'),
            ('2025-06-12', 'MUA'),
            ('2025-06-13', 'BÁN'),
            ('2025-06-16', 'THEO DÕI BÁN'),
        ]
        conn.executemany(
            """
            INSERT INTO screener_history (
                symbol, scan_date, total_score, trend_score, momentum_score,
                volume_score, volatility_score, rs_ibd, mansfield_rs,
                mansfield_slope, signal, industry_flow, candlestick_score
            ) VALUES (
                'TEST', ?, 50.0, 50.0, 50.0, 50.0, 50.0, 60, 2.5, 0.1, ?, 4.0, 58.0
            )
            """,
            signal_rows,
        )
        conn.commit()
        conn.close()

        loader = HistoricalDataLoader(db_path=Path(tmp_path))
        snapshots = loader.load_snapshots(['TEST'])

        assert len(snapshots) == 5

        latest = snapshots[-1]
        indicators = latest['indicators']

        assert latest['prev_close'] == pytest.approx(103.0)
        assert indicators['close'] == pytest.approx(104.0)
        assert indicators['price_change_pct'] == pytest.approx((104.0 - 103.0) / 103.0 * 100)
        assert indicators['volume_ratio_3d_avg'] == pytest.approx(0.62)
        assert indicators['rsi_divergence'] == 'BULLISH_DIVERGENCE'
        assert indicators['vcp_tightness_last'] == pytest.approx(3.4)
        assert indicators['lvn_zones'] == lvn_zones
        assert indicators['previous_signal'] == 'BÁN'
        assert indicators['signal_age'] == 0
        assert indicators['flip_count_5bar'] == 3
    finally:
        os.unlink(tmp_path)


def test_loader_handles_legacy_schema_without_new_optional_columns():
    tmp_path = _make_temp_db()

    try:
        conn = sqlite3.connect(tmp_path)
        conn.executescript(
            """
            CREATE TABLE screener_history (
                symbol TEXT NOT NULL,
                scan_date DATE NOT NULL,
                signal TEXT,
                rs_ibd INTEGER DEFAULT 50,
                mansfield_rs REAL DEFAULT 0,
                mansfield_slope REAL DEFAULT 0,
                industry_flow REAL DEFAULT 0,
                candlestick_score REAL DEFAULT 50,
                UNIQUE(symbol, scan_date)
            );

            CREATE TABLE screener_indicators_history (
                symbol TEXT NOT NULL,
                scan_date DATE NOT NULL,
                close REAL,
                open REAL,
                high REAL,
                low REAL,
                rsi REAL,
                mfi REAL,
                adx REAL,
                plus_di REAL,
                minus_di REAL,
                atr_pct REAL,
                volume_ratio REAL,
                clv REAL,
                macd_histogram REAL,
                vwap REAL,
                relative_strength REAL,
                distance_to_resistance REAL,
                risk_reward REAL,
                market_regime TEXT,
                UNIQUE(symbol, scan_date)
            );

            CREATE TABLE market_structure_history (
                symbol TEXT NOT NULL,
                scan_date DATE NOT NULL,
                poc REAL DEFAULT 0,
                poc_slope REAL DEFAULT 0,
                vah REAL DEFAULT 0,
                val REAL DEFAULT 0,
                z_score_poc REAL DEFAULT 0,
                z_score_vah REAL DEFAULT 0,
                z_score_val REAL DEFAULT 0,
                extension_direction TEXT DEFAULT 'NEUTRAL',
                msb_type TEXT DEFAULT 'NONE',
                structure_bias TEXT DEFAULT 'NEUTRAL',
                current_zone TEXT DEFAULT 'NEUTRAL',
                zone_test_score REAL DEFAULT 50,
                sweep_type TEXT DEFAULT 'NONE',
                sweep_confirmed INTEGER DEFAULT 0,
                vcp_detected INTEGER DEFAULT 0,
                vcp_confidence REAL DEFAULT 0,
                vcp_pivot_price REAL DEFAULT 0,
                pocket_pivot_detected INTEGER DEFAULT 0,
                pocket_pivot_confidence REAL DEFAULT 0,
                stage INTEGER DEFAULT 0,
                stage_name TEXT DEFAULT 'UNKNOWN',
                stage_confidence REAL DEFAULT 0,
                stage_transition_signal TEXT DEFAULT '',
                stage_confirmed INTEGER DEFAULT 0,
                stage_confirmation_days INTEGER DEFAULT 0,
                stage_probabilities TEXT DEFAULT NULL,
                fib_direction TEXT DEFAULT 'NEUTRAL',
                fib_zone TEXT DEFAULT 'NEUTRAL',
                fib_confluence_score REAL DEFAULT 0,
                fib_support REAL DEFAULT 0,
                fib_resistance REAL DEFAULT 0,
                UNIQUE(symbol, scan_date)
            );
            """
        )

        conn.execute(
            """
            INSERT INTO screener_indicators_history (
                symbol, scan_date, close, open, high, low, rsi, mfi, adx,
                plus_di, minus_di, atr_pct, volume_ratio, clv, macd_histogram,
                vwap, relative_strength, distance_to_resistance, risk_reward,
                market_regime
            ) VALUES (
                'LEG', '2025-01-02', 10.0, 9.8, 10.2, 9.7, 50, 50, 20,
                15, 12, 2.0, 1.25, 0.0, 0.0, 10.0, 1.0, 4.0, 2.0, 'SIDEWAY'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO screener_indicators_history (
                symbol, scan_date, close, open, high, low, rsi, mfi, adx,
                plus_di, minus_di, atr_pct, volume_ratio, clv, macd_histogram,
                vwap, relative_strength, distance_to_resistance, risk_reward,
                market_regime
            ) VALUES (
                'LEG', '2025-01-03', 10.5, 10.2, 10.7, 10.1, 52, 51, 22,
                16, 11, 2.1, 0.85, 0.1, 0.05, 10.3, 1.02, 3.5, 2.2, 'MODERATE_TREND'
            )
            """
        )

        conn.execute(
            """
            INSERT INTO market_structure_history (
                symbol, scan_date, poc, poc_slope, vah, val, z_score_poc,
                z_score_vah, z_score_val, extension_direction, msb_type,
                structure_bias, current_zone, zone_test_score, sweep_type,
                sweep_confirmed, stage, stage_name, stage_confidence,
                stage_transition_signal, stage_confirmed,
                stage_confirmation_days, fib_direction, fib_zone,
                fib_confluence_score, fib_support, fib_resistance
            ) VALUES (
                'LEG', '2025-01-02', 9.9, 0.0, 10.3, 9.6, 0.0, 0.0, 0.0,
                'NEUTRAL', 'NONE', 'NEUTRAL', 'NEUTRAL', 50.0, 'NONE', 0,
                2, 'MARKUP', 70.0, '', 1, 5, 'NEUTRAL', 'NEUTRAL', 0, 0, 0
            )
            """
        )
        conn.execute(
            """
            INSERT INTO market_structure_history (
                symbol, scan_date, poc, poc_slope, vah, val, z_score_poc,
                z_score_vah, z_score_val, extension_direction, msb_type,
                structure_bias, current_zone, zone_test_score, sweep_type,
                sweep_confirmed, stage, stage_name, stage_confidence,
                stage_transition_signal, stage_confirmed,
                stage_confirmation_days, fib_direction, fib_zone,
                fib_confluence_score, fib_support, fib_resistance
            ) VALUES (
                'LEG', '2025-01-03', 10.1, 0.1, 10.6, 9.8, 0.2, -0.1, 0.5,
                'NEUTRAL', 'NONE', 'NEUTRAL', 'NEUTRAL', 52.0, 'NONE', 0,
                2, 'MARKUP', 72.0, '', 1, 6, 'UPTREND', 'BETWEEN', 20.0, 9.7, 10.8
            )
            """
        )

        conn.execute(
            """
            INSERT INTO screener_history (
                symbol, scan_date, signal, rs_ibd, mansfield_rs,
                mansfield_slope, industry_flow, candlestick_score
            ) VALUES ('LEG', '2025-01-02', 'MUA', 55, 1.5, 0.1, 0.0, 50.0)
            """
        )
        conn.execute(
            """
            INSERT INTO screener_history (
                symbol, scan_date, signal, rs_ibd, mansfield_rs,
                mansfield_slope, industry_flow, candlestick_score
            ) VALUES ('LEG', '2025-01-03', 'THEO DÕI MUA', 56, 1.8, 0.2, 0.0, 52.0)
            """
        )
        conn.commit()
        conn.close()

        loader = HistoricalDataLoader(db_path=Path(tmp_path))
        snapshots = loader.load_snapshots(['LEG'])

        assert len(snapshots) == 2

        latest = snapshots[-1]['indicators']
        assert latest['close'] == pytest.approx(10.5)
        assert latest['price_change_pct'] == pytest.approx(5.0)
        assert latest['volume_ratio_3d_avg'] == pytest.approx(0.85)
        assert latest['rsi_divergence'] == 'NONE'
        assert latest['vcp_tightness_last'] == pytest.approx(100.0)
        assert latest['lvn_zones'] == []
        assert latest['previous_signal'] == 'MUA'
        assert latest['signal_age'] == 0
        assert latest['flip_count_5bar'] == 0
    finally:
        os.unlink(tmp_path)


def test_save_market_structure_persists_vcp_tightness_last():
    tmp_path = _make_temp_db()

    try:
        db = DatabaseManager(db_path=tmp_path)
        score = SimpleNamespace(
            symbol='TIGHT',
            data_date='2025-07-01',
            details={
                'poc': 101.0,
                'poc_slope': 0.02,
                'vah': 104.0,
                'val': 99.0,
                'lvn_zones': [],
                'z_score_poc': 0.4,
                'z_score_vah': -0.2,
                'z_score_val': 0.8,
                'extension_direction': 'NEUTRAL',
                'msb_type': 'NONE',
                'structure_bias': 'NEUTRAL',
                'current_zone': 'NEUTRAL',
                'zone_test_score': 52.0,
                'sweep_type': 'NONE',
                'sweep_confirmed': False,
                'vcp_detected': True,
                'vcp_confidence': 68.0,
                'vcp_pivot_price': 103.5,
                'vcp_tightness_last': 2.75,
                'pocket_pivot_detected': False,
                'pocket_pivot_confidence': 0.0,
                'stage': 2,
                'stage_name': 'MARKUP',
                'stage_confidence': 74.0,
                'stage_transition_signal': '',
                'stage_confirmed': True,
                'stage_confirmation_days': 6,
                'stage_probabilities': None,
                'fib_direction': 'UPTREND',
                'fib_zone': 'BETWEEN',
                'fib_confluence_score': 20.0,
                'fib_support': 98.0,
                'fib_resistance': 106.0,
            },
        )

        saved = db.save_market_structure_results([score])
        assert saved == 1

        conn = sqlite3.connect(tmp_path)
        row = conn.execute(
            """
            SELECT vcp_tightness_last
            FROM market_structure_history
            WHERE symbol = 'TIGHT' AND scan_date = '2025-07-01'
            """
        ).fetchone()
        conn.close()

        assert row is not None
        assert row[0] == pytest.approx(2.75)
    finally:
        os.unlink(tmp_path)
