#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regression tests for radar persistence in historical backfill.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import database.db_manager as db_module
from database.db_manager import DatabaseManager
from scripts.backfill_screener import BackfillScreener


def _make_ohlcv(
    n_days: int = 400,
    base_price: float = 25000.0,
    start_date: str = '2024-01-02',
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_days)

    returns = rng.normal(0.0003, 0.015, n_days)
    prices = base_price * np.cumprod(1 + returns)
    prices = np.maximum(prices, base_price * 0.5)

    high = prices * (1 + np.abs(rng.normal(0, 0.01, n_days)))
    low = prices * (1 - np.abs(rng.normal(0, 0.01, n_days)))
    open_prices = low + (high - low) * rng.random(n_days)
    volume = rng.integers(100_000, 1_000_000, size=n_days).astype(float)

    return pd.DataFrame({
        'Open': open_prices,
        'High': high,
        'Low': low,
        'Close': prices,
        'Volume': volume,
    }, index=dates)


def test_as_of_queries_ignore_future_rows(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "as_of_replay.db")

    db.save_industry_flow_results({
        'Test Sector': SimpleNamespace(
            net_mf=-15.0,
            volume_surge=False,
            price_roc_5d=-2.5,
            flow_5d_trend=-6.0,
            signal='OUTFLOW',
        )
    }, flow_date='2025-03-10')
    db.save_industry_flow_results({
        'Test Sector': SimpleNamespace(
            net_mf=22.0,
            volume_surge=True,
            price_roc_5d=4.0,
            flow_5d_trend=9.0,
            signal='INFLOW',
        )
    }, flow_date='2025-03-12')

    db.save_radar_snapshot({
        'scan_date': '2025-03-09',
        'combined_score': -12.0,
        'market_state': 'BEARISH',
        'bullish_pct': 25.0,
        'index_change_pct': -1.0,
    })
    db.save_radar_snapshot({
        'scan_date': '2025-03-12',
        'combined_score': 35.0,
        'market_state': 'BULLISH',
        'bullish_pct': 78.0,
        'index_change_pct': 1.8,
    })

    current_flows, current_date = db.get_industry_flow_by_date('2025-03-10')
    assert current_date == '2025-03-10'
    assert len(current_flows) == 1
    assert current_flows[0]['net_mf'] == -15.0
    assert current_flows[0]['signal'] == 'OUTFLOW'

    history, history_dates = db.get_industry_flow_history_as_of('2025-03-10', sessions=5)
    assert history_dates == ['2025-03-10']
    assert history[0]['net_mf_0'] == -15.0

    radar_history = db.get_radar_history_as_of('2025-03-10', days=10)
    assert [row['scan_date'] for row in radar_history] == ['2025-03-09']
    assert radar_history[0]['index_change_pct'] == -1.0


def test_backfill_persists_radar_snapshot_with_index_change(tmp_path, monkeypatch):
    db = DatabaseManager(db_path=tmp_path / "backfill_radar.db")
    monkeypatch.setattr(db_module, "_db_manager", db, raising=False)

    price_cache = {
        'SYM_A': _make_ohlcv(base_price=25000.0, seed=11),
        'SYM_B': _make_ohlcv(base_price=38000.0, seed=13),
        'SYM_C': _make_ohlcv(base_price=12000.0, seed=17),
    }
    index_df = _make_ohlcv(base_price=1200.0, seed=19)

    backfiller = BackfillScreener(
        days_back=800,
        warmup_days=300,
        max_workers=1,
        dry_run=False,
    )

    trade_date = backfiller._get_trading_days(price_cache, index_df)[-1]
    n_scores = backfiller._process_single_day(trade_date, price_cache, index_df)

    assert n_scores > 0

    trade_ts = pd.Timestamp(trade_date)
    index_sliced = index_df[index_df.index <= trade_ts]
    expected_index_change = (
        (index_sliced['Close'].iloc[-1] - index_sliced['Close'].iloc[-2])
        / index_sliced['Close'].iloc[-2]
        * 100
    )

    radar = db.get_radar_by_date(trade_date)
    assert radar is not None
    assert radar['scan_date'] == trade_date
    assert radar['total_stocks'] == n_scores
    assert radar['index_change_pct'] == pytest.approx(expected_index_change, rel=1e-9)
