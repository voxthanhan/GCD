#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for core.data.data_fetcher (SSI FastConnect SDK)."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import pytest
from ssi_sdk.enums import Timeframe
from ssi_sdk.exceptions import AuthenticationError

import core.data.data_fetcher as df_mod
from core.data.data_fetcher import (
    SSIDataFetcher,
    _resolve_timeframe,
    _to_ssi_date,
    get_data_fetcher,
)


def _make_bar(trading_date: str, o: float, h: float, l: float, c: float, v: int):
    return SimpleNamespace(
        symbol='FPT',
        trading_date=trading_date,
        open_price=o,
        high_price=h,
        low_price=l,
        close_price=c,
        volume=v,
        value=c * v,
    )


@pytest.fixture
def mock_ssi_env(monkeypatch):
    monkeypatch.setenv('SSI_API_KEY', 'test_key')
    monkeypatch.setenv('SSI_API_SECRET', 'test_secret')
    monkeypatch.setenv('CACHE_TIMEOUT', '60')
    monkeypatch.setenv('MARKET_OVERVIEW_DAYS', '30')


class TestHelpers:
    def test_to_ssi_date_formats(self):
        assert _to_ssi_date('2026-12-08') == '2026/12/08'
        assert _to_ssi_date('2026/12/08') == '2026/12/08'
        assert _to_ssi_date('2026-12-08 09:30:00') == '2026/12/08 09:30:00'

    def test_to_ssi_date_invalid(self):
        with pytest.raises(ValueError):
            _to_ssi_date('08-12-2026')

    def test_resolve_timeframe(self):
        assert _resolve_timeframe('1D') == (Timeframe.DAY_1, None)
        assert _resolve_timeframe('1H') == (Timeframe.HOUR_1, None)
        assert _resolve_timeframe('15m') == (Timeframe.MINUTE_15, None)
        assert _resolve_timeframe('5m') == (Timeframe.MINUTE_5, None)
        assert _resolve_timeframe('3m') == (Timeframe.MINUTE_3, None)
        assert _resolve_timeframe('1m') == (Timeframe.MINUTE_1, None)
        assert _resolve_timeframe('1W') == (Timeframe.DAY_1, 'W-FRI')
        assert _resolve_timeframe('1M') == (Timeframe.DAY_1, 'ME')

    def test_resolve_timeframe_unsupported(self):
        with pytest.raises(ValueError):
            _resolve_timeframe('4H')


class TestSSIDataFetcher:
    def test_missing_credentials_disables_connection(self, monkeypatch):
        monkeypatch.delenv('SSI_API_KEY', raising=False)
        monkeypatch.delenv('SSI_API_SECRET', raising=False)

        fetcher = SSIDataFetcher()
        assert fetcher._is_connected is False
        assert fetcher.get_stock_data('FPT', '2026-12-01', '2026-12-08') is None
        with pytest.raises(ConnectionError):
            fetcher.get_stock_data('FPT', '2026-12-01', '2026-12-08', raise_on_error=True)

    @patch('core.data.data_fetcher.Data')
    @patch('core.data.data_fetcher.Auth')
    def test_get_stock_data_success_and_cache(self, mock_auth_cls, mock_data_cls, mock_ssi_env):
        mock_auth = MagicMock()
        mock_auth.is_token_expired = False
        mock_auth_cls.return_value = mock_auth

        mock_md = MagicMock()
        mock_md.get_ohlc_all.return_value = [
            _make_bar('2026/12/04', 45600, 47350, 45600, 46800, 1000),
            _make_bar('2026/12/05', 0, 0, 0, 0, 0),  # invalid Close<=0 should be dropped
            _make_bar('2026/12/07', 46800, 47700, 46550, 47250, 2000),
        ]
        mock_data_cls.return_value = MagicMock(market_data=mock_md)

        fetcher = SSIDataFetcher()
        df = fetcher.get_stock_data('fpt', '2026-12-01', '2026-12-08', interval='1D')

        assert df is not None
        assert list(df.columns) == ['Open', 'High', 'Low', 'Close', 'Volume']
        assert df.index.name == 'Date'
        assert isinstance(df.index, pd.DatetimeIndex)
        assert len(df) == 2
        assert df['Close'].iloc[-1] == 47250.0
        assert df['Close'].dtype == 'float64'

        mock_md.get_ohlc_all.assert_called_once_with(
            symbol='FPT',
            timeframe=Timeframe.DAY_1,
            from_date='2026/12/01',
            to_date='2026/12/08',
            size=1000,
            ascending=True,
        )

        # Second call hits TTLCache and returns a copy
        df_cached = fetcher.get_stock_data('FPT', '2026-12-01', '2026-12-08', interval='1D')
        assert df_cached is not None
        assert len(df_cached) == 2
        assert mock_md.get_ohlc_all.call_count == 1

    @patch('core.data.data_fetcher.Data')
    @patch('core.data.data_fetcher.Auth')
    def test_get_stock_data_weekly_resample(self, mock_auth_cls, mock_data_cls, mock_ssi_env):
        mock_auth = MagicMock()
        mock_auth.is_token_expired = False
        mock_auth_cls.return_value = mock_auth

        mock_md = MagicMock()
        mock_md.get_ohlc_all.return_value = [
            _make_bar('2026/11/30', 100, 110, 95, 105, 100),
            _make_bar('2026/12/01', 105, 120, 102, 115, 200),
            _make_bar('2026/12/07', 115, 118, 112, 117, 300),
        ]
        mock_data_cls.return_value = MagicMock(market_data=mock_md)

        fetcher = SSIDataFetcher()
        df = fetcher.get_stock_data('FPT', '2026-11-30', '2026-12-08', interval='1W')

        assert df is not None
        assert len(df) == 2
        assert df.iloc[0]['Open'] == 100.0
        assert df.iloc[0]['High'] == 120.0
        assert df.iloc[0]['Low'] == 95.0
        assert df.iloc[0]['Close'] == 115.0
        assert df.iloc[0]['Volume'] == 300.0

    @patch('core.data.data_fetcher.Data')
    @patch('core.data.data_fetcher.Auth')
    def test_token_refresh_and_auth_retry(self, mock_auth_cls, mock_data_cls, mock_ssi_env):
        mock_auth = MagicMock()
        mock_auth.is_token_expired = False
        mock_auth.can_refresh = True
        mock_auth_cls.return_value = mock_auth

        mock_md = MagicMock()
        mock_md.get_ohlc_all.side_effect = [
            AuthenticationError('expired'),
            [_make_bar('2026/12/07', 46800, 47700, 46550, 47250, 2000)],
        ]
        mock_data_cls.return_value = MagicMock(market_data=mock_md)

        fetcher = SSIDataFetcher()
        df = fetcher.get_stock_data('FPT', '2026-12-01', '2026-12-08')

        assert df is not None
        assert len(df) == 1
        # 1 initial auth in __init__, 1 re-auth after AuthenticationError
        assert mock_auth.authenticate.call_count == 2

        # Now simulate expired token before call with valid refresh token
        mock_auth.is_token_expired = True
        mock_md.get_ohlc_all.side_effect = [
            [_make_bar('2026/12/07', 46800, 47700, 46550, 47250, 2000)],
        ]
        df2 = fetcher.get_stock_data('VCB', '2026-12-01', '2026-12-08')
        assert df2 is not None
        mock_auth.refresh.assert_called_once()

    @patch('core.data.data_fetcher.Data')
    @patch('core.data.data_fetcher.Auth')
    def test_get_stock_info_with_securities_metadata(self, mock_auth_cls, mock_data_cls, mock_ssi_env):
        mock_auth = MagicMock()
        mock_auth.is_token_expired = False
        mock_auth_cls.return_value = mock_auth

        mock_md = MagicMock()
        mock_md.get_ohlc_all.return_value = [
            _make_bar('2026/12/04', 45000, 46000, 44500, 45000, 1000),
            _make_bar('2026/12/07', 45500, 47500, 45000, 47250, 2000),
        ]
        mock_md.get_securities_info.return_value = SimpleNamespace(
            symbol_name_vi='Công ty Cổ phần FPT',
            symbol_name_en='FPT Corporation',
        )
        mock_data_cls.return_value = MagicMock(market_data=mock_md)

        fetcher = SSIDataFetcher()
        info = fetcher.get_stock_info('fpt')

        assert info is not None
        assert info['symbol'] == 'FPT'
        assert info['name'] == 'Công ty Cổ phần FPT'
        assert info['current_price'] == 47250.0
        assert info['price_change'] == 2250.0
        assert info['price_change_pct'] == pytest.approx(5.0)
        assert info['volume'] == 2000.0
        assert info['high_30d'] == 47250.0
        assert info['low_30d'] == 45000.0
        assert info['avg_volume'] == 1500.0

    @patch('core.data.data_fetcher.Data')
    @patch('core.data.data_fetcher.Auth')
    def test_get_market_overview_summary_and_fallback(self, mock_auth_cls, mock_data_cls, mock_ssi_env):
        mock_auth = MagicMock()
        mock_auth.is_token_expired = False
        mock_auth_cls.return_value = mock_auth

        mock_md = MagicMock()
        mock_md.get_index_summary.return_value = SimpleNamespace(
            index_value=1657.8,
            index_change=-1.75,
            index_change_percent=-0.11,
            total_trade=634935660,
        )
        mock_data_cls.return_value = MagicMock(market_data=mock_md)

        fetcher = SSIDataFetcher()
        overview = fetcher.get_market_overview()
        assert overview is not None
        assert overview['vnindex_current'] == 1657.8
        assert overview['vnindex_change'] == -1.75
        assert overview['vnindex_change_pct'] == -0.11
        assert overview['volume'] == 634935660.0

        # Fallback to OHLC if index summary returns None
        fetcher.cache.clear()
        mock_md.get_index_summary.return_value = None
        mock_md.get_ohlc_all.return_value = [
            _make_bar('2026/12/04', 1650.0, 1660.0, 1645.0, 1659.55, 650000000),
            _make_bar('2026/12/07', 1655.0, 1660.0, 1650.0, 1657.8, 634935660),
        ]
        overview_fb = fetcher.get_market_overview()
        assert overview_fb is not None
        assert overview_fb['vnindex_current'] == 1657.8
        assert overview_fb['vnindex_change'] == pytest.approx(-1.75)

    @patch('core.data.data_fetcher.Data')
    @patch('core.data.data_fetcher.Auth')
    def test_singleton_get_data_fetcher(self, mock_auth_cls, mock_data_cls, mock_ssi_env, monkeypatch):
        monkeypatch.setattr(df_mod, '_data_fetcher', None)
        mock_auth_cls.return_value = MagicMock(is_token_expired=False)
        mock_data_cls.return_value = MagicMock()

        f1 = get_data_fetcher()
        f2 = get_data_fetcher()
        assert f1 is f2
        assert isinstance(f1, SSIDataFetcher)
