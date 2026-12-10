#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Fetcher Module - Lấy dữ liệu chứng khoán từ SSI FastConnect API (ssi-sdk).
Hỗ trợ xác thực tự động qua SSI_API_KEY / SSI_API_SECRET, auto-refresh token,
rate limiting thread-safe và caching dữ liệu OHLCV / chỉ số thị trường.
"""

from datetime import datetime, timedelta
import os
import threading
from typing import Any, Dict, List, Optional

from cachetools import TTLCache
import pandas as pd
from ssi_sdk import Auth, Config, Data
from ssi_sdk.enums import Timeframe
from ssi_sdk.exceptions import AuthenticationError, SSIError

from utils.logger import LoggerMixin, log_performance

# Mapping interval từ caller ('1D', '1H', '5m', ...) sang SSI Timeframe
_INTERVAL_TO_TIMEFRAME: Dict[str, Timeframe] = {
    '1d': Timeframe.DAY_1,
    'd': Timeframe.DAY_1,
    '1day': Timeframe.DAY_1,
    '1h': Timeframe.HOUR_1,
    '60m': Timeframe.HOUR_1,
    '1hour': Timeframe.HOUR_1,
    '15m': Timeframe.MINUTE_15,
    '15min': Timeframe.MINUTE_15,
    '5m': Timeframe.MINUTE_5,
    '5min': Timeframe.MINUTE_5,
    '3m': Timeframe.MINUTE_3,
    '3min': Timeframe.MINUTE_3,
    '1m': Timeframe.MINUTE_1,
    '1min': Timeframe.MINUTE_1,
}

# Các interval cần tổng hợp client-side từ nến 1 ngày (SSI server không hỗ trợ 1w/1M)
_RESAMPLE_RULES: Dict[str, str] = {
    '1w': 'W-FRI',
    'w': 'W-FRI',
    '1week': 'W-FRI',
    '1m_bar': 'ME',
    '1mo': 'ME',
    '1month': 'ME',
}


def _to_ssi_date(date_str: str) -> str:
    """Chuyển chuỗi ngày ('YYYY-MM-DD' hoặc 'YYYY/MM/DD') sang định dạng SSI 'YYYY/MM/DD'."""
    text = date_str.strip()
    for fmt in ('%Y-%m-%d', '%Y/%m/%d'):
        try:
            return datetime.strptime(text, fmt).strftime('%Y/%m/%d')
        except ValueError:
            continue
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S'):
        try:
            return datetime.strptime(text, fmt).strftime('%Y/%m/%d %H:%M:%S')
        except ValueError:
            continue
    raise ValueError(f"Định dạng ngày không hợp lệ: '{date_str}' (cần 'YYYY-MM-DD' hoặc 'YYYY/MM/DD')")


def _resolve_timeframe(interval: str) -> tuple[Timeframe, Optional[str]]:
    """
    Ánh xạ chuỗi interval sang (Timeframe của SSI, pandas resample rule nếu cần tổng hợp).

    Lưu ý: '1M' (hoa) thường biểu thị 1 tháng trong chuẩn chứng khoán cũ,
    trong khi '1m' (thường) là 1 phút.
    """
    raw = (interval or '1D').strip()
    if raw == '1M':
        return Timeframe.DAY_1, 'ME'

    key = raw.lower()
    if key in _INTERVAL_TO_TIMEFRAME:
        return _INTERVAL_TO_TIMEFRAME[key], None
    if key in _RESAMPLE_RULES:
        return Timeframe.DAY_1, _RESAMPLE_RULES[key]

    raise ValueError(
        f"Interval '{interval}' không được hỗ trợ bởi SSI FastConnect. "
        f"Hỗ trợ: 1D, 1H, 15m, 5m, 3m, 1m, 1W, 1M"
    )


class SSIDataFetcher(LoggerMixin):
    """
    Class lấy dữ liệu chứng khoán từ SSI FastConnect API (ssi-sdk).

    Quản lý xác thực bằng SSI_API_KEY / SSI_API_SECRET, tự động làm mới token
    khi hết hạn, bảo vệ cache và phiên làm việc an toàn đa luồng.

    Attributes:
        _auth: Instance Auth từ ssi_sdk.
        _data: Instance Data từ ssi_sdk.
        _is_connected: Trạng thái kết nối/xác thực hiện tại.
        cache: TTLCache lưu trữ kết quả tạm thời.
    """

    def __init__(self):
        """Khởi tạo SSI FastConnect data fetcher."""
        cache_timeout = int(os.getenv('CACHE_TIMEOUT', 3600))
        self.cache = TTLCache(maxsize=1000, ttl=cache_timeout)
        self._cache_lock = threading.Lock()
        self._auth_lock = threading.Lock()

        self.market_overview_days = int(os.getenv('MARKET_OVERVIEW_DAYS', 30))
        self.rate_limit_per_second = int(os.getenv('SSI_RATE_LIMIT_PER_SECOND', 10))

        self._api_key = os.getenv('SSI_API_KEY', '').strip()
        self._api_secret = os.getenv('SSI_API_SECRET', '').strip()
        self._client_id = os.getenv('SSI_CLIENT_ID', '').strip()
        self._api_url = os.getenv('SSI_API_URL', '').strip()

        self._auth: Optional[Auth] = None
        self._data: Optional[Data] = None
        self._is_connected: bool = self._connect()

        self.logger.info(
            f"SSIDataFetcher đã khởi tạo "
            f"(SSI FastConnect, trạng thái: {'đã kết nối' if self._is_connected else 'chưa kết nối'})"
        )

    def _build_config(self) -> Config:
        """Tạo đối tượng Config cho ssi_sdk từ biến môi trường."""
        return Config(
            client_id=self._client_id,
            api_key=self._api_key,
            api_secret=self._api_secret,
            api_url=self._api_url,
            rate_limit_per_second=self.rate_limit_per_second,
            log_level=os.getenv('SSI_LOG_LEVEL', 'WARNING'),
        )

    def _connect(self) -> bool:
        """
        Khởi tạo Auth/Data client và xác thực với SSI FastConnect.

        Market data chỉ cần api_key + api_secret (không cần OTP).
        """
        if not self._api_key or not self._api_secret:
            self.logger.error(
                "SSI_API_KEY hoặc SSI_API_SECRET chưa được cấu hình trong .env. "
                "Không thể kết nối SSI FastConnect."
            )
            self._auth = None
            self._data = None
            return False

        with self._auth_lock:
            try:
                if self._auth is not None:
                    self._auth.close()
                config = self._build_config()
                self._auth = Auth(config)
                self._auth.authenticate()
                self._data = Data(self._auth)
                self.logger.info("Đã xác thực SSI FastConnect thành công")
                return True
            except Exception as e:
                self.logger.error(f"Lỗi kết nối/xác thực SSI FastConnect: {type(e).__name__}: {e}")
                if self._auth is not None:
                    try:
                        self._auth.close()
                    except Exception:
                        pass
                self._auth = None
                self._data = None
                return False

    def _ensure_authenticated(self) -> bool:
        """Đảm bảo token còn hiệu lực trước khi gọi API (thread-safe)."""
        if self._auth is None or self._data is None:
            self._is_connected = self._connect()
            return self._is_connected

        if not self._auth.is_token_expired:
            return True

        with self._auth_lock:
            if self._auth is None or self._data is None:
                return False
            if not self._auth.is_token_expired:
                return True

            try:
                if self._auth.can_refresh:
                    try:
                        self._auth.refresh()
                        self.logger.debug("Đã làm mới SSI access token")
                        return True
                    except SSIError as refresh_err:
                        self.logger.warning(
                            f"Refresh SSI token thất bại ({refresh_err}), đang xác thực lại..."
                        )
                self._auth.authenticate()
                self.logger.info("Đã xác thực lại SSI access token thành công")
                return True
            except Exception as e:
                self.logger.error(f"Lỗi làm mới/xác thực SSI token: {type(e).__name__}: {e}")
                return False

    def _call_market_data(self, fn):
        """
        Thực thi lời gọi MarketDataService với kiểm tra token và retry 1 lần nếu gặp AuthenticationError.
        """
        if not self._ensure_authenticated() or self._data is None:
            raise ConnectionError(
                "Không thể kết nối tới SSI FastConnect. "
                "Kiểm tra SSI_API_KEY, SSI_API_SECRET và kết nối mạng."
            )

        try:
            return fn(self._data.market_data)
        except AuthenticationError:
            self.logger.warning("SSI token bị từ chối, đang xác thực lại và thử lại...")
            with self._auth_lock:
                if self._auth is None:
                    raise
                self._auth.authenticate()
            return fn(self._data.market_data)

    def close(self) -> None:
        """Đóng HTTP client của SSI SDK và giải phóng tài nguyên."""
        with self._auth_lock:
            if self._auth is not None:
                try:
                    self._auth.close()
                except Exception:
                    pass
                self._auth = None
                self._data = None
                self._is_connected = False

    @log_performance
    def get_stock_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str = '1D',
        raise_on_error: bool = False,
    ) -> Optional[pd.DataFrame]:
        """
        Lấy dữ liệu giá OHLCV của cổ phiếu hoặc chỉ số từ SSI FastConnect.

        Args:
            symbol: Mã cổ phiếu hoặc chỉ số (VD: 'FPT', 'VCB', 'VNINDEX')
            start_date: Ngày bắt đầu 'YYYY-MM-DD'
            end_date: Ngày kết thúc 'YYYY-MM-DD'
            interval: Khung thời gian ('1D', '1H', '15m', '5m', '3m', '1m', '1W', '1M')
            raise_on_error: Nếu True, raise exception thay vì return None để hỗ trợ retry logic

        Returns:
            DataFrame với DatetimeIndex 'Date' và các cột [Open, High, Low, Close, Volume]

        Raises:
            Exception: Nếu raise_on_error=True và có lỗi khi fetch dữ liệu
        """
        symbol_clean = symbol.upper().strip()
        cache_key = f"{symbol_clean}_{start_date}_{end_date}_{interval}"

        with self._cache_lock:
            if cache_key in self.cache:
                self.logger.debug(f"Trả về dữ liệu cache cho {symbol_clean}")
                return self.cache[cache_key].copy()

        try:
            self.logger.info(f"Đang lấy dữ liệu {symbol_clean} từ {start_date} đến {end_date}")

            timeframe, resample_rule = _resolve_timeframe(interval)
            ssi_from = _to_ssi_date(start_date)
            ssi_to = _to_ssi_date(end_date)

            bars = self._call_market_data(
                lambda md: md.get_ohlc_all(
                    symbol=symbol_clean,
                    timeframe=timeframe,
                    from_date=ssi_from,
                    to_date=ssi_to,
                    size=1000,
                    ascending=True,
                )
            )

            if not bars:
                self.logger.warning(f"Không có dữ liệu cho {symbol_clean}")
                return None

            records = [
                {
                    'Date': bar.trading_date,
                    'Open': bar.open_price,
                    'High': bar.high_price,
                    'Low': bar.low_price,
                    'Close': bar.close_price,
                    'Volume': bar.volume,
                }
                for bar in bars
            ]
            df = pd.DataFrame(records)
            df = self._standardize_columns(df)

            if df is None or df.empty:
                self.logger.warning(f"Dữ liệu {symbol_clean} rỗng sau chuẩn hóa")
                return None

            if resample_rule:
                df = self._resample_ohlcv(df, resample_rule)
                if df.empty:
                    return None

            with self._cache_lock:
                self.cache[cache_key] = df

            self.logger.info(f"Đã lấy {len(df)} bản ghi cho {symbol_clean}")
            return df.copy()

        except Exception as e:
            self.logger.error(f"Lỗi khi lấy dữ liệu {symbol_clean}: {str(e)}")
            if raise_on_error:
                raise
            return None

    def _resample_ohlcv(self, df: pd.DataFrame, rule: str) -> pd.DataFrame:
        """Tổng hợp nến ngày thành nến tuần/tháng khi caller yêu cầu 1W hoặc 1M."""
        agg_df = df.resample(rule).agg({
            'Open': 'first',
            'High': 'max',
            'Low': 'min',
            'Close': 'last',
            'Volume': 'sum',
        })
        agg_df = agg_df.dropna(subset=['Close'])
        return agg_df[agg_df['Close'] > 0]

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Chuẩn hóa tên cột và định dạng."""
        if df is None or df.empty:
            return df

        column_mapping = {}
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in ['time', 'date', 'datetime', 'trading_date', 'tradingdate']:
                column_mapping[col] = 'Date'
            elif col_lower in ['open', 'open_price']:
                column_mapping[col] = 'Open'
            elif col_lower in ['high', 'high_price']:
                column_mapping[col] = 'High'
            elif col_lower in ['low', 'low_price']:
                column_mapping[col] = 'Low'
            elif col_lower in ['close', 'close_price']:
                column_mapping[col] = 'Close'
            elif col_lower == 'volume':
                column_mapping[col] = 'Volume'

        if column_mapping:
            df = df.rename(columns=column_mapping)

        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df = df.dropna(subset=['Date'])
            df.set_index('Date', inplace=True)

        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

        df = df.dropna(subset=['Close'])
        df = df[df['Close'] > 0]
        df.sort_index(inplace=True)

        return df

    @log_performance
    def get_stock_info(self, symbol: str) -> Optional[Dict]:
        """
        Lấy thông tin cơ bản cổ phiếu.

        Args:
            symbol: Mã cổ phiếu

        Returns:
            Dict thông tin cổ phiếu hoặc None nếu lỗi
        """
        symbol_clean = symbol.upper().strip()
        cache_key = f"info_{symbol_clean}"

        with self._cache_lock:
            if cache_key in self.cache:
                return dict(self.cache[cache_key])

        try:
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=self.market_overview_days)).strftime('%Y-%m-%d')

            df = self.get_stock_data(symbol_clean, start_date, end_date, raise_on_error=True)

            name = symbol_clean
            try:
                sec_info = self._call_market_data(lambda md: md.get_securities_info(symbol_clean))
                if sec_info is not None:
                    name = sec_info.symbol_name_vi or sec_info.symbol_name_en or symbol_clean
            except Exception as meta_err:
                self.logger.debug(f"Không lấy được securities info cho {symbol_clean}: {meta_err}")

            info: Dict[str, Any] = {
                'symbol': symbol_clean,
                'name': name,
            }

            if df is not None and not df.empty:
                latest: pd.Series = df.iloc[-1]
                previous: pd.Series = df.iloc[-2] if len(df) > 1 else latest

                close_latest = float(latest['Close'])
                close_previous = float(previous['Close'])

                info['current_price'] = close_latest
                info['price_change'] = close_latest - close_previous
                info['price_change_pct'] = (
                    (info['price_change'] / close_previous * 100) if close_previous != 0 else 0.0
                )
                info['volume'] = float(latest['Volume'])
                info['high_30d'] = float(df['Close'].max())
                info['low_30d'] = float(df['Close'].min())
                avg_volume = df['Volume'].mean()
                info['avg_volume'] = float(avg_volume) if pd.notna(avg_volume) else 0.0

                with self._cache_lock:
                    self.cache[cache_key] = info

            return info

        except Exception as e:
            self.logger.error(f"Lỗi khi lấy thông tin {symbol_clean}: {str(e)}")
            return None

    @log_performance
    def get_market_overview(self) -> Optional[Dict]:
        """Lấy thông tin tổng quan thị trường (VN-Index)."""
        cache_key = "market_overview"

        with self._cache_lock:
            if cache_key in self.cache:
                return dict(self.cache[cache_key])

        try:
            summary = self._call_market_data(lambda md: md.get_index_summary('VNINDEX'))
            if summary is not None and summary.index_value > 0:
                overview = {
                    'vnindex_current': float(summary.index_value),
                    'vnindex_change': float(summary.index_change),
                    'vnindex_change_pct': float(summary.index_change_percent),
                    'volume': float(summary.total_trade),
                    'timestamp': datetime.now().isoformat(),
                }
                with self._cache_lock:
                    self.cache[cache_key] = overview
                return overview

            # Fallback sang dữ liệu OHLC lịch sử nếu index_summary chưa có dữ liệu
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=self.market_overview_days)).strftime('%Y-%m-%d')
            df = self.get_stock_data('VNINDEX', start_date, end_date, raise_on_error=True)

            if df is not None and not df.empty:
                latest = df.iloc[-1]
                previous = df.iloc[-2] if len(df) > 1 else latest
                prev_close = float(previous['Close'])
                curr_close = float(latest['Close'])

                overview = {
                    'vnindex_current': curr_close,
                    'vnindex_change': curr_close - prev_close,
                    'vnindex_change_pct': ((curr_close - prev_close) / prev_close * 100) if prev_close != 0 else 0.0,
                    'volume': float(latest['Volume']),
                    'timestamp': datetime.now().isoformat(),
                }
                with self._cache_lock:
                    self.cache[cache_key] = overview
                return overview

        except Exception as e:
            self.logger.error(f"Lỗi khi lấy market overview: {str(e)}")

        return None

    def get_available_symbols(self) -> List[str]:
        """Danh sách các mã cổ phiếu phổ biến."""
        return [
            'VCB', 'VHM', 'VIC', 'VNM', 'BID', 'CTG', 'FPT', 'GAS', 'HPG', 'MSN',
            'MBB', 'PLX', 'POW', 'SAB', 'SHB', 'SSI', 'STB', 'TCB', 'TPB', 'VJC',
            'ACB', 'BCM', 'BVH', 'CII', 'DGC', 'DXG', 'EIB', 'GEX', 'GMD', 'HDB',
            'HNG', 'KBC', 'KDC', 'LPB', 'MWG', 'NVL', 'OCB', 'PDR', 'PNJ', 'REE',
        ]


# Alias tương thích nếu caller tham chiếu tên chung
DataFetcher = SSIDataFetcher

# Singleton instance
_data_fetcher: Optional[SSIDataFetcher] = None
_data_fetcher_lock = threading.Lock()


def get_data_fetcher() -> SSIDataFetcher:
    """Lấy instance singleton của SSIDataFetcher (thread-safe)."""
    global _data_fetcher
    if _data_fetcher is None:
        with _data_fetcher_lock:
            if _data_fetcher is None:
                _data_fetcher = SSIDataFetcher()
    return _data_fetcher
