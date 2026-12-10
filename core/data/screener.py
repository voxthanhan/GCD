#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stock Screener Module - Xếp hạng cổ phiếu theo tín hiệu kỹ thuật
Logic thuần Python, không sử dụng AI
"""

import copy
import os
import time
import yaml
import threading
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

from utils.logger import LoggerMixin, log_performance
from core.data.data_fetcher import get_data_fetcher
from core.data.indicators import get_indicators
from core.data.smart_money import get_smart_money_analyzer
from core.data.market_structure import get_market_structure
from core.data.rs_ibd import calculate_rs_ibd
from core.data.mansfield_rs import calculate_mansfield_rs_with_slope
from core.data.score_functions import (
    compute_trend_score, compute_momentum_score, 
    compute_volume_score, compute_volatility_score,
    compute_leadership_score, detect_early_breakout, detect_pre_breakout,  # Super Stock Detection
    compute_entry_zone_score, compute_pullback_entry, compute_base_quality,  # Safe Entry
    compute_momentum_decay_score,  # Momentum trajectory detection
)
from core.data.candlestick import compute_candlestick_score  # Candlestick pattern recognition

from core.data.penalty_reward import (
    PenaltyRewardEngine, PenaltyRewardContext, get_penalty_reward_engine
)
from core.data.signal_classifier import SignalClassifier
from core.data.signal_context import AuditEntry


# =============================================================================
# SCREENER CONFIG LOADER (singleton, loaded once at module level)
# =============================================================================

_SCREENER_CONFIG_PATH = Path(__file__).parent.parent.parent / 'config' / 'screener_config.yaml'


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base dict (deep copy to protect base)."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _get_default_screener_config() -> dict:
    """Return default screener configuration (fallback if YAML not found)."""
    return {
        'default_weights': {
            'trend': 0.30, 'momentum': 0.25,
            'volume': 0.25, 'volatility': 0.20
        },
        'adaptive_weights': {
            'strong_uptrend': {'trend': 0.40, 'momentum': 0.30, 'volume': 0.20, 'volatility': 0.10},
            'strong_downtrend': {'trend': 0.30, 'momentum': 0.25, 'volume': 0.30, 'volatility': 0.15},
            'sideway': {'trend': 0.20, 'momentum': 0.20, 'volume': 0.35, 'volatility': 0.25},
            'high_volatility': {'trend': 0.35, 'momentum': 0.30, 'volume': 0.25, 'volatility': 0.10},
        },
        'regime': {
            'adx_strong_threshold': 25,
            'adx_sideway_threshold': 20,
            'atr_high_vol_threshold': 4.0,
        },
        'post_score': {
            'momentum_decay_factor': 0.20,  # v3.5: unlocked
            'candlestick_factor': 0.16,     # v3.5: unlocked
        },
        'leadership': {
            'industry_flow_threshold': 10.0,
        },
    }


def _load_screener_config() -> dict:
    """Load screener config from YAML with deep-merge fallback to defaults."""
    defaults = _get_default_screener_config()
    try:
        with open(_SCREENER_CONFIG_PATH, 'r', encoding='utf-8') as f:
            user_config = yaml.safe_load(f) or {}
            import logging
            logging.getLogger(__name__).info(f"Loaded YAML config from: {_SCREENER_CONFIG_PATH}")
        return _deep_merge(defaults, user_config)
    except FileNotFoundError:
        return defaults
    except Exception as e:
        print(f"Warning: Could not load screener_config.yaml: {e}")
        return defaults


_SCREENER_CFG = _load_screener_config()


@dataclass
class StockScore:
    """Kết quả scoring cho một cổ phiếu"""
    symbol: str
    total_score: float
    trend_score: float
    momentum_score: float
    volume_score: float
    volatility_score: float
    industry_flow: float  # Điểm dòng tiền ngành (-100 to +100)
    rs_ibd: int  # IBD-style RS ranking (1-99)
    mansfield_rs: float  # Mansfield RS (% above/below 52w MA)
    mansfield_slope: float  # Mansfield RS slope (% per week)
    leadership_score: float = 0.0  # Leadership score (0-100)
    leader_status: str = 'NEUTRAL'  # SUPER_LEADER, LEADER, EMERGING_LEADER, etc.
    is_early_breakout: bool = False  # Early breakout detection flag
    breakout_confidence: float = 0.0  # Breakout confidence (0-100)
    breakout_signal_type: str = 'NONE'  # VCP, POCKET_PIVOT, STANDARD, NONE
    # Pre-Breakout Detection (Multi-Stage Alert)
    pre_breakout_stage: str = 'NONE'  # 'WATCHING' | 'READY' | 'NONE'
    pre_breakout_confidence: float = 0.0  # Pre-breakout confidence (0-100)
    pre_breakout_days_estimate: int = -1  # Estimated days to breakout (-1 = unknown)
    # Safe Entry Point Detection
    entry_zone_score: float = 50.0  # Entry safety score (0-100)
    is_pullback_entry: bool = False  # Pullback entry flag
    pullback_quality: float = 0.0  # Pullback quality (0-100)
    pullback_type: str = 'NONE'  # MA20_PULLBACK, MA50_PULLBACK, NONE
    signal: str = ''
    p_bullish: float = 0.0
    p_neutral: float = 0.0
    p_bearish: float = 0.0
    signal_confidence: float = 0.0
    candlestick_score: float = 50.0  # Candlestick pattern score (0-100)
    data_date: str = ''  # Last trading date from OHLCV data (YYYY-MM-DD)
    details: Dict = None
    # v5.0: Institutional Signal Engine fields
    audit_trail: List = None        # List[AuditEntry] — pipeline stage modifications
    top_contributors: List = None   # Top 3 factors driving signal
    logit_breakdown: Dict = None    # Final logit values {final_bull, final_neut, final_bear}
    calibrated_confidence: float = 0.0  # Multi-dimensional confidence score





class StockScreener(LoggerMixin):
    """
    Screener xếp hạng cổ phiếu dựa trên chỉ báo kỹ thuật
    
    Workflow:
    1. Load danh sách cổ phiếu (universe)
    2. Batch fetch OHLCV
    3. Tính toán indicators
    4. Scoring engine
    5. Ranking
    """
    
    def __init__(self):
        self.data_fetcher = get_data_fetcher()
        self.indicators_calc = get_indicators()
        self.penalty_reward_engine = get_penalty_reward_engine()
        self.signal_classifier = SignalClassifier()
        
        # Load config from YAML (module-level singleton)
        self.config = _SCREENER_CFG
        
        # Trọng số cho các nhóm chỉ báo (from config)
        self.weights = dict(self.config['default_weights'])
        
        # Cấu hình từ .env
        self.default_days_back = int(os.getenv('SCREENER_DAYS_BACK', 200))
        self.default_max_workers = int(os.getenv('SCREENER_MAX_WORKERS', 5))
        
        self.logger.info("StockScreener đã khởi tạo")
    
    def get_default_universe(self) -> List[str]:
        """
        Lấy danh sách tất cả mã cổ phiếu từ database sectors
        Nếu không có database, fallback về danh sách mặc định
        """
        try:
            from database.db_manager import get_db_manager
            db = get_db_manager()
            sectors = db.get_all_sector_watchlists()
            
            # Lấy tất cả unique symbols từ tất cả sectors
            all_symbols = set()
            for symbols in sectors.values():
                all_symbols.update(symbols)
            
            if all_symbols:
                self.logger.info(f"Loaded {len(all_symbols)} symbols from database sectors")
                return list(all_symbols)
        except Exception as e:
            self.logger.warning(f"Could not load from database: {e}")
        
        # Fallback
        return self.data_fetcher.get_available_symbols()
    
    def _get_adaptive_weights(self, indicators: Dict) -> Dict[str, float]:
        """
        Điều chỉnh trọng số dựa trên market regime và hướng xu hướng
        
        - Strong Uptrend (ADX >= 25, +DI > -DI): Ưu tiên Trend + Momentum
        - Strong Downtrend (ADX >= 25, -DI > +DI): Ưu tiên Volume + Volatility (tìm đảo chiều)
        - Moderate Trend (20 <= ADX < 25): Default weights hoặc điều chỉnh theo volatility
        - No Trend (ADX < 20): Ưu tiên Volume + Volatility
        
        Returns:
            Dict với các key: 'trend', 'momentum', 'volume', 'volatility'
        """
        adx = indicators.get('adx', 20) or 20
        atr_pct = indicators.get('atr_pct', 2) or 2
        plus_di = indicators.get('plus_di', 0) or 0
        minus_di = indicators.get('minus_di', 0) or 0
        # Guard: DI data must actually exist to determine trend direction
        # If missing/None, we cannot distinguish uptrend vs downtrend
        di_available = indicators.get('plus_di') is not None and indicators.get('minus_di') is not None
        
        cfg_regime = self.config['regime']
        cfg_adaptive = self.config['adaptive_weights']
        
        if adx >= cfg_regime['adx_strong_threshold']:  # Strong Trend
            if not di_available:
                # DI data missing → cannot determine direction, use safe default weights
                return dict(self.weights)
            elif plus_di > minus_di:  # Strong Uptrend
                return dict(cfg_adaptive['strong_uptrend'])
            else:  # Strong Downtrend - ưu tiên Volume/Volatility để tìm đảo chiều
                return dict(cfg_adaptive['strong_downtrend'])
        elif adx < cfg_regime['adx_sideway_threshold']:  # Sideway/Ranging
            return dict(cfg_adaptive['sideway'])
        else:  # Moderate Trend
            if atr_pct > cfg_regime['atr_high_vol_threshold']:  # High volatility
                return dict(cfg_adaptive['high_volatility'])
            return dict(self.weights)  # Default weights
    
    @log_performance
    def screen_stocks(self, 
                     symbols: Optional[List[str]] = None,
                     days_back: Optional[int] = None,
                     max_workers: Optional[int] = None,
                     progress_callback: Optional[Callable[[int, int], None]] = None) -> List[StockScore]:
        """
        Thực hiện screening toàn bộ danh sách cổ phiếu
        
        Args:
            symbols: Danh sách mã cổ phiếu (None = dùng mặc định)
            days_back: Số ngày dữ liệu lịch sử (None = dùng từ .env)
            max_workers: Số luồng xử lý song song (None = dùng từ .env)
            progress_callback: Callback function(completed, total) để cập nhật tiến độ
            
        Returns:
            Danh sách StockScore đã sắp xếp theo điểm
        """
        if symbols is None:
            symbols = self.get_default_universe()
        if days_back is None:
            days_back = self.default_days_back
        if max_workers is None:
            max_workers = self.default_max_workers
        
        self.logger.info(f"Bắt đầu screening {len(symbols)} cổ phiếu")
        
        # datetime, timedelta already imported at module level
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
        
        # ===== PHASE 1: DATA ENGINE =====
        # Fetch VNINDEX data để tính Relative Strength
        index_df = None
        index_change_pct = None  # Local var — passed explicitly to _save_all_results()
        try:
            index_df = self.data_fetcher.get_stock_data('VNINDEX', start_date, end_date)
            if index_df is not None:
                self.logger.debug(f"Đã fetch VNINDEX data: {len(index_df)} phiên")
                # Compute VNINDEX daily % change for divergence detection
                if len(index_df) >= 2:
                    prev_close = index_df['Close'].iloc[-2]
                    curr_close = index_df['Close'].iloc[-1]
                    if prev_close and prev_close != 0:
                        index_change_pct = (curr_close - prev_close) / prev_close * 100
                        self.logger.info(
                            f"VNINDEX change: {index_change_pct:+.2f}% "
                            f"({prev_close:.2f} → {curr_close:.2f})"
                        )
        except Exception as e:
            self.logger.warning(f"Không thể fetch VNINDEX: {e}")
        
        # Parallel fetch ALL stocks -> price_cache
        price_cache = self._fetch_all_stocks(symbols, start_date, end_date, max_workers)
        self.logger.info(f"Đã fetch {len(price_cache)}/{len(symbols)} mã vào price_cache")
        
        # ===== PHASE 2: PARALLEL CALCULATIONS =====
        # Tính RS IBD, Mansfield RS, Industry Flow song song
        rs_ibd_map = {}
        mansfield_map = {}
        industry_flows = {}
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            future_ibd = executor.submit(calculate_rs_ibd, price_cache)
            future_mansfield = executor.submit(calculate_mansfield_rs_with_slope, price_cache, index_df)
            future_industry = executor.submit(self._calculate_industry_flows_from_cache, price_cache)
            
            try:
                rs_ibd_map = future_ibd.result()
                self.logger.info(f"Đã tính RS IBD cho {len(rs_ibd_map)} mã")
            except Exception as e:
                self.logger.error(f"Lỗi tính RS IBD: {e}")
            
            try:
                mansfield_map = future_mansfield.result()  # Dict[symbol, (rs, slope)]
                self.logger.info(f"Đã tính Mansfield RS+Slope cho {len(mansfield_map)} mã")
            except Exception as e:
                self.logger.error(f"Lỗi tính Mansfield RS: {e}")
            
            try:
                industry_flows = future_industry.result()
                self.logger.info(f"Đã tính Industry Flow cho {len(industry_flows)} ngành")
            except Exception as e:
                self.logger.error(f"Lỗi tính Industry Flow: {e}")
        
        # ===== PRE-COMPUTE DB LOOKUPS (avoid N+1 connections in thread pool) =====
        sector_map = {}  # symbol -> sector_name
        prev_structures = {}  # symbol -> market_structure_dict
        prev_signals = {}  # symbol -> previous signal string (for hysteresis)
        hysteresis_data = {}  # symbol -> (signal_age, flip_count) for Upgrade K
        try:
            from database.db_manager import get_db_manager
            db = get_db_manager()
            # Build symbol -> sector mapping from watchlists
            all_sectors = db.get_all_sector_watchlists()
            for sector, syms in all_sectors.items():
                for s in syms:
                    sector_map[s] = sector
            # Batch fetch previous market structures for hysteresis (single query)
            prev_structures = db.batch_get_latest_market_structures(list(price_cache.keys()))
            self.logger.info(f"Batch prefetch: {len(prev_structures)} previous market structures")
            # Batch fetch previous signals for signal hysteresis (Upgrade E)
            prev_signals = db.batch_get_latest_signals(list(price_cache.keys()))
            self.logger.info(f"Batch prefetch: {len(prev_signals)} previous signals for hysteresis")
            # Batch fetch recent signals for Upgrade K (Enhanced Hysteresis)
            from core.data.signal_classifier import compute_hysteresis_features
            recent_signals_map = db.batch_get_recent_signals(list(price_cache.keys()))
            hysteresis_data = {
                sym: compute_hysteresis_features(signals)
                for sym, signals in recent_signals_map.items()
            }
            self.logger.info(f"Batch prefetch: {len(hysteresis_data)} hysteresis features computed (Upgrade K)")
        except Exception as e:
            self.logger.warning(f"Could not pre-compute DB lookups: {e}")
        
        # ===== PHASE 3: PER-STOCK ANALYSIS =====
        results = []
        completed = 0
        total = len(price_cache)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self._analyze_stock_from_cache, 
                    symbol, 
                    price_cache[symbol], 
                    index_df, 
                    industry_flows,
                    rs_ibd_map.get(symbol, 50),
                    mansfield_map.get(symbol, (0.0, 0.0))[0],  # mansfield_rs
                    mansfield_map.get(symbol, (0.0, 0.0))[1],  # mansfield_slope
                    sector_map,
                    prev_structures,
                    prev_signals,
                    hysteresis_data,  # Upgrade K
                ): symbol 
                for symbol in price_cache.keys()
            }
            
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    score = future.result()
                    if score:
                        results.append(score)
                except Exception as e:
                    self.logger.error(f"Lỗi phân tích {symbol}: {e}")
                
                # Cập nhật tiến độ
                completed += 1
                if progress_callback:
                    try:
                        progress_callback(completed, total)
                    except Exception:
                        pass
        
        # Sắp xếp theo điểm giảm dần
        results.sort(key=lambda x: x.total_score, reverse=True)
        
        self.logger.info(f"Hoàn thành screening, có {len(results)} kết quả")
        
        # Determine last trading date from price_cache for industry flow
        last_data_date = None
        if price_cache:
            try:
                any_df = next(iter(price_cache.values()))
                last_data_date = pd.Timestamp(any_df.index[-1]).strftime('%Y-%m-%d')
            except Exception:
                pass
        
        # ===== PHASE 4: SAVE ALL RESULTS TO DATABASE =====
        self._save_all_results(results, industry_flows, last_data_date, index_change_pct)
        
        return results
    
    def _fetch_all_stocks(self, symbols: List[str], start_date: str, end_date: str, 
                          max_workers: int = 5) -> Dict[str, pd.DataFrame]:
        """
        Parallel fetch tất cả stocks vào price_cache với retry logic
        Sử dụng TTLCache trong data_fetcher để tránh fetch trùng lặp
        
        Args:
            symbols: Danh sách mã cổ phiếu
            start_date, end_date: Khoảng thời gian
            max_workers: Số luồng song song
            
        Returns:
            Dict[symbol, DataFrame]
        """
        # Retry configuration từ .env hoặc mặc định
        max_retries = int(os.getenv('FETCH_MAX_RETRIES', 3))
        base_delay = float(os.getenv('FETCH_RETRY_DELAY', 1.0))
        
        price_cache = {}
        failed_symbols = []
        
        def fetch_one_with_retry(symbol):
            """Fetch với exponential backoff retry"""
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    # Sử dụng raise_on_error=True để exception được propagate lên cho retry logic
                    df = self.data_fetcher.get_stock_data(
                        symbol, start_date, end_date,
                        raise_on_error=True
                    )
                    if df is not None:
                        return symbol, df, None  # Success
                    # df is None (không có dữ liệu, không phải lỗi) - không cần retry
                    return symbol, None, None
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        # Exponential backoff: 1s, 2s, 4s...
                        delay = base_delay * (2 ** attempt)
                        self.logger.debug(f"Retry {attempt + 1}/{max_retries} cho {symbol} sau lỗi: {e}")
                        time.sleep(delay)
            
            # Đã retry hết, return với error
            return symbol, None, last_exception
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(fetch_one_with_retry, s): s for s in symbols}
            for future in as_completed(futures):
                symbol, df, error = future.result()
                if df is not None and len(df) >= 50:
                    price_cache[symbol] = df
                elif error is not None:
                    failed_symbols.append(symbol)
                    self.logger.debug(f"Không thể fetch {symbol} sau {max_retries} lần thử: {error}")
        
        if failed_symbols:
            self.logger.warning(f"Có {len(failed_symbols)} mã không fetch được sau {max_retries} lần thử")
        
        return price_cache
    
    def _calculate_industry_flows_from_cache(self, price_cache: Dict[str, pd.DataFrame]) -> Dict:
        """
        Tính Industry Flow từ price_cache (đã fetch sẵn)
        
        Args:
            price_cache: Dict[symbol, DataFrame]
            
        Returns:
            Dict[sector_name, IndustryFlowResult]
        """
        try:
            from database.db_manager import get_db_manager
            db = get_db_manager()
            sectors = db.get_all_sector_watchlists()
            
            if not sectors:
                return {}
            
            smart_money = get_smart_money_analyzer()
            industry_flows = {}
            
            for sector, symbols in sectors.items():
                # Lọc chỉ những symbol có trong price_cache
                sector_data = {s: price_cache[s] for s in symbols if s in price_cache}
                
                if sector_data:
                    flow_result = smart_money.calculate_industry_flow(sector_data)
                    flow_result.sector = sector
                    industry_flows[sector] = flow_result
            
            return industry_flows
            
        except Exception as e:
            self.logger.error(f"Lỗi tính Industry Flow từ cache: {e}")
            return {}
    
    def _analyze_stock_from_cache(self, symbol: str, df: pd.DataFrame, 
                                   index_df: Optional[pd.DataFrame],
                                   industry_flows: Optional[Dict],
                                   rs_ibd: int = 50,
                                   mansfield_rs: float = 0.0,
                                   mansfield_slope: float = 0.0,
                                   sector_map: Optional[Dict[str, str]] = None,
                                   prev_structures: Optional[Dict[str, Dict]] = None,
                                   prev_signals: Optional[Dict[str, str]] = None,
                                   hysteresis_data: Optional[Dict] = None) -> Optional[StockScore]:
        """
        Phân tích một cổ phiếu từ cached data
        
        Args:
            symbol: Mã cổ phiếu
            df: DataFrame OHLCV đã fetch sẵn
            index_df: DataFrame của VNINDEX
            industry_flows: Dict mapping sector -> IndustryFlowResult
            rs_ibd: RS IBD ranking (1-99)
            mansfield_rs: Mansfield RS (%)
            mansfield_slope: Mansfield RS slope (% per week)
            sector_map: Pre-computed symbol -> sector_name mapping (avoids N+1 DB calls)
            prev_structures: Pre-computed symbol -> market_structure dict (avoids N+1 DB calls)
            prev_signals: Pre-computed symbol -> previous signal string (avoids N+1 DB calls)
        """
        try:
            if df is None or len(df) < 50:
                return None
            
            # Tính chỉ báo
            indicators = self.indicators_calc.calculate_all_indicators(df)
            if not indicators:
                return None
            
            # Tính Relative Strength so với VNINDEX (date-aligned)
            if index_df is not None and len(index_df) >= 20:
                common_dates = df.index.intersection(index_df.index)
                if len(common_dates) >= 20:
                    stock_close = df['Close'].loc[common_dates].values.astype(float)
                    index_close = index_df['Close'].loc[common_dates].values.astype(float)
                    rs_data = self.indicators_calc.calculate_relative_strength(stock_close, index_close)
                    indicators.update(rs_data)
            
            # Tính Smart Money Flow
            smart_money = get_smart_money_analyzer()
            high = df['High'].values.astype(float)
            low = df['Low'].values.astype(float)
            close = df['Close'].values.astype(float)
            volume = df['Volume'].values.astype(float)
            
            mfs_data = smart_money.calculate_mfs(high, low, close, volume)
            indicators['clv'] = mfs_data.get('clv', 0)
            indicators['mfs_smooth'] = mfs_data.get('mfs_smooth', 0)
            
            # Wyckoff Effort vs Result analysis
            effort_data = smart_money.calculate_effort_vs_result(
                clv=indicators['clv'],
                volume_ratio=indicators.get('volume_ratio', 1) or 1
            )
            indicators['effort_vs_result'] = effort_data.get('effort_signal', 0)
            indicators['effort_type'] = effort_data.get('effort_type', 'NEUTRAL')
            
            # ===== LOAD PREVIOUS STAGE DATA FOR HYSTERESIS =====
            # Uses pre-computed prev_structures dict (no DB call in thread)
            prev_structure = (prev_structures or {}).get(symbol)
            if prev_structure:
                indicators['previous_stage'] = prev_structure.get('stage', 0)
                indicators['stage_confirmed'] = prev_structure.get('stage_confirmed', False)
                indicators['stage_confirmation_days'] = prev_structure.get('stage_confirmation_days', 0)
            
            # ===== MARKET STRUCTURE ANALYSIS =====
            market_struct = get_market_structure()
            struct_data = market_struct.analyze(df, indicators)  # Pass indicators for Stage Analysis
            indicators.update(struct_data)
            
            # ===== FIBONACCI LEVELS (after market structure, uses swing points) =====
            from core.data.fibonacci import calculate_fibonacci_levels
            fib_data = calculate_fibonacci_levels(
                df=df,
                swing_highs=indicators.get('_swing_highs_raw', []),
                swing_lows=indicators.get('_swing_lows_raw', []),
                current_price=float(df['Close'].iloc[-1]),
                indicators=indicators,
            )
            indicators.update(fib_data)
            
            # ===== INJECT INDUSTRY FLOW DATA =====
            # Uses pre-computed sector_map dict (no DB call in thread)
            if industry_flows and sector_map:
                sector = sector_map.get(symbol)
                if sector and sector in industry_flows:
                    flow_result = industry_flows[sector]
                    indicators['industry_flow'] = flow_result.net_mf
                    indicators['industry_flow_5d_trend'] = flow_result.flow_5d_trend
            
            # Tính điểm (truyền thêm rs_ibd, mansfield_rs, mansfield_slope)
            # Pass pre-computed previous signal for hysteresis (no DB call in thread)
            _prev_signal = (prev_signals or {}).get(symbol, '')
            _signal_age, _flip_count = (hysteresis_data or {}).get(symbol, (0, 0))
            return self._compute_score(symbol, df, indicators, rs_ibd, mansfield_rs, mansfield_slope,
                                        prev_signal=_prev_signal,
                                        signal_age=_signal_age,
                                        flip_count_5bar=_flip_count)
            
        except Exception as e:
            self.logger.debug(f"Không thể phân tích {symbol}: {e}")
            return None
    
    def _compute_score(self, symbol: str, df: pd.DataFrame, indicators: Dict,
                        rs_ibd: int = 50, mansfield_rs: float = 0.0,
                        mansfield_slope: float = 0.0,
                        prev_signal: str = '',
                        signal_age: int = 0,
                        flip_count_5bar: int = 0) -> StockScore:
        """
        Tính điểm tổng hợp cho cổ phiếu - REFACTORED VERSION
        
        Sử dụng 4 hàm scoring độc lập với smooth scaling thay vì hard thresholds.
        Mỗi factor được tính riêng và trả về cả score lẫn breakdown chi tiết.
        
        Thang điểm: 0-100
        """
        close = df['Close'].iloc[-1]
        
        # Extract last trading date from DataFrame index
        try:
            data_date = pd.Timestamp(df.index[-1]).strftime('%Y-%m-%d')
        except Exception:
            data_date = datetime.now().strftime('%Y-%m-%d')
        
        # Tính price change
        price_change = 0
        if len(df) >= 2:
            prev_close = df['Close'].iloc[-2]
            if prev_close and prev_close != 0:
                price_change = (close - prev_close) / prev_close * 100
        
        # Inject price_change_pct into indicators for D6 Extreme Candle Warning
        indicators['price_change_pct'] = price_change
        # Inject close price for VCP Breakout pivot distance calculation (v7.0)
        indicators['close'] = close
        
        # =====================================================================
        # COMPUTE INDIVIDUAL FACTOR SCORES (using score_functions module)
        # =====================================================================
        
        trend_score, trend_breakdown = compute_trend_score(close, indicators)
        momentum_score, momentum_breakdown = compute_momentum_score(indicators)
        volume_score, volume_breakdown = compute_volume_score(close, price_change, indicators)
        volatility_score, volatility_breakdown = compute_volatility_score(price_change, indicators)
        momentum_decay_score, momentum_decay_breakdown = compute_momentum_decay_score(indicators)
        candlestick_score, candlestick_breakdown = compute_candlestick_score(df, indicators)
        
        # =====================================================================
        # TỔNG HỢP - ADAPTIVE WEIGHTS
        # =====================================================================
        
        adaptive_weights = self._get_adaptive_weights(indicators)
        total_score = (
            trend_score * adaptive_weights['trend'] +
            momentum_score * adaptive_weights['momentum'] +
            volume_score * adaptive_weights['volume'] +
            volatility_score * adaptive_weights['volatility']
        )
        
        # Post-score: Momentum Decay adjustment (from config)
        # momentum_decay_score: 0-100, neutral=50
        # > 50 = momentum accelerating (bonus), < 50 = decaying (penalty)
        cfg_post = self.config['post_score']
        decay_adjustment = (momentum_decay_score - 50) * cfg_post['momentum_decay_factor']
        total_score += decay_adjustment
        
        # Post-score: Candlestick confirmation adjustment (from config)
        # candlestick_score: 0-100, neutral=50
        # > 50 = bullish patterns (bonus), < 50 = bearish patterns (penalty)
        candle_adjustment = (candlestick_score - 50) * cfg_post['candlestick_factor']
        total_score += candle_adjustment
        
        total_score = max(0, min(100, total_score))
        
        # =====================================================================
        # POST-SCORE ADJUSTMENTS via PenaltyRewardEngine
        # =====================================================================
        
        # Get key indicators for context building
        adx = indicators.get('adx', 0) or 0
        volume_ratio = indicators.get('volume_ratio', 1) or 1
        msb_type = indicators.get('msb_type', 'NONE')
        poc_slope = indicators.get('poc_slope', 0) or 0
        structure_bias = indicators.get('structure_bias', 'NEUTRAL')
        z_poc = indicators.get('z_score_poc', 0) or 0
        extension_dir = indicators.get('extension_direction', 'NEUTRAL')
        current_zone = indicators.get('current_zone', 'NEUTRAL')
        zone_test_score = indicators.get('zone_test_score', 50) or 50
        industry_flow = indicators.get('industry_flow', 0) or 0
        industry_trend = indicators.get('industry_flow_5d_trend', 0) or 0
        vah = indicators.get('vah', 0) or 0
        clv = indicators.get('clv', 0) or 0
        
        # Check liquidity void
        lvn_zones = indicators.get('lvn_zones', []) or []
        in_liquidity_void = any(
            zone[0] <= close <= zone[1] for zone in lvn_zones
        )
        
        # =====================================================================
        # LEADERSHIP SCORE & EARLY BREAKOUT (compute before penalty/reward)
        # =====================================================================
        
        tightness = trend_breakdown.get('tightness_score', 0)
        
        leadership_score, leader_status, leader_breakdown = compute_leadership_score(
            rs_ibd=rs_ibd,
            mansfield_rs=mansfield_rs,
            mansfield_slope=mansfield_slope,
            momentum_score=momentum_score,
            industry_flow=industry_flow,
            industry_trend=industry_trend,
            industry_flow_threshold=self.config['leadership']['industry_flow_threshold'],
            # NEW: Stage context
            stage=indicators.get('stage', 0) or 0,
            stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN'
        )
        
        is_early_breakout, breakout_confidence, breakout_breakdown = detect_early_breakout(
            tightness_score=tightness,
            volume_ratio=volume_ratio,
            close=close,
            vah=vah,
            clv=clv,
            msb_type=msb_type,
            price_change=price_change,
            # NEW: VCP & Pocket Pivot from market structure analysis
            vcp_detected=indicators.get('vcp_detected', False),
            vcp_confidence=indicators.get('vcp_confidence', 0),
            vcp_pivot_price=indicators.get('vcp_pivot_price', 0),
            pocket_pivot_detected=indicators.get('pocket_pivot_detected', False),
            pocket_pivot_confidence=indicators.get('pocket_pivot_confidence', 0),
            # Volume Profile compression (Coiled Spring detection)
            val=indicators.get('val', 0) or 0,
            poc=indicators.get('poc', 0) or 0,
            # NEW: Stage context
            stage=indicators.get('stage', 0) or 0,
            stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN'
        )

        # Pre-Breakout Detection (Multi-Stage Alert System)
        pre_breakout_stage, pre_breakout_confidence, pre_breakout_breakdown = detect_pre_breakout(
            tightness_score=tightness,
            volume_ratio=volume_ratio,
            volume_ratio_3d_avg=indicators.get('volume_ratio_3d_avg', 1.0) or 1.0,
            close=close,
            vcp_detected=indicators.get('vcp_detected', False),
            vcp_confidence=indicators.get('vcp_confidence', 0),
            vcp_pivot_price=indicators.get('vcp_pivot_price', 0),
            vcp_tightness_last=indicators.get('vcp_tightness_last', 100.0) or 100.0,
            msb_type=msb_type,
            structure_bias=structure_bias,
            # Volume Profile compression (Coiled Spring detection)
            vah=indicators.get('vah', 0) or 0,
            val=indicators.get('val', 0) or 0,
            poc=indicators.get('poc', 0) or 0,
            # FIX P1: Pass stage context for Stage 4 filtering
            stage=indicators.get('stage', 0) or 0,
            stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN'
        )
        
        # =====================================================================
        # SAFE ENTRY POINT DETECTION (compute before penalty/reward)
        # =====================================================================

        
        entry_zone_score, entry_zone_breakdown = compute_entry_zone_score(close, indicators)
        
        is_pullback_entry, pullback_quality, pullback_type, pullback_breakdown = compute_pullback_entry(
            close, indicators, trend_score
        )
        
        base_quality, base_breakdown = compute_base_quality(close, indicators)
        
        # =====================================================================
        # BUILD CONTEXT & COMPUTE ADJUSTMENTS via ENGINE
        # =====================================================================
        
        ctx = PenaltyRewardContext(
            # Price Extension
            z_poc=z_poc,
            extension_dir=extension_dir,
            current_zone=current_zone,
            zone_test_score=zone_test_score,
            in_liquidity_void=in_liquidity_void,
            # Trend Detection
            trend_score=trend_score,
            msb_type=msb_type,
            structure_bias=structure_bias,
            volume_ratio=volume_ratio,
            adx=adx,
            poc_slope=poc_slope,
            # Relative Strength
            rs_ibd=rs_ibd,
            mansfield_rs=mansfield_rs,
            mansfield_slope=mansfield_slope,
            # Industry
            industry_flow=industry_flow,
            industry_trend=industry_trend,
            # Leadership (pre-computed)
            leadership_score=leadership_score,
            leader_status=leader_status,
            is_early_breakout=is_early_breakout,
            breakout_confidence=breakout_confidence,
            # Entry Quality (pre-computed)
            entry_zone_score=entry_zone_score,
            is_pullback_entry=is_pullback_entry,
            pullback_quality=pullback_quality,
            volume_ratio_3d_avg=indicators.get('volume_ratio_3d_avg', 1.0) or 1.0,
            # === Smart Logic v2.0 Fields ===
            atr_pct=indicators.get('atr_pct', 2.0) or 2.0,
            momentum_score=momentum_score,
            rsi=indicators.get('rsi', 50) or 50,
            rsi_divergence=indicators.get('rsi_divergence', 'NONE') or 'NONE',
            tightness_score=tightness,
            base_quality_score=base_quality,
            # Stage context (Stan Weinstein)
            stage=indicators.get('stage', 0) or 0,
            stage_confirmed=indicators.get('stage_confirmed', False),
            stage_name=indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
        )
        
        # Apply all penalty/reward adjustments via engine
        # v2.0: Save pre-PR score to compute delta for signal classifier
        pre_pr_score = total_score
        total_score, pr_breakdown = self.penalty_reward_engine.compute_all_adjustments(
            ctx, total_score
        )
        penalty_reward_delta = total_score - pre_pr_score  # Upgrade A: for classifier
        
        # Extract key values from breakdown for detail dict
        rs_penalty_factor = pr_breakdown.get('rs_penalty_factor', 1.0)
        extension_adjustment = pr_breakdown.get('extension', {}).get('final_adjustment', 0)
        leadership_multiplier = pr_breakdown.get('leadership_multiplier', {}).get('total_multiplier', 1.0)
        entry_adjustment = pr_breakdown.get('entry_adjustment', {}).get('total_adjustment', 0)
        industry_veto_detail = pr_breakdown.get('industry_veto', {})
        
        # Market regime for debugging (read from config, same thresholds as _get_adaptive_weights)
        cfg_regime = self.config['regime']
        if adx >= cfg_regime['adx_strong_threshold']:
            market_regime = 'STRONG_TREND'
        elif adx < cfg_regime['adx_sideway_threshold']:
            market_regime = 'SIDEWAY'
        else:
            market_regime = 'MODERATE_TREND'
        
        # Xác định tín hiệu bằng Softmax Classifier (v2.0)
        signal_result = self.signal_classifier.classify(
            trend_score=trend_score,
            momentum_score=momentum_score,
            volume_score=volume_score,
            volatility_score=volatility_score,
            indicators=indicators,
            stage=indicators.get('stage', 0) or 0,
            stage_confirmed=indicators.get('stage_confirmed', False),
            rs_ibd=rs_ibd,
            mansfield_rs=mansfield_rs,
            mansfield_slope=mansfield_slope,
            momentum_decay_score=momentum_decay_score,
            candlestick_score=candlestick_score,
            entry_zone_score=entry_zone_score,
            # === v2.0 NEW PARAMETERS ===
            penalty_reward_delta=penalty_reward_delta,   # Upgrade A: PR delta
            previous_signal=prev_signal,                 # Upgrade E: hysteresis
            signal_age=signal_age,                       # Upgrade K: age-dependent inertia
            flip_count_5bar=flip_count_5bar,             # Upgrade K: whipsaw detection
            # === v9.0: Structural Anchor ===
            total_score=pre_pr_score,                    # Base_Bias input (pre-PR, avoids double-counting)
        )
        signal = signal_result.signal
        
        # Extract common indicators for details
        rsi = indicators.get('rsi', 50) or 50
        mfi = indicators.get('mfi', 50) or 50
        macd_hist = indicators.get('macd_histogram')
        if macd_hist is None:
            macd_hist = 0
        atr_pct = indicators.get('atr_pct', 2) or 2
        clv = indicators.get('clv', 0) or 0
        plus_di = indicators.get('plus_di', 0) or 0
        minus_di = indicators.get('minus_di', 0) or 0
        
        return StockScore(
            symbol=symbol,
            total_score=round(total_score, 2),
            trend_score=round(trend_score, 2),
            momentum_score=round(momentum_score, 2),
            volume_score=round(volume_score, 2),
            volatility_score=round(volatility_score, 2),
            industry_flow=round(industry_flow, 2),
            rs_ibd=rs_ibd,
            mansfield_rs=round(mansfield_rs, 2),
            mansfield_slope=round(mansfield_slope, 3),
            leadership_score=round(leadership_score, 2),
            leader_status=leader_status,
            is_early_breakout=is_early_breakout,
            breakout_confidence=round(breakout_confidence, 2),
            breakout_signal_type=breakout_breakdown.get('signal_type', 'NONE'),
            # Pre-Breakout Detection (Multi-Stage Alert)
            pre_breakout_stage=pre_breakout_stage,
            pre_breakout_confidence=round(pre_breakout_confidence, 2),
            pre_breakout_days_estimate=pre_breakout_breakdown.get('days_estimate', -1),

            # Safe Entry Point Detection
            entry_zone_score=round(entry_zone_score, 2),
            is_pullback_entry=is_pullback_entry,
            pullback_quality=round(pullback_quality, 2),
            pullback_type=pullback_type,
            signal=signal,
            p_bullish=signal_result.p_bullish,
            p_neutral=signal_result.p_neutral,
            p_bearish=signal_result.p_bearish,
            signal_confidence=signal_result.confidence,
            candlestick_score=round(candlestick_score, 2),
            # v5.0: Institutional Signal Engine fields
            audit_trail=signal_result.audit_trail,
            top_contributors=signal_result.top_contributors,
            logit_breakdown=signal_result.logit_breakdown,
            calibrated_confidence=signal_result.calibrated_confidence,
            data_date=data_date,

            details={
                'close': close,
                'open': float(df['Open'].iloc[-1]) if 'Open' in df.columns else close,
                'high': float(df['High'].iloc[-1]) if 'High' in df.columns else close,
                'low': float(df['Low'].iloc[-1]) if 'Low' in df.columns else close,
                'rsi': round(rsi, 2),
                'mfi': round(mfi, 2),
                'macd_hist': round(macd_hist, 4) if macd_hist is not None else 0,
                'volume_ratio': round(volume_ratio, 2),
                'volume_ratio_3d_avg': float(indicators.get('volume_ratio_3d_avg', 1.0) or 1.0),
                'clv': round(clv, 2),
                'trend': indicators.get('trend', 'N/A'),
                'momentum': indicators.get('momentum', 'N/A'),
                'adx': round(adx, 2),
                'plus_di': round(plus_di, 2),
                'minus_di': round(minus_di, 2),
                'atr_pct': round(atr_pct, 2),
                'rsi_divergence': indicators.get('rsi_divergence', 'NONE') or 'NONE',
                'market_regime': market_regime,
                'adaptive_weights': adaptive_weights,
                'distance_to_resistance': round(indicators.get('distance_to_resistance', 0) or 0, 2),
                'risk_reward': round(indicators.get('risk_reward_ratio', 0) or 0, 2),
                'relative_strength': round(indicators.get('relative_strength', 0) or 0, 2),
                # Sub-scores from breakdowns
                'trend_breakdown': trend_breakdown,
                'momentum_breakdown': momentum_breakdown,
                'volume_breakdown': volume_breakdown,
                'volatility_breakdown': volatility_breakdown,
                'momentum_decay_score': round(momentum_decay_score, 2),
                'momentum_decay_adjustment': round(decay_adjustment, 2),
                'momentum_decay_breakdown': momentum_decay_breakdown,
                'candlestick_score': round(candlestick_score, 2),
                'candlestick_adjustment': round(candle_adjustment, 2),
                'candlestick_breakdown': candlestick_breakdown,
                # Market Structure
                'poc': round(indicators.get('poc', 0) or 0, 2),
                'poc_slope': round(poc_slope, 4),
                'vah': round(indicators.get('vah', 0) or 0, 2),
                'val': round(indicators.get('val', 0) or 0, 2),
                'lvn_zones': lvn_zones,
                'current_zone': current_zone,
                'zone_test_score': round(zone_test_score, 2),
                # MSB/CHoCH
                'msb_detected': indicators.get('msb_detected', False),
                'msb_type': msb_type,
                'structure_bias': structure_bias,
                # FVG
                'fvg_count': indicators.get('fvg_count', 0),
                'fvg_zone_overlap_bonus': indicators.get('fvg_zone_overlap_bonus', 0),
                # Liquidity Sweep
                'sweep_detected': indicators.get('sweep_detected', False),
                'sweep_type': indicators.get('sweep_type', 'NONE'),
                'sweep_confirmed': indicators.get('sweep_confirmed', False),
                # VCP/Pocket Pivot (top-level keys for save_market_structure_results)
                'vcp_detected': indicators.get('vcp_detected', False),
                'vcp_confidence': indicators.get('vcp_confidence', 0) or 0,
                'vcp_pivot_price': indicators.get('vcp_pivot_price', 0) or 0,
                'vcp_tightness_last': indicators.get('vcp_tightness_last', 100.0),
                'pocket_pivot_detected': indicators.get('pocket_pivot_detected', False),
                'pocket_pivot_confidence': indicators.get('pocket_pivot_confidence', 0) or 0,
                # Price Extension Anti-FOMO
                'z_score_poc': round(z_poc, 3),
                'z_score_vah': round(indicators.get('z_score_vah', 0) or 0, 3),
                'z_score_val': round(indicators.get('z_score_val', 0) or 0, 3),
                'extension_direction': extension_dir,
                'extension_adjustment': round(extension_adjustment, 2),
                'in_liquidity_void': in_liquidity_void,
                'lvn_zone_count': len(lvn_zones),
                # RS-Based Leader Detection (Layer 2)
                'rs_penalty_factor': rs_penalty_factor,
                # Leadership & Early Breakout (Super Stock Detection)
                'leadership_multiplier': round(leadership_multiplier, 4),
                'leader_breakdown': leader_breakdown,
                'breakout_breakdown': breakout_breakdown,
                'pre_breakout_breakdown': pre_breakout_breakdown,
                # Safe Entry Point Detection
                'entry_adjustment': round(entry_adjustment, 2),
                'entry_zone_breakdown': entry_zone_breakdown,
                'pullback_breakdown': pullback_breakdown,
                'base_quality_score': round(base_quality, 2),
                'base_breakdown': base_breakdown,
                # Stage Analysis (Stan Weinstein)
                'stage': indicators.get('stage', 0) or 0,
                'stage_name': indicators.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                'stage_sub': indicators.get('stage_sub', 'UNKNOWN') or 'UNKNOWN',
                'stage_confidence': indicators.get('stage_confidence', 0) or 0,
                'stage_ma_slope': indicators.get('stage_ma_slope', 0) or 0,
                'stage_price_vs_ma': indicators.get('stage_price_vs_ma', 0) or 0,
                'stage_transition_signal': indicators.get('stage_transition_signal', '') or '',
                'stage_confirmed': indicators.get('stage_confirmed', False) or False,
                'stage_confirmation_days': indicators.get('stage_confirmation_days', 0) or 0,
                'stage_raw': indicators.get('stage_raw', 0) or 0,
                'stage_probabilities': indicators.get('stage_probabilities', None),
                # Fibonacci Levels
                'fib_direction': indicators.get('fib_direction', 'NEUTRAL'),
                'fib_zone': indicators.get('fib_zone', 'NEUTRAL'),
                'fib_nearest_level': round(indicators.get('fib_nearest_level', 0) or 0, 2),
                'fib_nearest_name': indicators.get('fib_nearest_name', ''),
                'fib_distance_pct': round(indicators.get('fib_distance_to_nearest_pct', 0) or 0, 3),
                'fib_confluence_score': round(indicators.get('fib_confluence_score', 0) or 0, 2),
                'fib_support': round(indicators.get('fib_support', 0) or 0, 2),
                'fib_resistance': round(indicators.get('fib_resistance', 0) or 0, 2),
            }

        )
    

    def _save_all_results(self, results: List[StockScore], 
                           industry_flows: Dict, 
                           last_data_date: Optional[str] = None,
                           index_change_pct: Optional[float] = None):
        """
        Lưu TẤT CẢ kết quả vào database (centralized save).
        Gồm 4 bảng: industry_flow, market_structure, screener_history, indicators.
        
        Args:
            results: Danh sách StockScore đã tính xong
            industry_flows: Dict mapping sector -> IndustryFlowResult
            last_data_date: Ngày giao dịch cuối (YYYY-MM-DD)
            index_change_pct: VNINDEX daily % change (explicit, no shared state)
        """
        try:
            from database.db_manager import get_db_manager
            db = get_db_manager()
            
            # 1. Industry Flow
            if industry_flows:
                db.save_industry_flow_results(industry_flows, flow_date=last_data_date)
            
            # 2. VNINDEX daily % change (for price-breadth divergence)
            if last_data_date and index_change_pct is not None:
                db.save_index_daily_change(last_data_date, index_change_pct)
            
            if not results:
                return
            
            # 3. Market Structure (stage persistence cho hysteresis)
            db.save_market_structure_results(results)
            
            # 4. Screener Results (scores, signals, breakout...)
            db.save_screener_results(results)
            
            # 5. Technical Indicators (RSI, MFI, ADX...)
            db.save_screener_indicators(results)
            
        except Exception as e:
            self.logger.error(f"Lỗi lưu kết quả: {e}")
    


# Singleton instance (thread-safe)
_screener: Optional[StockScreener] = None
_screener_lock = threading.Lock()

def get_screener() -> StockScreener:
    """Lấy instance singleton của StockScreener (thread-safe)"""
    global _screener
    if _screener is None:
        with _screener_lock:
            if _screener is None:  # Double-checked locking
                _screener = StockScreener()
    return _screener
