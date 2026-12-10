#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Technical Indicators Module - Tính toán chỉ báo kỹ thuật với TA-Lib
"""

import os
import threading
import pandas as pd
import numpy as np
import talib
from typing import Dict, Optional, Any
import json

from utils.logger import LoggerMixin, log_performance


class TechnicalIndicators(LoggerMixin):
    """
    Tính toán các chỉ báo kỹ thuật
    Sử dụng TA-Lib cho tính toán nhanh và chính xác
    """
    
    def __init__(self):
        self.min_data_points = int(os.getenv('MIN_DATA_POINTS', 50))
        self.logger.info("TechnicalIndicators đã khởi tạo")
    
    @log_performance
    def calculate_all_indicators(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Tính toán tất cả chỉ báo kỹ thuật
        
        Args:
            df: DataFrame với các cột OHLCV
            
        Returns:
            Dict chứa tất cả chỉ báo
        """
        if df is None or df.empty:
            return {}
        
        # Đảm bảo có đủ dữ liệu
        if len(df) < self.min_data_points:
            self.logger.warning(f"Không đủ dữ liệu để tính chỉ báo (cần ít nhất {self.min_data_points} phiên)")
            return {}
        
        indicators = {}
        
        # Lấy dữ liệu OHLCV
        close = df['Close'].values.astype(float)
        high = df['High'].values.astype(float)
        low = df['Low'].values.astype(float)
        open_price = df['Open'].values.astype(float)
        volume = df['Volume'].values.astype(float)
        
        try:
            # ========== TREND INDICATORS ==========
            
            # Moving Averages
            indicators['sma_20'] = self._safe_last(talib.SMA(close, timeperiod=20))
            indicators['sma_50'] = self._safe_last(talib.SMA(close, timeperiod=50))
            indicators['sma_100'] = self._safe_last(talib.SMA(close, timeperiod=100))
            indicators['sma_200'] = self._safe_last(talib.SMA(close, timeperiod=200))
            
            # SMA150 for Stage Analysis (proxy for 30-week MA - Stan Weinstein)
            sma_150 = talib.SMA(close, timeperiod=150)
            indicators['sma_150'] = self._safe_last(sma_150)
            
            # SMA 150 slope (% change per 4 weeks = ~20 days)
            if len(sma_150) > 20 and not np.isnan(sma_150[-20]):
                sma_150_slope_pct = (sma_150[-1] - sma_150[-20]) / sma_150[-20] * 100 / 4  # Per week
                indicators['sma_150_slope'] = float(sma_150_slope_pct) if not np.isnan(sma_150_slope_pct) else 0
            else:
                indicators['sma_150_slope'] = 0
            
            # Price distance from MA150 (% above/below)
            if indicators['sma_150'] and indicators['sma_150'] > 0:
                indicators['price_vs_ma_150_pct'] = (close[-1] - indicators['sma_150']) / indicators['sma_150'] * 100
            else:
                indicators['price_vs_ma_150_pct'] = 0
            
            indicators['ema_12'] = self._safe_last(talib.EMA(close, timeperiod=12))
            indicators['ema_26'] = self._safe_last(talib.EMA(close, timeperiod=26))
            indicators['ema_50'] = self._safe_last(talib.EMA(close, timeperiod=50))
            
            # MACD
            macd, macd_signal, macd_hist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
            indicators['macd'] = self._safe_last(macd)
            indicators['macd_signal'] = self._safe_last(macd_signal)
            indicators['macd_histogram'] = self._safe_last(macd_hist)
            # MACD histogram phiên trước - để đo gia tốc momentum
            indicators['macd_histogram_prev'] = macd_hist[-2] if len(macd_hist) >= 2 and not np.isnan(macd_hist[-2]) else 0
            
            # ADX - Average Directional Index
            indicators['adx'] = self._safe_last(talib.ADX(high, low, close, timeperiod=14))
            indicators['plus_di'] = self._safe_last(talib.PLUS_DI(high, low, close, timeperiod=14))
            indicators['minus_di'] = self._safe_last(talib.MINUS_DI(high, low, close, timeperiod=14))
            
            # Parabolic SAR
            indicators['psar'] = self._safe_last(talib.SAR(high, low, acceleration=0.02, maximum=0.2))
            
            # ========== MOMENTUM INDICATORS ==========
            
            # RSI
            rsi_array = talib.RSI(close, timeperiod=14)
            indicators['rsi'] = self._safe_last(rsi_array)
            
            # RSI Slope - Rate of change for momentum preservation detection
            if len(rsi_array) > 5 and not np.isnan(rsi_array[-5]):
                rsi_slope = (rsi_array[-1] - rsi_array[-5]) / 5
                indicators['rsi_slope'] = float(rsi_slope) if not np.isnan(rsi_slope) else 0
                
                # RSI Acceleration (slope of slope) - for detecting turning points
                if len(rsi_array) > 8 and not np.isnan(rsi_array[-8]):
                    rsi_slope_prev = (rsi_array[-4] - rsi_array[-8]) / 4
                    rsi_accel = rsi_slope - rsi_slope_prev
                    indicators['rsi_accel'] = float(rsi_accel) if not np.isnan(rsi_accel) else 0
            
            # Stochastic
            slowk, slowd = talib.STOCH(high, low, close, fastk_period=14, slowk_period=3, slowd_period=3)
            indicators['stoch_k'] = self._safe_last(slowk)
            indicators['stoch_d'] = self._safe_last(slowd)
            
            # CCI - Commodity Channel Index
            indicators['cci'] = self._safe_last(talib.CCI(high, low, close, timeperiod=20))
            
            # MFI - Money Flow Index
            mfi_array = talib.MFI(high, low, close, volume, timeperiod=14)
            indicators['mfi'] = self._safe_last(mfi_array)
            
            # MFI Slope - Rate of change for slope-based overbought detection
            if len(mfi_array) > 5 and not np.isnan(mfi_array[-5]):
                mfi_slope = (mfi_array[-1] - mfi_array[-5]) / 5
                indicators['mfi_slope'] = float(mfi_slope) if not np.isnan(mfi_slope) else 0
                
                # MFI Acceleration (slope of slope) - for detecting turning points
                if len(mfi_array) > 8 and not np.isnan(mfi_array[-8]):
                    mfi_slope_prev = (mfi_array[-4] - mfi_array[-8]) / 4
                    mfi_accel = mfi_slope - mfi_slope_prev
                    indicators['mfi_accel'] = float(mfi_accel) if not np.isnan(mfi_accel) else 0
            
            # Williams %R
            indicators['willr'] = self._safe_last(talib.WILLR(high, low, close, timeperiod=14))
            
            # ROC - Rate of Change
            indicators['roc'] = self._safe_last(talib.ROC(close, timeperiod=10))
            
            # ========== VOLATILITY INDICATORS ==========
            
            # Bollinger Bands
            bb_upper, bb_middle, bb_lower = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2)
            indicators['bb_upper'] = self._safe_last(bb_upper)
            indicators['bb_middle'] = self._safe_last(bb_middle)
            indicators['bb_lower'] = self._safe_last(bb_lower)
            indicators['bb_width'] = (indicators['bb_upper'] - indicators['bb_lower']) / indicators['bb_middle'] if indicators['bb_middle'] else 0
            
            # ATR - Average True Range
            atr_array = talib.ATR(high, low, close, timeperiod=14)
            indicators['atr'] = self._safe_last(atr_array)
            # ATR% - ATR as percentage of price (normalized for comparison)
            indicators['atr_pct'] = (indicators['atr'] / close[-1] * 100) if indicators['atr'] and close[-1] > 0 else 0
            
            # === TIGHTNESS INDICATORS (for consolidation detection) ===
            
            # BB Width % - Normalized BB width as percentage
            if indicators['bb_middle'] and indicators['bb_middle'] > 0:
                indicators['bb_width_pct'] = (indicators['bb_upper'] - indicators['bb_lower']) / indicators['bb_middle'] * 100
            else:
                indicators['bb_width_pct'] = 0
            
            # ATR Ratio vs 20-day average - detect volatility contraction
            if len(atr_array) >= 20:
                atr_20_avg = np.nanmean(atr_array[-20:])
                if atr_20_avg > 0:
                    indicators['atr_ratio_20'] = float(indicators['atr'] / atr_20_avg)
                else:
                    indicators['atr_ratio_20'] = 1.0
            else:
                indicators['atr_ratio_20'] = 1.0
            
            # ========== VOLUME INDICATORS ==========
            
            # OBV - On Balance Volume
            obv = talib.OBV(close, volume)
            indicators['obv'] = self._safe_last(obv)
            indicators['obv_sma'] = self._safe_last(talib.SMA(obv, timeperiod=20))
            
            # OBV Slope (20-period rate of change, normalized by avg volume)
            # Positive = accumulation (Stage 1), Negative = distribution (Stage 3)
            if len(obv) > 20 and not np.isnan(obv[-20]):
                obv_change = obv[-1] - obv[-20]
                avg_vol = np.mean(volume[-20:])
                indicators['obv_slope'] = float(obv_change / avg_vol) if avg_vol > 0 else 0
            else:
                indicators['obv_slope'] = 0
            
            # Volume SMA
            indicators['volume_sma'] = self._safe_last(talib.SMA(volume, timeperiod=20))
            indicators['volume_ratio'] = volume[-1] / indicators['volume_sma'] if indicators['volume_sma'] else 0
            
            # Volume Ratio Previous (for Volume Exhaustion detection)
            if len(volume) >= 2 and indicators['volume_sma'] and indicators['volume_sma'] > 0:
                indicators['volume_ratio_prev'] = volume[-2] / indicators['volume_sma']
            else:
                indicators['volume_ratio_prev'] = 1.0
            
            # Volume Ratio 3-Day Average (for Dry-Up detection during pullback)
            if len(volume) >= 3 and indicators['volume_sma'] and indicators['volume_sma'] > 0:
                recent_3d_avg = np.mean(volume[-3:])
                indicators['volume_ratio_3d_avg'] = float(recent_3d_avg / indicators['volume_sma'])
            else:
                indicators['volume_ratio_3d_avg'] = 1.0
            
            # ========== 52-WEEK PRICE POSITION (for Stage Analysis) ==========
            # 0 = at 52w low (basing territory), 100 = at 52w high (topping territory)
            if len(close) >= 252:
                high_52w = np.max(high[-252:])
                low_52w = np.min(low[-252:])
                if high_52w > low_52w:
                    indicators['price_position_52w'] = float((close[-1] - low_52w) / (high_52w - low_52w) * 100)
                else:
                    indicators['price_position_52w'] = 50.0
            elif len(close) >= 120:
                # Fallback: use available data range
                high_range = np.max(high)
                low_range = np.min(low)
                if high_range > low_range:
                    indicators['price_position_52w'] = float((close[-1] - low_range) / (high_range - low_range) * 100)
                else:
                    indicators['price_position_52w'] = 50.0
            else:
                indicators['price_position_52w'] = 50.0  # neutral default
            
            # ========== VWAP ==========
            vwap_data = self._calculate_vwap(high, low, close, volume)
            indicators.update(vwap_data)
            
            # ========== ICHIMOKU ==========
            ichimoku = self._calculate_ichimoku(high, low, close)
            indicators.update(ichimoku)
            
            # ========== MA CURVATURE (Độ cong MA) ==========
            ma_curve = self._calculate_ma_curvature(close)
            indicators.update(ma_curve)
            
            # ========== RSI DIVERGENCE ==========
            rsi_array = talib.RSI(close, timeperiod=14)
            divergence_type, divergence_confidence = self._detect_rsi_divergence(close, rsi_array)
            indicators['rsi_divergence'] = divergence_type
            indicators['divergence_confidence'] = divergence_confidence
            
            # ========== SPREAD ANALYSIS (Biên độ giá) ==========
            spread_data = self._calculate_spread_analysis(high, low, close)
            indicators.update(spread_data)
            
            # ========== MA CROSSOVER DETECTION ==========
            ma_crossover = self._detect_ma_crossover(close)
            indicators.update(ma_crossover)
            
            # ========== MACD CROSSOVER ==========
            macd_cross_type, macd_cross_bars = self._detect_macd_crossover(macd, macd_signal)
            indicators['macd_cross'] = macd_cross_type
            indicators['macd_cross_bars_ago'] = macd_cross_bars
            
            # ========== SUPPORT/RESISTANCE PROXIMITY ==========
            sr_proximity = self._calculate_sr_proximity(high, low, close)
            indicators.update(sr_proximity)
            
            # ========== SIGNALS & TRENDS ==========
            indicators['trend'] = self._determine_trend(df, indicators)
            indicators['momentum'] = self._determine_momentum(indicators)
            
            self.logger.debug(f"Đã tính toán {len(indicators)} chỉ báo")
            
        except Exception as e:
            self.logger.error(f"Lỗi tính chỉ báo: {str(e)}")
        
        return indicators
    
    def _safe_last(self, arr) -> Optional[float]:
        """Lấy giá trị cuối cùng an toàn"""
        if arr is None or len(arr) == 0:
            return None
        val = arr[-1]
        if np.isnan(val) or np.isinf(val):
            return None
        return float(val)
    
    def _calculate_ichimoku(self, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> Dict:
        """
        Tính toán Ichimoku Cloud theo tiêu chuẩn
        
        Các thành phần:
        - Tenkan-sen (Conversion Line): (9-period high + 9-period low) / 2
        - Kijun-sen (Base Line): (26-period high + 26-period low) / 2
        - Senkou Span A: (Tenkan + Kijun) / 2, dịch về phía trước 26 phiên
        - Senkou Span B: (52-period high + 52-period low) / 2, dịch về phía trước 26 phiên
        - Chikou Span: Giá đóng cửa, dịch về phía sau 26 phiên
        
        Lưu ý về shift:
        - Senkou A/B được tính tại thời điểm hiện tại và vẽ về phía trước 26 phiên.
          Để so sánh với giá hiện tại (xác định vị trí trong mây), ta cần lấy giá trị
          Senkou A/B đã được tính từ 26 phiên trước.
        - Chikou Span là giá hiện tại được vẽ về phía sau 26 phiên. Để phân tích,
          ta cần so sánh Chikou với giá của 26 phiên trước.
        """
        result = {}
        
        try:
            n = len(close)
            displacement = 26  # Khoảng dịch chuyển chuẩn của Ichimoku
            
            # Tenkan-sen (Conversion Line): 9-period high + low / 2
            period9_high = talib.MAX(high, timeperiod=9)
            period9_low = talib.MIN(low, timeperiod=9)
            tenkan = (period9_high + period9_low) / 2
            result['ichimoku_tenkan'] = self._safe_last(tenkan)
            
            # Kijun-sen (Base Line): 26-period high + low / 2
            period26_high = talib.MAX(high, timeperiod=26)
            period26_low = talib.MIN(low, timeperiod=26)
            kijun = (period26_high + period26_low) / 2
            result['ichimoku_kijun'] = self._safe_last(kijun)
            
            # Senkou Span A (Leading Span A): (Tenkan + Kijun) / 2
            # Giá trị hiện tại (chưa shift) - dùng để vẽ về phía trước
            senkou_a = (tenkan + kijun) / 2
            result['ichimoku_senkou_a'] = self._safe_last(senkou_a)
            
            # Senkou Span A tại vị trí hiện tại của giá (đã shift từ 26 phiên trước)
            # Đây là giá trị Senkou A mà giá hiện tại đang tương tác
            # Lấy giá trị tại index -displacement (tức là 26 phiên trước tính từ cuối)
            if n > displacement:
                idx = -displacement
                result['ichimoku_senkou_a_current'] = float(senkou_a[idx]) if not np.isnan(senkou_a[idx]) else None
            else:
                result['ichimoku_senkou_a_current'] = None
            
            # Senkou Span B (Leading Span B): 52-period high + low / 2
            period52_high = talib.MAX(high, timeperiod=52)
            period52_low = talib.MIN(low, timeperiod=52)
            senkou_b = (period52_high + period52_low) / 2
            result['ichimoku_senkou_b'] = self._safe_last(senkou_b)
            
            # Senkou Span B tại vị trí hiện tại của giá (đã shift từ 26 phiên trước)
            if n > displacement:
                idx = -displacement
                result['ichimoku_senkou_b_current'] = float(senkou_b[idx]) if not np.isnan(senkou_b[idx]) else None
            else:
                result['ichimoku_senkou_b_current'] = None
            
            # Chikou Span (Lagging Span): Giá đóng cửa hiện tại
            # Khi vẽ, giá này được đặt tại vị trí 26 phiên trước
            # Để phân tích: so sánh giá đóng cửa hiện tại với giá 26 phiên trước
            result['ichimoku_chikou'] = float(close[-1]) if n > 0 else None
            
            # Giá đóng cửa 26 phiên trước - dùng để so sánh với Chikou
            if n > displacement:
                result['ichimoku_chikou_compare'] = float(close[-displacement]) if not np.isnan(close[-displacement]) else None
            else:
                result['ichimoku_chikou_compare'] = None
            
            # ========== PHÂN TÍCH VỊ TRÍ TRONG MÂY ==========
            current_close = close[-1] if n > 0 else None
            
            # Xác định vùng mây tại thời điểm hiện tại
            cloud_top = result.get('ichimoku_senkou_a_current')
            cloud_bottom = result.get('ichimoku_senkou_b_current')
            
            if cloud_top is not None and cloud_bottom is not None:
                # Đảm bảo cloud_top luôn lớn hơn cloud_bottom
                if cloud_top < cloud_bottom:
                    cloud_top, cloud_bottom = cloud_bottom, cloud_top
                
                result['ichimoku_cloud_top'] = cloud_top
                result['ichimoku_cloud_bottom'] = cloud_bottom
                result['ichimoku_cloud_thickness'] = cloud_top - cloud_bottom
                
                # Vị trí giá so với mây
                if current_close is not None:
                    if current_close > cloud_top:
                        result['ichimoku_price_vs_cloud'] = 'ABOVE'  # Bullish
                    elif current_close < cloud_bottom:
                        result['ichimoku_price_vs_cloud'] = 'BELOW'  # Bearish
                    else:
                        result['ichimoku_price_vs_cloud'] = 'INSIDE'  # Neutral/Consolidation
            
            # Tenkan-Kijun Cross Signal
            tenkan_val = result.get('ichimoku_tenkan')
            kijun_val = result.get('ichimoku_kijun')
            if tenkan_val is not None and kijun_val is not None:
                if tenkan_val > kijun_val:
                    result['ichimoku_tk_cross'] = 'BULLISH'  # Tenkan above Kijun
                elif tenkan_val < kijun_val:
                    result['ichimoku_tk_cross'] = 'BEARISH'  # Tenkan below Kijun
                else:
                    result['ichimoku_tk_cross'] = 'NEUTRAL'
            
            # Chikou Span Signal (so sánh giá hiện tại với giá 26 phiên trước)
            chikou_compare = result.get('ichimoku_chikou_compare')
            if current_close is not None and chikou_compare is not None:
                if current_close > chikou_compare:
                    result['ichimoku_chikou_signal'] = 'BULLISH'  # Giá hiện tại cao hơn 26 phiên trước
                elif current_close < chikou_compare:
                    result['ichimoku_chikou_signal'] = 'BEARISH'  # Giá hiện tại thấp hơn 26 phiên trước
                else:
                    result['ichimoku_chikou_signal'] = 'NEUTRAL'
            
        except Exception as e:
            self.logger.debug(f"Lỗi tính Ichimoku: {e}")
        
        return result
    
    def _calculate_ma_curvature(self, close: np.ndarray) -> Dict:
        """
        Tính độ cong của Moving Average
        Dùng để xác định xu hướng đang tăng tốc hay chậm lại
        """
        result = {}
        
        try:
            ema_20 = talib.EMA(close, timeperiod=20)
            ema_50 = talib.EMA(close, timeperiod=50)
            
            # Tính đạo hàm bậc 1 (slope)
            if len(ema_20) > 5:
                ema_20_slope = (ema_20[-1] - ema_20[-5]) / 5
                result['ema_20_slope'] = float(ema_20_slope)
                
                # EMA20 slope as percentage per day (for Mean Reversion Risk)
                # = (change over 5 days in %) / 5
                if ema_20[-5] > 0 and not np.isnan(ema_20[-5]):
                    ema_20_slope_pct = ((ema_20[-1] - ema_20[-5]) / ema_20[-5] * 100) / 5
                    result['ema_20_slope_pct'] = float(ema_20_slope_pct)
                
                # Đạo hàm bậc 2 (curvature/acceleration)
                if len(ema_20) > 10:
                    slope_prev = (ema_20[-6] - ema_20[-10]) / 4
                    ema_20_curve = ema_20_slope - slope_prev
                    result['ema_20_curvature'] = float(ema_20_curve)
            
            if len(ema_50) > 5:
                ema_50_slope = (ema_50[-1] - ema_50[-5]) / 5
                result['ema_50_slope'] = float(ema_50_slope)
            
        except Exception as e:
            self.logger.debug(f"Lỗi tính MA curvature: {e}")
        
        return result
    
    def _calculate_vwap(self, high: np.ndarray, low: np.ndarray, 
                        close: np.ndarray, volume: np.ndarray, period: int = 20) -> Dict:
        """
        Tính Rolling Volume Weighted Average Price
        
        Rolling VWAP phù hợp hơn cho daily data so với cumulative VWAP:
        - Cumulative VWAP: Dùng cho intraday, reset mỗi ngày
        - Rolling VWAP: Dùng cho daily charts, tính trung bình N phiên gần nhất
        
        VWAP = SMA(Typical Price × Volume, N) / SMA(Volume, N)
        Typical Price = (High + Low + Close) / 3
        """
        result = {}
        
        try:
            typical_price = (high + low + close) / 3
            tp_vol = typical_price * volume
            
            # Rolling VWAP - sử dụng SMA để tính trung bình
            rolling_tp_vol = talib.SMA(tp_vol, timeperiod=period)
            rolling_vol = talib.SMA(volume, timeperiod=period)
            
            # Tránh chia cho 0
            with np.errstate(divide='ignore', invalid='ignore'):
                vwap = np.where(rolling_vol > 0, 
                               rolling_tp_vol / rolling_vol, 
                               np.nan)
            
            result['vwap'] = self._safe_last(vwap)
            
            # VWAP Deviation - % chênh lệch giữa giá và VWAP
            if result['vwap'] and result['vwap'] > 0:
                result['vwap_deviation'] = (close[-1] - result['vwap']) / result['vwap'] * 100
            else:
                result['vwap_deviation'] = 0
                
        except Exception as e:
            self.logger.debug(f"Lỗi tính VWAP: {e}")
            result['vwap'] = None
            result['vwap_deviation'] = 0
        
        return result
    
    def _detect_rsi_divergence(self, close: np.ndarray, rsi: np.ndarray, 
                               lookback: int = 20) -> tuple:
        """
        Phát hiện phân kỳ RSI nâng cao với peak detection
        
        Sử dụng thuật toán tìm local extrema (đỉnh/đáy cục bộ)
        - Bullish Divergence: Giá tạo đáy thấp hơn, RSI tạo đáy cao hơn
        - Bearish Divergence: Giá tạo đỉnh cao hơn, RSI tạo đỉnh thấp hơn
        
        Args:
            close: Mảng giá đóng cửa
            rsi: Mảng RSI
            lookback: Số phiên để tìm kiếm (mặc định 20)
            
        Returns:
            Tuple (divergence_type, confidence)
            - divergence_type: 'BULLISH_DIVERGENCE', 'BEARISH_DIVERGENCE', hoặc None
            - confidence: float 0.0-1.0 dựa trên mức chênh lệch RSI giữa 2 pivots
        """
        min_points = lookback * 2 + 10  # Cần đủ dữ liệu
        if len(close) < min_points or len(rsi) < min_points:
            return None, 0.0
        
        try:
            # Chỉ lấy phần cuối để phân tích
            price = close[-min_points:]
            rsi_vals = rsi[-min_points:]
            
            # Loại bỏ NaN từ RSI
            valid_mask = ~np.isnan(rsi_vals)
            if not valid_mask.any():
                return None, 0.0
            
            # Tìm local minima và maxima với order = 3 (so sánh với 3 phiên hai bên)
            # Giảm từ 5 xuống 3 để phát hiện sớm hơn, kết hợp với macd_cross để xác nhận
            order = 3
            
            # Local minima (đáy)
            price_lows = []
            rsi_lows = []
            for i in range(order, len(price) - order):
                if (price[i] <= min(price[i-order:i]) and 
                    price[i] <= min(price[i+1:i+order+1])):
                    if not np.isnan(rsi_vals[i]):
                        price_lows.append((i, price[i], rsi_vals[i]))
            
            # Local maxima (đỉnh)
            price_highs = []
            rsi_highs = []
            for i in range(order, len(price) - order):
                if (price[i] >= max(price[i-order:i]) and 
                    price[i] >= max(price[i+1:i+order+1])):
                    if not np.isnan(rsi_vals[i]):
                        price_highs.append((i, price[i], rsi_vals[i]))
            
            # Kiểm tra Bullish Divergence (cần ít nhất 2 đáy)
            if len(price_lows) >= 2:
                # Lấy 2 đáy gần nhất
                recent = price_lows[-1]
                prev = price_lows[-2]
                
                # Đáy sau thấp hơn đáy trước, nhưng RSI đáy sau cao hơn
                if recent[1] < prev[1] and recent[2] > prev[2]:
                    # Xác nhận: đáy gần nhất phải trong 10 phiên gần đây
                    if recent[0] >= len(price) - 10:
                        # Confidence dựa trên mức chênh lệch RSI giữa 2 đáy
                        # RSI delta 5 → confidence ~0.4, delta 15 → ~0.8, delta 25+ → ~1.0
                        rsi_delta = abs(recent[2] - prev[2])
                        confidence = min(1.0, 0.3 + rsi_delta / 30.0)
                        return "BULLISH_DIVERGENCE", round(confidence, 3)
            
            # Kiểm tra Bearish Divergence (cần ít nhất 2 đỉnh)
            if len(price_highs) >= 2:
                # Lấy 2 đỉnh gần nhất
                recent = price_highs[-1]
                prev = price_highs[-2]
                
                # Đỉnh sau cao hơn đỉnh trước, nhưng RSI đỉnh sau thấp hơn
                if recent[1] > prev[1] and recent[2] < prev[2]:
                    # Xác nhận: đỉnh gần nhất phải trong 10 phiên gần đây
                    if recent[0] >= len(price) - 10:
                        # Confidence dựa trên mức chênh lệch RSI giữa 2 đỉnh
                        rsi_delta = abs(prev[2] - recent[2])
                        confidence = min(1.0, 0.3 + rsi_delta / 30.0)
                        return "BEARISH_DIVERGENCE", round(confidence, 3)
            
        except Exception as e:
            self.logger.debug(f"Lỗi phát hiện RSI divergence: {e}")
        
        return None, 0.0
    
    def _detect_ma_crossover(self, close: np.ndarray) -> Dict:
        """
        Phát hiện Golden Cross / Death Cross gần đây
        - Golden Cross: SMA20 cắt lên SMA50 trong 5 phiên gần nhất
        - Death Cross: SMA20 cắt xuống SMA50 trong 5 phiên gần nhất
        
        Returns:
            Dict với recent_golden_cross, recent_death_cross, cross_days_ago
        """
        result = {}
        
        try:
            sma_20 = talib.SMA(close, timeperiod=20)
            sma_50 = talib.SMA(close, timeperiod=50)
            
            if len(sma_20) < 6 or len(sma_50) < 6:
                return result
            
            # Kiểm tra 5 phiên gần nhất
            for i in range(-5, 0):
                prev_idx = i - 1
                if np.isnan(sma_20[prev_idx]) or np.isnan(sma_50[prev_idx]):
                    continue
                if np.isnan(sma_20[i]) or np.isnan(sma_50[i]):
                    continue
                    
                if sma_20[prev_idx] < sma_50[prev_idx] and sma_20[i] > sma_50[i]:
                    result['recent_golden_cross'] = True
                    result['cross_days_ago'] = abs(i)
                    break
                elif sma_20[prev_idx] > sma_50[prev_idx] and sma_20[i] < sma_50[i]:
                    result['recent_death_cross'] = True
                    result['cross_days_ago'] = abs(i)
                    break
                    
        except Exception as e:
            self.logger.debug(f"Lỗi phát hiện MA crossover: {e}")
        
        return result
    
    def _detect_macd_crossover(self, macd: np.ndarray, signal: np.ndarray) -> tuple:
        """
        Phát hiện MACD cross trong 3 phiên gần nhất
        
        Returns:
            Tuple (cross_type, bars_ago)
            - cross_type: 'BULLISH_CROSS', 'BEARISH_CROSS', hoặc None
            - bars_ago: int, số phiên kể từ khi cross xảy ra (1-3), 0 nếu không có cross
        """
        try:
            if len(macd) < 4 or len(signal) < 4:
                return None, 0
            
            for i in range(-3, 0):
                prev_idx = i - 1
                if np.isnan(macd[prev_idx]) or np.isnan(signal[prev_idx]):
                    continue
                if np.isnan(macd[i]) or np.isnan(signal[i]):
                    continue
                    
                if macd[prev_idx] < signal[prev_idx] and macd[i] > signal[i]:
                    return "BULLISH_CROSS", abs(i)
                elif macd[prev_idx] > signal[prev_idx] and macd[i] < signal[i]:
                    return "BEARISH_CROSS", abs(i)
                    
        except Exception as e:
            self.logger.debug(f"Lỗi phát hiện MACD crossover: {e}")
        
        return None, 0
    
    def _find_swing_points(self, high: np.ndarray, low: np.ndarray, 
                            order: int = 3, lookback: int = 50) -> tuple:
        """
        Tìm swing high/low points trong lookback period
        
        Swing High: Điểm cao nhất so với 'order' phiên trước và sau
        Swing Low: Điểm thấp nhất so với 'order' phiên trước và sau
        
        Args:
            high, low: Mảng giá High/Low
            order: Số phiên để so sánh mỗi bên (mặc định 3)
            lookback: Số phiên để tìm kiếm (mặc định 50)
            
        Returns:
            Tuple (swing_highs, swing_lows) - mỗi item là list[(index, price)]
        """
        swing_highs = []
        swing_lows = []
        
        start = max(0, len(high) - lookback)
        
        for i in range(start + order, len(high) - order):
            # Swing High: cao hơn hoặc bằng tất cả các phiên xung quanh,
            # nhưng chỉ chọn phiên ĐẦU TIÊN trong chuỗi giá bằng nhau (leftmost)
            # để tránh duplicate swing points khi nhiều nến có cùng High (limit-up)
            local_max = max(high[i-order:i+order+1])
            if high[i] == local_max:
                # Chỉ chọn nếu KHÔNG có phiên nào trước đó (trong window) có cùng giá
                is_first_at_level = all(high[j] < high[i] for j in range(i-order, i))
                if is_first_at_level:
                    swing_highs.append((i, float(high[i])))
            
            # Swing Low: tương tự, chỉ chọn phiên đầu tiên trong chuỗi giá bằng nhau
            local_min = min(low[i-order:i+order+1])
            if low[i] == local_min:
                is_first_at_level = all(low[j] > low[i] for j in range(i-order, i))
                if is_first_at_level:
                    swing_lows.append((i, float(low[i])))
        
        return swing_highs, swing_lows
    
    def _calculate_sr_proximity(self, high: np.ndarray, low: np.ndarray, 
                                 close: np.ndarray, lookback: int = 50) -> Dict:
        """
        Tính khoảng cách đến support/resistance gần nhất
        
        Sử dụng swing points thực sự thay vì đơn giản MAX/MIN
        để xác định S/R levels chính xác hơn
        
        Args:
            high, low, close: Dữ liệu OHLC
            lookback: Số phiên để tìm swing high/low
            
        Returns:
            Dict với distance_to_resistance, distance_to_support, risk_reward_ratio
        """
        result = {}
        
        try:
            if len(close) < lookback:
                return result
            
            current_price = close[-1]
            
            # Tìm swing points thực sự
            swing_highs, swing_lows = self._find_swing_points(high, low, order=3, lookback=lookback)
            
            # Xác định resistance: swing high gần nhất TRÊN giá hiện tại
            # Hoặc nếu không có, dùng MAX trong lookback
            resistance_levels = [sh[1] for sh in swing_highs if sh[1] > current_price]
            if resistance_levels:
                nearest_resistance = min(resistance_levels)  # Resistance gần nhất
            else:
                nearest_resistance = np.max(high[-lookback:])  # Fallback
            
            # Xác định support: swing low gần nhất DƯỚI giá hiện tại
            # Hoặc nếu không có, dùng MIN trong lookback
            support_levels = [sl[1] for sl in swing_lows if sl[1] < current_price]
            if support_levels:
                nearest_support = max(support_levels)  # Support gần nhất
            else:
                nearest_support = np.min(low[-lookback:])  # Fallback
            
            # % khoảng cách đến resistance và support
            if current_price > 0:
                result['distance_to_resistance'] = (nearest_resistance - current_price) / current_price * 100
                result['distance_to_support'] = (current_price - nearest_support) / current_price * 100
                
                # Lưu thêm các S/R levels
                result['nearest_resistance'] = float(nearest_resistance)
                result['nearest_support'] = float(nearest_support)
                
                # Risk/Reward ratio (upside / downside)
                downside = max(result['distance_to_support'], 0.1)  # Tránh chia cho 0
                if result['distance_to_resistance'] > 0:
                    result['risk_reward_ratio'] = result['distance_to_resistance'] / downside
                else:
                    result['risk_reward_ratio'] = 0
                    
        except Exception as e:
            self.logger.debug(f"Lỗi tính S/R proximity: {e}")
        
        return result
    
    def _calculate_spread_analysis(self, high: np.ndarray, low: np.ndarray, 
                                    close: np.ndarray, lookback: int = 20) -> Dict:
        """
        Phân tích Biên độ giá (Spread) theo phương pháp Wyckoff
        
        Spread = High - Low của mỗi phiên
        So sánh Spread hiện tại với trung bình 20 phiên để phát hiện:
        - Volume cao + Spread nhỏ ở vùng đỉnh = Absorption (hấp thụ bán)
        - Volume cao + Spread nhỏ ở vùng đáy = Accumulation (tích lũy mua)
        - Volume cao + Spread lớn = Momentum mạnh (có thể breakout hoặc breakdown)
        
        Args:
            high, low, close: Dữ liệu OHLC
            lookback: Số phiên để tính trung bình (mặc định 20)
            
        Returns:
            Dict với spread_ratio, current_spread_pct, avg_spread_pct
        """
        result = {}
        
        try:
            if len(high) < lookback or len(low) < lookback:
                return result
            
            # Tính spread của mỗi phiên
            spreads = high - low
            
            # Spread phiên hiện tại
            current_spread = spreads[-1]
            
            # Spread trung bình 20 phiên
            avg_spread = np.mean(spreads[-lookback:])
            
            # Spread ratio: so sánh phiên hiện tại với trung bình
            # < 0.5: Spread nhỏ bất thường (doji, spinning top)
            # 0.5-1.5: Bình thường
            # > 2.0: Spread lớn bất thường (volatile day)
            if avg_spread > 0:
                result['spread_ratio'] = float(current_spread / avg_spread)
            else:
                result['spread_ratio'] = 1.0
            
            # Spread hiện tại tính theo % giá đóng cửa
            if close[-1] > 0:
                result['current_spread_pct'] = float((current_spread / close[-1]) * 100)
            else:
                result['current_spread_pct'] = 0
            
            # Spread trung bình tính theo % giá
            if close[-1] > 0:
                result['avg_spread_pct'] = float((avg_spread / close[-1]) * 100)
            else:
                result['avg_spread_pct'] = 0
                
        except Exception as e:
            self.logger.debug(f"Lỗi tính Spread analysis: {e}")
        
        return result
    
    def calculate_relative_strength(self, stock_close: np.ndarray, 
                                     index_close: np.ndarray, period: int = 20) -> Dict:
        """
        Tính Relative Strength so với index (VNINDEX)
        
        RS = Stock % Change - Index % Change
        - Positive: Stock outperform market
        - Negative: Stock underperform market
        
        Args:
            stock_close: Mảng giá đóng cửa của cổ phiếu
            index_close: Mảng giá đóng cửa của index (VNINDEX)
            period: Số phiên để tính % change (mặc định 20)
            
        Returns:
            Dict với relative_strength, stock_performance, index_performance
        """
        result = {}
        
        try:
            if len(stock_close) < period or len(index_close) < period:
                return result
            
            # Tính % change trong period phiên
            stock_pct = (stock_close[-1] / stock_close[-period] - 1) * 100
            index_pct = (index_close[-1] / index_close[-period] - 1) * 100
            
            result['relative_strength'] = round(float(stock_pct - index_pct), 2)
            result['stock_performance'] = round(float(stock_pct), 2)
            result['index_performance'] = round(float(index_pct), 2)
            
        except Exception as e:
            self.logger.debug(f"Lỗi tính Relative Strength: {e}")
        
        return result
    
    def _determine_trend(self, df: pd.DataFrame, indicators: Dict) -> str:
        """
        Xác định xu hướng hiện tại dựa trên vị trí giá so với các MA
        Xử lý an toàn trường hợp MA = None
        """
        close = df['Close'].iloc[-1]
        
        sma_20 = indicators.get('sma_20')
        sma_50 = indicators.get('sma_50')
        sma_200 = indicators.get('sma_200')
        
        # Đếm số MA mà giá đang ở trên
        above_count = 0
        total_count = 0
        
        for sma in [sma_20, sma_50, sma_200]:
            if sma is not None:
                total_count += 1
                if close > sma:
                    above_count += 1
        
        # Quyết định trend dựa trên tỷ lệ
        if total_count == 0:
            return "UNKNOWN"
        
        ratio = above_count / total_count
        if ratio >= 1.0:
            return "STRONG_UPTREND"
        elif ratio >= 0.67:
            return "UPTREND"
        elif ratio <= 0.0:
            return "STRONG_DOWNTREND"
        elif ratio <= 0.33:
            return "DOWNTREND"
        else:
            return "SIDEWAYS"
    
    def _determine_momentum(self, indicators: Dict) -> str:
        """Xác định động lượng"""
        rsi = indicators.get('rsi', 50)
        macd_hist = indicators.get('macd_histogram', 0)
        
        if rsi is None:
            rsi = 50
        if macd_hist is None:
            macd_hist = 0
        
        if rsi > 70 and macd_hist > 0:
            return "OVERBOUGHT"
        elif rsi < 30 and macd_hist < 0:
            return "OVERSOLD"
        elif rsi > 50 and macd_hist > 0:
            return "BULLISH"
        elif rsi < 50 and macd_hist < 0:
            return "BEARISH"
        else:
            return "NEUTRAL"
    
    def indicators_to_json(self, indicators: Dict) -> str:
        """Chuyển đổi indicators thành JSON để gửi cho Gemini"""
        # Xử lý các giá trị đặc biệt
        clean_indicators = {}
        for key, value in indicators.items():
            if value is None:
                clean_indicators[key] = None
            elif isinstance(value, (float, np.floating)):
                if np.isnan(value) or np.isinf(value):
                    clean_indicators[key] = None
                else:
                    clean_indicators[key] = round(float(value), 4)
            elif isinstance(value, (int, np.integer)):
                clean_indicators[key] = int(value)
            else:
                clean_indicators[key] = value
        
        return json.dumps(clean_indicators, ensure_ascii=False, indent=2)


# Singleton instance (thread-safe)
_indicators: Optional[TechnicalIndicators] = None
_indicators_lock = threading.Lock()

def get_indicators() -> TechnicalIndicators:
    """Lấy instance singleton của TechnicalIndicators (thread-safe)"""
    global _indicators
    if _indicators is None:
        with _indicators_lock:
            if _indicators is None:
                _indicators = TechnicalIndicators()
    return _indicators
