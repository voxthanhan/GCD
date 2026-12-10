#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart Money Analyzer Module - Phân tích Dòng tiền thông minh

Tính toán:
- CLV (Close Location Value): Vị trí giá đóng cửa trong phạm vi High-Low
  + Hỗ trợ Gap-Adjusted CLV sử dụng True Range khi có Gap lớn
  + True High = max(High, Prev Close), True Low = min(Low, Prev Close)
- MFS (Money Flow Score): CLV × Volume với EMA smoothing
- Industry Flow: Weighted average MFS theo Price×Volume
"""

import threading
import numpy as np
import pandas as pd
import talib
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from utils.logger import LoggerMixin


@dataclass
class IndustryFlowResult:
    """Kết quả phân tích dòng tiền ngành"""
    sector: str
    net_mf: float           # Normalized -100 to +100
    volume_surge: float     # Sector Vol / Avg 20
    price_roc_5d: float     # Rate of Change 5 phiên (%)
    flow_5d_trend: float    # Slope của MF 5 ngày
    signal: str             # 'STRONG_INFLOW', 'INFLOW', 'OUTFLOW', 'STRONG_OUTFLOW', 'NEUTRAL'


class SmartMoneyAnalyzer(LoggerMixin):
    """
    Phân tích Dòng tiền thông minh (Smart Money Flow)
    
    Công thức:
    1. CLV = ((Close - Low) - (High - Close)) / (High - Low)
       Range: [-1, +1]
       +1 = đóng cửa ở mức cao nhất (bullish)
       -1 = đóng cửa ở mức thấp nhất (bearish)
       
    2. MFS = CLV × Volume
       Positive = Tiền vào, Negative = Tiền ra
       
    3. Smooth MFS với EMA để giảm nhiễu
    """
    
    def __init__(self):
        self.logger.info("SmartMoneyAnalyzer đã khởi tạo")
    
    def calculate_clv(self, high: np.ndarray, low: np.ndarray, 
                      close: np.ndarray, 
                      prev_close: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Tính Close Location Value với hỗ trợ Gap-Adjusted (True Range)
        
        Vấn đề Gap: Khi cổ phiếu Gap up mạnh (vd: từ 10 lên 12), nếu Close
        nằm ở nửa dưới của range ngày hôm nay, CLV truyền thống sẽ âm,
        báo "dòng tiền ra" trong khi thực tế giá tăng mạnh.
        
        Giải pháp: Sử dụng True Range khi có prev_close:
        - True High = max(High, Prev Close)
        - True Low = min(Low, Prev Close)  
        - True Range bao gồm cả khoảng Gap
        
        Args:
            high, low, close: Mảng OHLC
            prev_close: Mảng Close ngày hôm trước (optional)
                        Nếu có, sử dụng Gap-Adjusted CLV
            
        Returns:
            Mảng CLV [-1, +1]
        """
        if prev_close is not None:
            # Gap-Adjusted CLV sử dụng True Range
            # True High = max(High, Prev Close)
            # True Low = min(Low, Prev Close)
            true_high = np.maximum(high, prev_close)
            true_low = np.minimum(low, prev_close)
            true_range = true_high - true_low
            true_range = np.where(true_range == 0, 1e-10, true_range)
            
            clv = ((close - true_low) - (true_high - close)) / true_range
        else:
            # CLV truyền thống (không có thông tin prev_close)
            price_range = high - low
            price_range = np.where(price_range == 0, 1e-10, price_range)
            
            clv = ((close - low) - (high - close)) / price_range
        
        clv = np.clip(clv, -1, 1)  # Đảm bảo range hợp lệ
        
        return clv
    
    def calculate_mfs(self, high: np.ndarray, low: np.ndarray,
                      close: np.ndarray, volume: np.ndarray,
                      ema_period: int = 3) -> Dict:
        """
        Tính Money Flow Score với EMA smoothing và Gap-Adjusted CLV
        
        Args:
            high, low, close, volume: Mảng OHLCV
            ema_period: Số phiên EMA để smooth (mặc định 3)
            
        Returns:
            Dict với 'clv', 'mfs_raw', 'mfs_smooth'
        """
        result = {}
        
        try:
            # Tạo prev_close array (shift close by 1)
            # Phần tử đầu tiên không có prev_close nên set = close[0]
            prev_close = np.roll(close, 1)
            prev_close[0] = close[0]  # Ngày đầu tiên không có prev
            
            # Gap-Adjusted CLV
            clv = self.calculate_clv(high, low, close, prev_close)
            result['clv'] = float(clv[-1]) if len(clv) > 0 else 0
            
            # MFS raw = CLV × Volume
            mfs_raw = clv * volume
            result['mfs_raw'] = float(mfs_raw[-1]) if len(mfs_raw) > 0 else 0
            
            # MFS smooth với EMA
            mfs_smooth = talib.EMA(mfs_raw, timeperiod=ema_period)
            result['mfs_smooth'] = float(mfs_smooth[-1]) if not np.isnan(mfs_smooth[-1]) else 0
            
            # CLV array cho các tính toán khác
            result['clv_array'] = clv
            result['mfs_array'] = mfs_smooth
            
        except Exception as e:
            self.logger.error(f"Lỗi tính MFS: {e}")
            result['clv'] = 0
            result['mfs_raw'] = 0
            result['mfs_smooth'] = 0
        
        return result
    
    def _calculate_weighted_mfs_for_day(self, sector_data: Dict[str, pd.DataFrame],
                                         day_offset: int = 0) -> float:
        """
        Tính weighted MFS cho một ngày cụ thể
        
        Args:
            sector_data: Dict mapping symbol -> DataFrame
            day_offset: 0 = ngày mới nhất, 1 = ngày trước đó, ...
            
        Returns:
            Weighted MFS cho ngày đó
        """
        weights = []
        mfs_values = []
        
        for symbol, df in sector_data.items():
            if df is None or len(df) <= day_offset:
                continue
            
            # Lấy index ngược từ cuối
            idx = -(day_offset + 1)
            
            high = df['High'].values.astype(float)
            low = df['Low'].values.astype(float)
            close = df['Close'].values.astype(float)
            volume = df['Volume'].values.astype(float)
            
            # Tính CLV và MFS cho ngày này
            if len(high) >= abs(idx):
                h, l, c, v = high[idx], low[idx], close[idx], volume[idx]
                
                # Lấy prev_close cho Gap-Adjusted CLV
                prev_idx = idx - 1  # Ngày trước đó
                if len(close) >= abs(prev_idx):
                    prev_c = close[prev_idx]
                else:
                    prev_c = c  # Fallback nếu không có prev
                
                # Gap-Adjusted CLV sử dụng True Range
                true_high = max(h, prev_c)
                true_low = min(l, prev_c)
                true_range = true_high - true_low
                
                if true_range > 0:
                    clv = ((c - true_low) - (true_high - c)) / true_range
                    clv = np.clip(clv, -1, 1)
                else:
                    clv = 0
                
                # MFS = CLV × Volume
                mfs = clv * v
                
                # Weight = Price × Volume
                weight = c * v if v > 0 else 0
                
                if weight > 0:
                    weights.append(weight)
                    mfs_values.append(mfs)
        
        # Weighted average
        if weights:
            total_weight = sum(weights)
            return sum(w * m for w, m in zip(weights, mfs_values)) / total_weight
        return 0.0
    
    def calculate_industry_flow(self, sector_data: Dict[str, pd.DataFrame],
                                 lookback: int = 20) -> IndustryFlowResult:
        """
        Tính Industry Flow bằng weighted average MFS với Z-Score normalization
        
        Thay vì dùng hằng số 1e6 để scale, sử dụng Z-Score để so sánh
        dòng tiền hiện tại với trung bình lịch sử của chính ngành đó.
        Điều này giúp so sánh công bằng giữa các ngành có quy mô khác nhau.
        
        Args:
            sector_data: Dict mapping symbol -> DataFrame với OHLCV
            lookback: Số phiên để tính Z-Score (mặc định 20)
            
        Returns:
            IndustryFlowResult
        """
        if not sector_data:
            return IndustryFlowResult(
                sector="Unknown",
                net_mf=0, volume_surge=0, price_roc_5d=0,
                flow_5d_trend=0, signal='NEUTRAL'
            )
        
        try:
            # Tính weighted MFS cho từng ngày trong lookback period
            daily_weighted_mfs = []
            min_data_length = min(len(df) for df in sector_data.values() if df is not None)
            actual_lookback = min(lookback, min_data_length - 1)
            
            for day_offset in range(actual_lookback):
                wmfs = self._calculate_weighted_mfs_for_day(sector_data, day_offset)
                daily_weighted_mfs.append(wmfs)
            
            # Reverse để có thứ tự chronological (cũ -> mới)
            daily_weighted_mfs = daily_weighted_mfs[::-1]
            
            # Current MFS với EMA-3 smoothing để giảm nhiễu single-day
            # Thay vì lấy chỉ giá trị ngày cuối (dễ bị spike), dùng EMA-3
            # để có giá trị ổn định hơn nhưng vẫn phản ứng nhanh
            if len(daily_weighted_mfs) >= 3:
                mfs_array = np.array(daily_weighted_mfs)
                ema_mfs = talib.EMA(mfs_array, timeperiod=3)
                current_mfs = float(ema_mfs[-1]) if not np.isnan(ema_mfs[-1]) else daily_weighted_mfs[-1]
            else:
                current_mfs = daily_weighted_mfs[-1] if daily_weighted_mfs else 0
            
            # Z-Score normalization
            if len(daily_weighted_mfs) >= 5:
                mean_mfs = np.mean(daily_weighted_mfs)
                std_mfs = np.std(daily_weighted_mfs)
                
                if std_mfs > 0:
                    z_score = (current_mfs - mean_mfs) / std_mfs
                    # Scale Z-score to -100 to +100 (Z=±3 → ±100)
                    net_mf = np.clip(z_score * 33.33, -100, 100)
                else:
                    # Std = 0 means all values are the same → neutral
                    net_mf = 0
            else:
                # Fallback: Chưa đủ data để tính Z-Score
                # Dùng method cũ nhưng với scale nhỏ hơn
                net_mf = np.clip(current_mfs / 1e6, -100, 100)
            
            # Tính các metrics bổ sung
            total_volume_today = 0
            total_volume_avg = 0
            price_changes = []
            
            for symbol, df in sector_data.items():
                if df is None or len(df) < lookback:
                    continue
                
                close = df['Close'].values.astype(float)
                volume = df['Volume'].values.astype(float)
                
                # Volume surge calculation
                total_volume_today += volume[-1]
                avg_vol_20 = np.mean(volume[-lookback:]) if len(volume) >= lookback else np.mean(volume)
                total_volume_avg += avg_vol_20
                
                # Price change 5 phiên
                if len(close) >= 5:
                    pct_change = (close[-1] / close[-5] - 1) * 100
                    price_changes.append(pct_change)
            
            # Volume surge
            volume_surge = total_volume_today / total_volume_avg if total_volume_avg > 0 else 1.0
            
            # Price ROC 5D
            price_roc_5d = np.mean(price_changes) if price_changes else 0
            
            # Flow 5D trend (actual slope using linear regression)
            if len(daily_weighted_mfs) >= 5:
                # Lấy 5 ngày gần nhất
                recent_mfs = daily_weighted_mfs[-5:]
                x = np.arange(5)
                # Linear regression: y = ax + b, lấy slope a
                slope = np.polyfit(x, recent_mfs, 1)[0]
                # Normalize slope bằng std để có đơn vị tương đối
                std_for_slope = np.std(daily_weighted_mfs) if len(daily_weighted_mfs) > 1 else 1
                flow_5d_trend = slope / (std_for_slope if std_for_slope > 0 else 1)
                # Clip to reasonable range
                flow_5d_trend = np.clip(flow_5d_trend, -10, 10)
            else:
                flow_5d_trend = 0
            
            # Signal
            signal = self._determine_industry_signal(net_mf, volume_surge, price_roc_5d)
            
            return IndustryFlowResult(
                sector="",  # Sẽ được set bởi caller
                net_mf=round(net_mf, 2),
                volume_surge=round(volume_surge, 2),
                price_roc_5d=round(price_roc_5d, 2),
                flow_5d_trend=round(flow_5d_trend, 2),
                signal=signal
            )
            
        except Exception as e:
            self.logger.error(f"Lỗi tính Industry Flow: {e}")
            return IndustryFlowResult(
                sector="", net_mf=0, volume_surge=0,
                price_roc_5d=0, flow_5d_trend=0, signal='NEUTRAL'
            )
    
    def _determine_industry_signal(self, net_mf: float, volume_surge: float,
                                    price_roc: float) -> str:
        """
        Xác định tín hiệu dòng tiền ngành
        
        Logic:
        - Volume Surge > 1.5 AND Price tăng AND MF > 0 → STRONG_INFLOW
        - Volume Surge > 1.5 AND Price giảm AND MF < 0 → STRONG_OUTFLOW
        - MF > 10 → INFLOW
        - MF < -10 → OUTFLOW
        - Else → NEUTRAL
        """
        if volume_surge > 1.5:
            if price_roc > 0 and net_mf > 0:
                return 'STRONG_INFLOW'
            elif price_roc < 0 and net_mf < 0:
                return 'STRONG_OUTFLOW'
        
        if net_mf > 10:
            return 'INFLOW'
        elif net_mf < -10:
            return 'OUTFLOW'
        
        return 'NEUTRAL'
    
    def calculate_effort_vs_result(self, clv: float, 
                                   volume_ratio: float) -> Dict:
        """
        Phân tích Wyckoff Effort vs Result
        
        Nguyên tắc Wyckoff cốt lõi:
        - CLV > 0.8 (giá đóng cửa gần high) + Volume > 2x = breakout với effort mạnh
        - CLV < -0.8 (giá đóng cửa gần low) + Volume > 2x = breakdown với panic selling
        
        Trả về raw signal để pipeline inject vào indicators,
        scoring layer sẽ consume signal này một cách độc lập.
        
        Args:
            clv: Close Location Value [-1, 1]
            volume_ratio: Volume hôm nay / Avg 20
            
        Returns:
            Dict với:
            - 'effort_signal': float [-1, +1] cường độ effort
            - 'effort_type': str loại effort detected
        """
        effort_signal = 0.0
        effort_type = 'NEUTRAL'
        
        if clv > 0.8 and volume_ratio > 2.0:
            # Strong bullish effort: scale theo CLV intensity và volume intensity
            clv_intensity = min(1.0, (clv - 0.8) / 0.2)  # 0→1 cho CLV 0.8→1.0
            vol_intensity = min(1.0, (volume_ratio - 2.0) / 2.0)  # 0→1 cho vol 2x→4x
            effort_signal = 0.5 + 0.5 * clv_intensity * (0.7 + 0.3 * vol_intensity)
            effort_type = 'STRONG_BULLISH_EFFORT'
            
        elif clv < -0.8 and volume_ratio > 2.0:
            # Strong bearish effort (panic selling)
            clv_intensity = min(1.0, (-0.8 - clv) / 0.2)
            vol_intensity = min(1.0, (volume_ratio - 2.0) / 2.0)
            effort_signal = -(0.5 + 0.5 * clv_intensity * (0.7 + 0.3 * vol_intensity))
            effort_type = 'STRONG_BEARISH_EFFORT'
        
        return {
            'effort_signal': round(effort_signal, 4),
            'effort_type': effort_type
        }


# Singleton instance (thread-safe)
_smart_money: Optional[SmartMoneyAnalyzer] = None
_smart_money_lock = threading.Lock()

def get_smart_money_analyzer() -> SmartMoneyAnalyzer:
    """Lấy instance singleton của SmartMoneyAnalyzer (thread-safe)"""
    global _smart_money
    if _smart_money is None:
        with _smart_money_lock:
            if _smart_money is None:
                _smart_money = SmartMoneyAnalyzer()
    return _smart_money
