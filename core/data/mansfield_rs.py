#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mansfield RS Module - Relative Strength theo phong cách Mansfield

Mansfield Relative Strength:
- So sánh tỷ số Stock/Index với trung bình 52 tuần của chính tỷ số đó
- Dương: Stock đang outperform index (mạnh hơn trung bình)
- Âm: Stock đang underperform index (yếu hơn trung bình)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional

from utils.logger import LoggerMixin


class MansfieldRSCalculator(LoggerMixin):
    """
    Calculator cho Mansfield Relative Strength
    
    Formula:
    Mansfield RS = ((Stock_Close / Index_Close) / SMA_52w(Stock/Index) - 1) * 100
    
    Interpretation:
    - > 0%: Stock outperforming its 52-week average relative to index
    - < 0%: Stock underperforming its 52-week average relative to index
    """
    
    def __init__(self, ma_period: int = 52 * 5):
        """
        Args:
            ma_period: Số ngày cho MA (mặc định 52 tuần * 5 ngày = 260 ngày giao dịch)
        """
        self.ma_period = ma_period
        self.logger.info(f"MansfieldRSCalculator đã khởi tạo với MA period = {ma_period}")
    
    def calculate_mansfield_rs(
        self, 
        price_cache: Dict[str, pd.DataFrame], 
        index_df: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Tính Mansfield RS cho universe
        
        Args:
            price_cache: Dict mapping symbol -> DataFrame với OHLCV
            index_df: DataFrame của VNINDEX
            
        Returns:
            Dict[symbol, percentage]
        """
        if not price_cache or index_df is None or len(index_df) < 20:
            return {}
        
        # Lấy index close prices, align bằng date index
        index_close = index_df['Close'].astype(float)
        
        results = {}
        
        for symbol, df in price_cache.items():
            if df is None or len(df) < 50:
                continue
            
            rs_value = self._calculate_single_mansfield_rs(df, index_close)
            if rs_value is not None:
                results[symbol] = round(rs_value, 2)
        
        return results
    
    def _calculate_single_mansfield_rs(
        self, 
        stock_df: pd.DataFrame, 
        index_close: pd.Series
    ) -> Optional[float]:
        """
        Tính Mansfield RS cho một cổ phiếu
        
        Args:
            stock_df: DataFrame của stock
            index_close: Series close prices của index
        """
        try:
            stock_close = stock_df['Close'].astype(float)
            
            # Align data theo date index
            common_dates = stock_close.index.intersection(index_close.index)
            
            if len(common_dates) < 50:
                return None
            
            # Lấy aligned data
            stock_aligned = stock_close.loc[common_dates].values
            index_aligned = index_close.loc[common_dates].values
            
            # Tính RS ratio = Stock / Index
            # Tránh chia cho 0
            valid_mask = index_aligned > 0
            if not np.any(valid_mask):
                return None
            
            rs_ratio = np.zeros_like(stock_aligned, dtype=float)
            rs_ratio[valid_mask] = stock_aligned[valid_mask] / index_aligned[valid_mask]
            
            n = len(rs_ratio)
            
            # Tính SMA của RS ratio (52 tuần ~ 260 ngày, hoặc ít hơn nếu không đủ data)
            actual_period = min(self.ma_period, n - 1)
            
            if actual_period < 20:
                return None
            
            # SMA của RS ratio
            sma_rs = np.mean(rs_ratio[-actual_period:])
            
            if sma_rs <= 0:
                return None
            
            # Current RS ratio
            current_rs = rs_ratio[-1]
            
            # Mansfield RS = (current / SMA - 1) * 100
            mansfield_rs = (current_rs / sma_rs - 1) * 100
            
            return mansfield_rs
            
        except Exception as e:
            self.logger.debug(f"Lỗi tính Mansfield RS: {e}")
            return None
    
    def _calculate_mansfield_rs_series(
        self, 
        stock_df: pd.DataFrame, 
        index_close: pd.Series,
        lookback: int = 20
    ) -> Optional[np.ndarray]:
        """
        Tính Mansfield RS series cho N ngày gần nhất (để tính slope)
        
        Args:
            stock_df: DataFrame của stock
            index_close: Series close prices của index
            lookback: Số ngày để tính series
            
        Returns:
            Array of Mansfield RS values hoặc None
        """
        try:
            stock_close = stock_df['Close'].astype(float)
            common_dates = stock_close.index.intersection(index_close.index)
            
            if len(common_dates) < self.ma_period + lookback:
                return None
            
            stock_aligned = stock_close.loc[common_dates].values
            index_aligned = index_close.loc[common_dates].values
            
            valid_mask = index_aligned > 0
            if not np.any(valid_mask):
                return None
            
            rs_ratio = np.zeros_like(stock_aligned, dtype=float)
            rs_ratio[valid_mask] = stock_aligned[valid_mask] / index_aligned[valid_mask]
            
            n = len(rs_ratio)
            mansfield_series = []
            
            # Tính Mansfield RS cho mỗi ngày trong lookback period
            for i in range(lookback):
                end_idx = n - lookback + i + 1
                if end_idx < self.ma_period:
                    continue
                    
                # SMA tại thời điểm đó
                sma_rs = np.mean(rs_ratio[end_idx - self.ma_period:end_idx])
                if sma_rs <= 0:
                    continue
                    
                current_rs = rs_ratio[end_idx - 1]
                mansfield_rs = (current_rs / sma_rs - 1) * 100
                mansfield_series.append(mansfield_rs)
            
            if len(mansfield_series) < 5:  # Cần ít nhất 5 điểm để tính slope
                return None
                
            return np.array(mansfield_series)
            
        except Exception as e:
            self.logger.debug(f"Lỗi tính Mansfield RS series: {e}")
            return None
    
    def _calculate_slope(self, series: np.ndarray) -> float:
        """
        Tính slope bằng linear regression
        
        Args:
            series: Array of values
            
        Returns:
            Slope (% per week, normalized)
        """
        n = len(series)
        x = np.arange(n)
        
        # Linear regression: y = mx + b
        # m = (n*sum(xy) - sum(x)*sum(y)) / (n*sum(x^2) - (sum(x))^2)
        sum_x = np.sum(x)
        sum_y = np.sum(series)
        sum_xy = np.sum(x * series)
        sum_x2 = np.sum(x * x)
        
        denominator = n * sum_x2 - sum_x * sum_x
        if denominator == 0:
            return 0.0
            
        slope_per_day = (n * sum_xy - sum_x * sum_y) / denominator
        
        # Normalize to % per week (5 trading days)
        slope_per_week = slope_per_day * 5
        
        return round(slope_per_week, 3)
    
    def calculate_mansfield_rs_with_slope(
        self, 
        price_cache: Dict[str, pd.DataFrame], 
        index_df: pd.DataFrame,
        slope_period: int = 20
    ) -> Dict[str, tuple]:
        """
        Tính Mansfield RS và Slope cho universe
        
        Args:
            price_cache: Dict mapping symbol -> DataFrame với OHLCV
            index_df: DataFrame của VNINDEX
            slope_period: Số ngày để tính slope (default 20 ~ 1 tháng)
            
        Returns:
            Dict[symbol, (mansfield_rs, slope)]
        """
        if not price_cache or index_df is None or len(index_df) < 20:
            return {}
        
        index_close = index_df['Close'].astype(float)
        results = {}
        
        for symbol, df in price_cache.items():
            if df is None or len(df) < 50:
                continue
            
            # Tính Mansfield RS hiện tại
            rs_value = self._calculate_single_mansfield_rs(df, index_close)
            if rs_value is None:
                continue
            
            # Tính slope từ series
            rs_series = self._calculate_mansfield_rs_series(df, index_close, slope_period)
            if rs_series is not None:
                slope = self._calculate_slope(rs_series)
            else:
                slope = 0.0
            
            results[symbol] = (round(rs_value, 2), slope)
        
        return results


# Singleton instance
_mansfield_calc: Optional[MansfieldRSCalculator] = None


def get_mansfield_calculator() -> MansfieldRSCalculator:
    """Lấy instance singleton của MansfieldRSCalculator"""
    global _mansfield_calc
    if _mansfield_calc is None:
        _mansfield_calc = MansfieldRSCalculator()
    return _mansfield_calc


def calculate_mansfield_rs(
    price_cache: Dict[str, pd.DataFrame], 
    index_df: pd.DataFrame
) -> Dict[str, float]:
    """
    Convenience function để tính Mansfield RS
    
    Args:
        price_cache: Dict mapping symbol -> DataFrame
        index_df: DataFrame của VNINDEX
        
    Returns:
        Dict[symbol, percentage]
    """
    calc = get_mansfield_calculator()
    return calc.calculate_mansfield_rs(price_cache, index_df)


def calculate_mansfield_rs_with_slope(
    price_cache: Dict[str, pd.DataFrame], 
    index_df: pd.DataFrame,
    slope_period: int = 20
) -> Dict[str, tuple]:
    """
    Tính Mansfield RS và Slope cho universe
    
    Args:
        price_cache: Dict mapping symbol -> DataFrame
        index_df: DataFrame của VNINDEX
        slope_period: Số ngày để tính slope (default 20)
        
    Returns:
        Dict[symbol, (mansfield_rs, slope)]
    """
    calc = get_mansfield_calculator()
    return calc.calculate_mansfield_rs_with_slope(price_cache, index_df, slope_period)

