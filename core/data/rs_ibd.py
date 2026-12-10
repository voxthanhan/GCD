#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RS IBD Module - Xếp hạng sức mạnh tương đối theo phong cách IBD

IBD Relative Strength Rating:
- Đo lường hiệu suất giá của cổ phiếu trong 12 tháng qua
- Trọng số: 40% quý gần nhất, 20% mỗi quý còn lại
- Xếp hạng 1-99 trong universe đang quét
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from scipy import stats

from utils.logger import LoggerMixin


class RSIBDCalculator(LoggerMixin):
    """
    Calculator cho RS IBD ranking
    
    Formula:
    - Q1 (0-63 trading days): 40% weight
    - Q2 (64-126 days): 20% weight
    - Q3 (127-189 days): 20% weight
    - Q4 (190-252 days): 20% weight
    
    Percentile ranking: 1-99 trong universe
    """
    
    def __init__(self):
        self.logger.info("RSIBDCalculator đã khởi tạo")
    
    def calculate_rs_ibd(self, price_cache: Dict[str, pd.DataFrame]) -> Dict[str, int]:
        """
        Tính RS IBD ranking cho universe
        
        Args:
            price_cache: Dict mapping symbol -> DataFrame với OHLCV
            
        Returns:
            Dict[symbol, percentile_rank 1-99]
        """
        if not price_cache:
            return {}
        
        # Tính raw RS score cho mỗi stock
        raw_scores = {}
        
        for symbol, df in price_cache.items():
            if df is None or len(df) < 50:
                continue
            
            score = self._calculate_weighted_performance(df)
            if score is not None:
                raw_scores[symbol] = score
        
        if not raw_scores:
            return {}
        
        # Convert to percentile ranking (1-99)
        return self._percentile_rank(raw_scores)
    
    def _calculate_weighted_performance(self, df: pd.DataFrame) -> Optional[float]:
        """
        Tính weighted performance theo công thức IBD
        
        Weights:
        - Q1 (gần nhất): 40%
        - Q2: 20%
        - Q3: 20%
        - Q4: 20%
        """
        try:
            close = df['Close'].values.astype(float)
            n = len(close)
            
            # Số ngày giao dịch mỗi quý (khoảng 63 ngày)
            q_days = 63
            
            # Quarter definitions: (min_n_for_full, end_idx, start_idx, weight)
            # Only compute quarters with full data; skip missing ones and re-normalize weights.
            # This avoids double-counting via cumulative-return fallback to close[0].
            quarter_defs = [
                (q_days,     -1,          -q_days,     0.40),  # Q1: today → 63d ago
                (2 * q_days, -q_days,     -2 * q_days, 0.20),  # Q2: 63d → 126d ago
                (3 * q_days, -2 * q_days, -3 * q_days, 0.20),  # Q3: 126d → 189d ago
                (4 * q_days, -3 * q_days, -4 * q_days, 0.20),  # Q4: 189d → 252d ago
            ]
            
            changes = []
            weights = []
            
            for min_n, end_idx, start_idx, weight in quarter_defs:
                if n >= min_n:
                    # Full quarter available
                    start_price = close[start_idx]
                    if start_price > 0:
                        changes.append((close[end_idx] / start_price - 1) * 100)
                        weights.append(weight)
                elif min_n == q_days and n >= 2:
                    # Q1 partial: use all available data
                    if close[0] > 0:
                        changes.append((close[-1] / close[0] - 1) * 100)
                        weights.append(weight)
                # else: skip this quarter entirely (no fallback to close[0])
            
            if not changes:
                return None
            
            # Re-normalize weights so they sum to 1.0
            total_w = sum(weights)
            weighted_score = sum(c * w / total_w for c, w in zip(changes, weights))
            
            return weighted_score
            
        except Exception as e:
            self.logger.debug(f"Lỗi tính weighted performance: {e}")
            return None
    
    def _percentile_rank(self, raw_scores: Dict[str, float]) -> Dict[str, int]:
        """
        Chuyển raw scores thành percentile ranking 1-99
        
        Args:
            raw_scores: Dict[symbol, raw_score]
            
        Returns:
            Dict[symbol, percentile 1-99]
        """
        if not raw_scores:
            return {}
        
        symbols = list(raw_scores.keys())
        scores = np.array([raw_scores[s] for s in symbols])
        
        # Tính percentile rank (0-100), sau đó clip về 1-99
        # scipy.stats.rankdata trả về rank từ 1 đến n
        ranks = stats.rankdata(scores, method='average')
        n = len(ranks)
        
        # Chuyển rank thành percentile (1-99)
        percentiles = {}
        for i, symbol in enumerate(symbols):
            # Percentile = (rank / n) * 100, clip to 1-99
            pct = int(np.clip((ranks[i] / n) * 100, 1, 99))
            percentiles[symbol] = pct
        
        return percentiles


# Singleton instance
_rs_ibd_calc: Optional[RSIBDCalculator] = None


def get_rs_ibd_calculator() -> RSIBDCalculator:
    """Lấy instance singleton của RSIBDCalculator"""
    global _rs_ibd_calc
    if _rs_ibd_calc is None:
        _rs_ibd_calc = RSIBDCalculator()
    return _rs_ibd_calc


def calculate_rs_ibd(price_cache: Dict[str, pd.DataFrame]) -> Dict[str, int]:
    """
    Convenience function để tính RS IBD
    
    Args:
        price_cache: Dict mapping symbol -> DataFrame
        
    Returns:
        Dict[symbol, percentile 1-99]
    """
    calc = get_rs_ibd_calculator()
    return calc.calculate_rs_ibd(price_cache)
