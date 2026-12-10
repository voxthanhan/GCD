#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forward Return Calculator

Calculates N-day forward returns from OHLCV data as ground truth labels
for the weight optimizer. These are the "actual outcomes" that the
screener's scores should predict.

Metrics computed per stock per date:
- Forward return (open[i+1]-to-close[i+horizon], realistic entry)
- Max drawdown within the holding period
- Hit (1 if return > 0, else 0)

Note on look-ahead bias prevention:
    The screener generates signals at EOD using close[i]. The earliest
    realistic entry is open[i+1]. By default, forward returns use
    open[i+1] as entry price to avoid look-ahead bias.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class ForwardReturnConfig:
    """Configuration for forward return calculation."""
    horizons: List[int] = None      # Forward horizons in trading days
    primary_horizon: int = 10       # Primary horizon for optimization
    risk_free_rate: float = 0.0     # Daily risk-free rate (for Sharpe)
    use_next_open: bool = True      # Use open[i+1] as entry (avoids look-ahead bias)
    
    def __post_init__(self):
        if self.horizons is None:
            self.horizons = [5, 10, 20]


class ForwardReturnCalculator:
    """
    Calculate forward returns for a universe of stocks.
    
    Usage:
        calc = ForwardReturnCalculator()
        returns = calc.calculate_from_prices(price_cache)
        # returns is a DataFrame with columns:
        # symbol, date, forward_return_5d, forward_return_10d, ...
    """
    
    def __init__(self, config: Optional[ForwardReturnConfig] = None):
        self.config = config or ForwardReturnConfig()
    
    def calculate_from_prices(
        self, 
        price_cache: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Calculate forward returns for all stocks from OHLCV DataFrames.
        
        Args:
            price_cache: Dict mapping symbol → DataFrame with OHLCV columns.
                         Index must be DatetimeIndex.
        
        Returns:
            DataFrame with columns:
            - symbol (str)
            - date (datetime)
            - close (float)
            - forward_return_{N}d (float) for each horizon
            - max_drawdown_{N}d (float) for each horizon
            - hit_{N}d (int: 1 if return > 0)
        """
        all_records = []
        
        for symbol, df in price_cache.items():
            records = self._calculate_single(symbol, df)
            all_records.extend(records)
        
        if not all_records:
            return pd.DataFrame()
        
        result = pd.DataFrame(all_records)
        result['date'] = pd.to_datetime(result['date'])
        return result
    
    def calculate_from_db(
        self, 
        db_manager,
        symbols: List[str],
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        Calculate forward returns by loading price data from database.
        
        Args:
            db_manager: DatabaseManager instance
            symbols: List of stock symbols
            start_date: Start date string (YYYY-MM-DD)
            end_date: End date string (YYYY-MM-DD)
            
        Returns:
            Same format as calculate_from_prices()
        """
        from core.data.data_fetcher import get_data_fetcher
        fetcher = get_data_fetcher()
        
        price_cache = {}
        for symbol in symbols:
            try:
                df = fetcher.get_stock_data(symbol, start_date, end_date)
                if df is not None and len(df) >= 50:
                    price_cache[symbol] = df
            except Exception:
                continue
        
        return self.calculate_from_prices(price_cache)
    
    def _calculate_single(
        self, 
        symbol: str, 
        df: pd.DataFrame
    ) -> List[Dict]:
        """Calculate forward returns for a single stock.
        
        Entry price logic (controlled by config.use_next_open):
          - True (default):  entry = open[i+1]  → no look-ahead bias
          - False:           entry = close[i]    → classic close-to-close
        """
        close = df['Close'].values.astype(float)
        open_price = df['Open'].values.astype(float) if 'Open' in df.columns else close
        high = df['High'].values.astype(float) if 'High' in df.columns else close
        low = df['Low'].values.astype(float) if 'Low' in df.columns else close
        dates = df.index
        n = len(close)
        use_next_open = self.config.use_next_open
        
        records = []
        
        for i in range(n):
            record = {
                'symbol': symbol,
                'date': dates[i],
                'close': close[i],
            }
            
            for horizon in self.config.horizons:
                suffix = f'{horizon}d'
                
                # Determine entry price:
                #   use_next_open=True  → open[i+1] (realistic: signal EOD, buy next open)
                #   use_next_open=False → close[i]   (classic close-to-close)
                if use_next_open:
                    can_calc = (i + 1 < n and i + horizon < n 
                                and open_price[i + 1] > 0)
                    entry = open_price[i + 1] if can_calc else 0
                else:
                    can_calc = i + horizon < n and close[i] > 0
                    entry = close[i] if can_calc else 0
                
                if can_calc:
                    # Forward return: entry → close[i + horizon]
                    fwd_return = (close[i + horizon] - entry) / entry
                    record[f'forward_return_{suffix}'] = round(fwd_return, 6)
                    
                    # Max drawdown within horizon (relative to entry)
                    future_lows = low[i + 1: i + horizon + 1]
                    if len(future_lows) > 0:
                        max_dd = (min(future_lows) - entry) / entry
                        record[f'max_drawdown_{suffix}'] = round(max_dd, 6)
                    else:
                        record[f'max_drawdown_{suffix}'] = 0.0
                    
                    # Hit rate (binary)
                    record[f'hit_{suffix}'] = 1 if fwd_return > 0 else 0
                else:
                    record[f'forward_return_{suffix}'] = np.nan
                    record[f'max_drawdown_{suffix}'] = np.nan
                    record[f'hit_{suffix}'] = np.nan
            
            records.append(record)
        
        return records
    
    def align_with_scores(
        self,
        forward_returns: pd.DataFrame,
        scores: pd.DataFrame,
        date_col: str = 'date',
        symbol_col: str = 'symbol'
    ) -> pd.DataFrame:
        """
        Merge forward returns with screener scores on (symbol, date).
        
        Args:
            forward_returns: Output of calculate_from_prices()
            scores: DataFrame with screener scores (must have symbol, date columns)
            
        Returns:
            Merged DataFrame
        """
        return pd.merge(
            scores, forward_returns,
            on=[symbol_col, date_col],
            how='inner',
            suffixes=('', '_fwd')
        )
