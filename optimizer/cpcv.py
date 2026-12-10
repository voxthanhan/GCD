#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combinatorial Purged Cross-Validation (CPCV)

Implementation based on de Prado (2018) "Advances in Financial Machine Learning".

Key features:
- Combinatorial test paths: C(N, k) combinations of groups
- Purge gap: removes observations between train/test to prevent leakage
- Embargo: additional buffer after test set to account for autocorrelation

Why CPCV instead of TimeSeriesSplit:
- TimeSeriesSplit has expanding window → bias toward recent data
- CPCV provides multiple non-overlapping test paths → better overfitting detection
- Purge gap explicitly handles serial correlation in financial data
"""

import numpy as np
import pandas as pd
from itertools import combinations
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class CPCVConfig:
    """Configuration for CPCV splitter."""
    n_groups: int = 6           # Number of time-based groups
    n_test_groups: int = 2      # Number of groups used for testing per split
    purge_days: int = 5         # Days to purge between train/test boundaries
    embargo_days: int = 3       # Additional buffer after test set
    min_train_days: int = 30    # Minimum training days per fold


class CPCVSplitter:
    """
    Combinatorial Purged Cross-Validation splitter.
    
    Splits a date index into N groups, then generates all C(N, k) test
    combinations. For each combination, the test set is the union of
    selected groups, and the train set is the remainder minus purge/embargo.
    
    Example with n_groups=6, n_test_groups=2:
        C(6,2) = 15 unique train/test splits
        Each split has ~67% train, ~33% test (before purge)
    
    Usage:
        splitter = CPCVSplitter(CPCVConfig(n_groups=6, n_test_groups=2))
        for train_idx, test_idx in splitter.split(dates):
            # train_idx, test_idx are arrays of integer indices
            train_data = data.iloc[train_idx]
            test_data = data.iloc[test_idx]
    """
    
    def __init__(self, config: Optional[CPCVConfig] = None):
        self.config = config or CPCVConfig()
        self._validate_config()
    
    def _validate_config(self):
        """Validate configuration parameters."""
        cfg = self.config
        if cfg.n_test_groups >= cfg.n_groups:
            raise ValueError(
                f"n_test_groups ({cfg.n_test_groups}) must be < n_groups ({cfg.n_groups})"
            )
        if cfg.n_groups < 3:
            raise ValueError(f"n_groups must be >= 3, got {cfg.n_groups}")
        if cfg.purge_days < 0:
            raise ValueError(f"purge_days must be >= 0, got {cfg.purge_days}")
        if cfg.embargo_days < 0:
            raise ValueError(f"embargo_days must be >= 0, got {cfg.embargo_days}")
    
    def split(self, dates: pd.DatetimeIndex) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate CPCV train/test splits.
        
        Args:
            dates: DatetimeIndex of observation dates (must be sorted)
            
        Returns:
            List of (train_indices, test_indices) tuples.
            Indices are integer positions into the dates array.
        """
        n = len(dates)
        cfg = self.config
        
        if n < cfg.n_groups * cfg.min_train_days:
            raise ValueError(
                f"Not enough data: {n} dates for {cfg.n_groups} groups "
                f"(need at least {cfg.n_groups * cfg.min_train_days})"
            )
        
        # Split dates into N contiguous groups
        group_indices = self._create_groups(n)
        
        # Generate all C(N, k) test group combinations
        test_combinations = list(combinations(range(cfg.n_groups), cfg.n_test_groups))
        
        splits = []
        for test_group_ids in test_combinations:
            train_idx, test_idx = self._create_split(
                n, group_indices, test_group_ids, dates
            )
            
            # Validate minimum sizes
            if len(train_idx) >= cfg.min_train_days and len(test_idx) > 0:
                splits.append((train_idx, test_idx))
        
        return splits
    
    def _create_groups(self, n: int) -> List[Tuple[int, int]]:
        """
        Divide n indices into n_groups of approximately equal size.
        
        Returns:
            List of (start, end) tuples for each group (end exclusive).
        """
        group_size = n // self.config.n_groups
        remainder = n % self.config.n_groups
        
        groups = []
        start = 0
        for i in range(self.config.n_groups):
            # Distribute remainder across first groups
            size = group_size + (1 if i < remainder else 0)
            end = start + size
            groups.append((start, end))
            start = end
        
        return groups
    
    def _create_split(
        self,
        n: int,
        group_indices: List[Tuple[int, int]],
        test_group_ids: Tuple[int, ...],
        dates: pd.DatetimeIndex
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create a single train/test split with purge and embargo.
        
        Args:
            n: Total number of observations
            group_indices: List of (start, end) for each group
            test_group_ids: Which groups to use as test set
            dates: DatetimeIndex for date-based purge calculation
            
        Returns:
            (train_indices, test_indices) as numpy arrays
        """
        cfg = self.config
        
        # Determine test indices
        test_set = set()
        test_boundaries = []  # Track (start, end) of each test segment
        
        for gid in sorted(test_group_ids):
            start, end = group_indices[gid]
            test_set.update(range(start, end))
            test_boundaries.append((start, end))
        
        # Determine purge zones around test boundaries (date-based)
        purge_set = set()
        purge_td = pd.Timedelta(days=cfg.purge_days)
        embargo_td = pd.Timedelta(days=cfg.embargo_days)
        
        for test_start, test_end in test_boundaries:
            # Purge before test set: remove train observations within
            # purge_days calendar days before the test start date
            test_start_date = dates[test_start]
            purge_cutoff = test_start_date - purge_td
            for i in range(test_start - 1, -1, -1):
                if dates[i] < purge_cutoff:
                    break
                if i not in test_set:
                    purge_set.add(i)
            
            # Embargo after test set: remove train observations within
            # embargo_days calendar days after the test end date
            test_end_date = dates[min(test_end - 1, n - 1)]
            embargo_cutoff = test_end_date + embargo_td
            for i in range(test_end, n):
                if dates[i] > embargo_cutoff:
                    break
                if i not in test_set:
                    purge_set.add(i)
        
        # Train set = everything not in test or purge
        train_set = set(range(n)) - test_set - purge_set
        
        train_idx = np.array(sorted(train_set), dtype=np.int64)
        test_idx = np.array(sorted(test_set), dtype=np.int64)
        
        return train_idx, test_idx
    
    def get_n_splits(self) -> int:
        """Return the number of splits that will be generated."""
        from math import comb
        return comb(self.config.n_groups, self.config.n_test_groups)
    
    def summary(self, dates: pd.DatetimeIndex) -> dict:
        """
        Return summary statistics about the CV splits.
        
        Args:
            dates: DatetimeIndex of observation dates
            
        Returns:
            Dict with split statistics
        """
        splits = self.split(dates)
        n = len(dates)
        
        train_sizes = [len(t) for t, _ in splits]
        test_sizes = [len(t) for _, t in splits]
        
        return {
            'n_splits': len(splits),
            'n_observations': n,
            'avg_train_size': np.mean(train_sizes) if train_sizes else 0,
            'avg_test_size': np.mean(test_sizes) if test_sizes else 0,
            'avg_train_pct': np.mean(train_sizes) / n * 100 if train_sizes else 0,
            'avg_test_pct': np.mean(test_sizes) / n * 100 if test_sizes else 0,
            'min_train_size': min(train_sizes) if train_sizes else 0,
            'min_test_size': min(test_sizes) if test_sizes else 0,
        }
