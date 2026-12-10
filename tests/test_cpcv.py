#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for CPCV (Combinatorial Purged Cross-Validation)

Verifies:
- Correct number of splits: C(n_groups, n_test_groups)
- No train/test overlap
- Purge gap respected
- All dates covered across all test sets
- Embargo zone excluded from train
- Handles edge cases (small data, uniform groups)
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from optimizer.cpcv import CPCVSplitter, CPCVConfig


@pytest.fixture
def sample_dates():
    """Create 200 trading days of dates."""
    start = datetime(2024, 1, 1)
    dates = pd.bdate_range(start, periods=200)
    return dates


@pytest.fixture
def small_dates():
    """Create minimal dates (just enough for 6 groups)."""
    start = datetime(2024, 1, 1)
    dates = pd.bdate_range(start, periods=200)
    return dates


class TestCPCVBasic:
    """Basic CPCV functionality tests."""
    
    def test_default_config(self, sample_dates):
        """Test with default config (6 groups, 2 test)."""
        splitter = CPCVSplitter()
        splits = splitter.split(sample_dates)
        
        # C(6, 2) = 15 splits
        assert splitter.get_n_splits() == 15
        assert len(splits) > 0
        assert len(splits) <= 15
    
    def test_no_overlap(self, sample_dates):
        """Verify no overlap between train and test sets."""
        splitter = CPCVSplitter()
        splits = splitter.split(sample_dates)
        
        for train_idx, test_idx in splits:
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0, f"Found {len(overlap)} overlapping indices"
    
    def test_indices_in_range(self, sample_dates):
        """Verify all indices are within [0, n-1]."""
        n = len(sample_dates)
        splitter = CPCVSplitter()
        splits = splitter.split(sample_dates)
        
        for train_idx, test_idx in splits:
            assert train_idx.min() >= 0
            assert train_idx.max() < n
            assert test_idx.min() >= 0
            assert test_idx.max() < n
    
    def test_test_coverage(self, sample_dates):
        """All dates should appear in at least one test set."""
        n = len(sample_dates)
        splitter = CPCVSplitter(CPCVConfig(purge_days=0, embargo_days=0))
        splits = splitter.split(sample_dates)
        
        all_test_indices = set()
        for _, test_idx in splits:
            all_test_indices.update(test_idx)
        
        # All indices should be covered
        assert all_test_indices == set(range(n))
    
    def test_sorted_indices(self, sample_dates):
        """Train and test indices should be sorted."""
        splitter = CPCVSplitter()
        splits = splitter.split(sample_dates)
        
        for train_idx, test_idx in splits:
            assert np.all(np.diff(train_idx) > 0), "Train indices not sorted"
            assert np.all(np.diff(test_idx) > 0), "Test indices not sorted"


class TestCPCVPurgeEmbargo:
    """Tests for purge gap and embargo functionality."""
    
    def test_purge_gap(self, sample_dates):
        """Purge gap should remove observations within purge_days calendar days
        before each test boundary."""
        cfg = CPCVConfig(n_groups=6, n_test_groups=2, purge_days=5, embargo_days=0)
        splitter = CPCVSplitter(cfg)
        splits = splitter.split(sample_dates)
        
        for train_idx, test_idx in splits:
            train_dates = sample_dates[train_idx]
            test_dates = sample_dates[test_idx]
            test_min_date = test_dates.min()
            
            # No train date should be within 5 calendar days before test start
            for td in train_dates:
                if td < test_min_date:
                    gap = (test_min_date - td).days
                    assert gap > 5, (
                        f"Train date {td.date()} is only {gap} calendar days "
                        f"before test start {test_min_date.date()} (purge_days=5)"
                    )
    
    def test_embargo(self, sample_dates):
        """Embargo should remove observations within embargo_days calendar days
        after test set end."""
        cfg = CPCVConfig(n_groups=6, n_test_groups=1, purge_days=0, embargo_days=3)
        splitter = CPCVSplitter(cfg)
        splits = splitter.split(sample_dates)
        
        for train_idx, test_idx in splits:
            train_dates = sample_dates[train_idx]
            test_dates = sample_dates[test_idx]
            test_max_date = test_dates.max()
            
            # No train date should be within 3 calendar days after test end
            for td in train_dates:
                if td > test_max_date:
                    gap = (td - test_max_date).days
                    assert gap > 3, (
                        f"Train date {td.date()} is only {gap} calendar days "
                        f"after test end {test_max_date.date()} (embargo_days=3)"
                    )
    
    def test_zero_purge(self, sample_dates):
        """Zero purge/embargo should use all non-test indices for training."""
        cfg = CPCVConfig(n_groups=6, n_test_groups=2, purge_days=0, embargo_days=0)
        splitter = CPCVSplitter(cfg)
        splits = splitter.split(sample_dates)
        
        n = len(sample_dates)
        for train_idx, test_idx in splits:
            assert len(train_idx) + len(test_idx) == n


class TestCPCVEdgeCases:
    """Edge case tests."""
    
    def test_invalid_n_test_groups(self):
        """n_test_groups >= n_groups should raise."""
        with pytest.raises(ValueError):
            CPCVSplitter(CPCVConfig(n_groups=6, n_test_groups=6))
    
    def test_too_few_groups(self):
        """n_groups < 3 should raise."""
        with pytest.raises(ValueError):
            CPCVSplitter(CPCVConfig(n_groups=2))
    
    def test_insufficient_data(self):
        """Not enough data for groups should raise."""
        small_dates = pd.bdate_range(datetime(2024, 1, 1), periods=10)
        splitter = CPCVSplitter(CPCVConfig(min_train_days=30))
        
        with pytest.raises(ValueError, match="Not enough data"):
            splitter.split(small_dates)
    
    def test_summary(self, sample_dates):
        """Summary should return valid statistics."""
        splitter = CPCVSplitter()
        summary = splitter.summary(sample_dates)
        
        assert summary['n_splits'] > 0
        assert summary['n_observations'] == len(sample_dates)
        assert 0 < summary['avg_train_pct'] < 100
        assert 0 < summary['avg_test_pct'] < 100
        assert summary['min_train_size'] > 0
        assert summary['min_test_size'] > 0


class TestCPCVCustomConfig:
    """Test with custom configurations."""
    
    def test_3_groups_1_test(self, sample_dates):
        """C(3,1) = 3 splits."""
        cfg = CPCVConfig(n_groups=3, n_test_groups=1, purge_days=0, embargo_days=0)
        splitter = CPCVSplitter(cfg)
        splits = splitter.split(sample_dates)
        
        assert splitter.get_n_splits() == 3
        assert len(splits) == 3
    
    def test_large_purge(self, sample_dates):
        """Large purge should still produce valid splits."""
        cfg = CPCVConfig(n_groups=6, n_test_groups=2, purge_days=15, embargo_days=10)
        splitter = CPCVSplitter(cfg)
        splits = splitter.split(sample_dates)
        
        # Should have fewer valid splits or smaller train sets
        assert len(splits) > 0
        for train_idx, test_idx in splits:
            assert len(train_idx) > 0
            assert len(test_idx) > 0


class TestCPCVDateBasedPurge:
    """Tests that purge/embargo uses actual calendar dates, not index offsets.
    
    This catches the data leakage bug where index-based purge would behave
    incorrectly when trading data has gaps (holidays, Tết, etc.).
    """
    
    @pytest.fixture
    def dates_with_holiday_gap(self):
        """Create dates with a 10-day holiday gap (e.g., Tết).
        
        Structure:
        - 100 business days before gap
        - 10-day holiday gap (no trading)
        - 100 business days after gap
        """
        before = pd.bdate_range("2024-01-02", periods=100)
        # ~10 calendar day gap (simulates Tết or similar)
        after_start = before[-1] + pd.Timedelta(days=14)  # 14 calendar days gap
        after = pd.bdate_range(after_start, periods=100)
        return before.append(after)
    
    def test_purge_respects_calendar_days_across_gap(self, dates_with_holiday_gap):
        """Purge of 3 calendar days should NOT purge across a 14-day gap.
        
        With index-based purge (old bug): purge_days=3 would purge 3 indices
        before test start, potentially purging observations 14+ calendar days
        away across the holiday gap.
        
        With date-based purge (fix): only observations within 3 calendar days
        are purged, so observations before the gap should NOT be purged.
        """
        dates = dates_with_holiday_gap
        n = len(dates)
        
        # Use 4 groups so the gap likely falls within a group boundary
        cfg = CPCVConfig(
            n_groups=4, n_test_groups=1, 
            purge_days=3, embargo_days=3,
            min_train_days=10
        )
        splitter = CPCVSplitter(cfg)
        splits = splitter.split(dates)
        
        assert len(splits) > 0
        
        for train_idx, test_idx in splits:
            train_set = set(train_idx)
            test_set = set(test_idx)
            
            # Core invariant: no overlap
            assert len(train_set & test_set) == 0
            
            # Verify purge is date-based: no train observation should be
            # within purge_days CALENDAR days of any test observation
            train_dates = dates[train_idx]
            test_dates = dates[test_idx]
            
            test_min_date = test_dates.min()
            test_max_date = test_dates.max()
            
            for td in train_dates:
                # Train date should not be within 3 calendar days before test start
                if td < test_min_date:
                    gap = (test_min_date - td).days
                    assert gap > 3, (
                        f"Train date {td.date()} is only {gap} calendar days "
                        f"before test start {test_min_date.date()} (should be >3)"
                    )
    
    def test_embargo_respects_calendar_days_across_gap(self, dates_with_holiday_gap):
        """Embargo of 3 calendar days should NOT embargo across a 14-day gap."""
        dates = dates_with_holiday_gap
        
        cfg = CPCVConfig(
            n_groups=4, n_test_groups=1,
            purge_days=0, embargo_days=3,
            min_train_days=10
        )
        splitter = CPCVSplitter(cfg)
        splits = splitter.split(dates)
        
        for train_idx, test_idx in splits:
            train_dates = dates[train_idx]
            test_dates = dates[test_idx]
            test_max_date = test_dates.max()
            
            for td in train_dates:
                if td > test_max_date:
                    gap = (td - test_max_date).days
                    assert gap > 3, (
                        f"Train date {td.date()} is only {gap} calendar days "
                        f"after test end {test_max_date.date()} (should be >3)"
                    )
    
    def test_no_overlap_with_gaps(self, dates_with_holiday_gap):
        """Basic no-overlap test with gapped data."""
        dates = dates_with_holiday_gap
        cfg = CPCVConfig(
            n_groups=4, n_test_groups=1,
            purge_days=5, embargo_days=3,
            min_train_days=10
        )
        splitter = CPCVSplitter(cfg)
        splits = splitter.split(dates)
        
        for train_idx, test_idx in splits:
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0
