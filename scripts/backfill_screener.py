#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backfill Screener — Populate historical screener data for Weight Optimizer.

Replays the EXACT same pipeline as the EOD screener (screen_stocks)
day-by-day over historical OHLCV data, saving results to:
  - screener_history
  - screener_indicators_history
  - market_structure_history
  - industry_flow_history
  - radar_history

Usage:
    python -m scripts.backfill_screener [--days-back 800] [--warmup 300]
                                        [--workers 5] [--symbols FPT VCB]
                                        [--dry-run]
"""

import os
import sys
import time
import argparse
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Callable
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Load .env (main.py does this for GUI, but scripts run standalone)
from dotenv import load_dotenv
load_dotenv(_PROJECT_ROOT / '.env')

from core.data.screener import StockScreener, StockScore
from core.data.rs_ibd import calculate_rs_ibd
from core.data.mansfield_rs import calculate_mansfield_rs_with_slope
from core.data.signal_classifier import compute_hysteresis_features
from core.market_radar import MarketRadarCalculator


logger = logging.getLogger(__name__)


# Minimum data thresholds (unified across the pipeline)
_MIN_DATA_STOCK = 200   # >= SMA200 (longest indicator), ensures no NaN for key MAs
_MIN_DATA_INDEX = 50    # VNINDEX minimum for Relative Strength calculations


class BackfillScreener:
    """
    Replays the EOD screener pipeline day-by-day over historical data.

    Guarantees identical output to running screener.screen_stocks() on each
    trading day, because it delegates to the SAME internal methods:
      - StockScreener._analyze_stock_from_cache()
      - StockScreener._calculate_industry_flows_from_cache()
      - StockScreener._save_all_results()

    Workflow:
      1. Fetch all OHLCV once (symbols + VNINDEX)
      2. Skip first `warmup_days` (300) — not enough data for indicators
      3. For each trading day d from warmup_days onwards:
         a. Slice df[:d+1] for each symbol (as-of data, no future leak)
         b. Calculate RS IBD, Mansfield RS on sliced price_cache
         c. Calculate Industry Flow on sliced sector data
         d. Calculate VNINDEX daily % change
         e. Analyze each symbol (indicators → score → signal)
         f. Save all results to database via UPSERT
    """

    def __init__(
        self,
        days_back: int = 800,
        warmup_days: int = 300,
        max_workers: int = 5,
        dry_run: bool = False,
    ):
        self.days_back = days_back
        self.warmup_days = warmup_days
        self.max_workers = max_workers
        self.dry_run = dry_run

        # Reuse the production screener — same config, same code paths
        self.screener = StockScreener()
        self.radar_calculator = MarketRadarCalculator()
        self._sector_map: Dict[str, str] = {}
        self._prev_structures: Dict[str, Dict] = {}
        self._signal_history = defaultdict(lambda: deque(maxlen=6))

    def run(
        self,
        symbols: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict:
        """
        Main entry point for backfill.

        Args:
            symbols: List of symbols to backfill (None = full universe)
            progress_callback: fn(day_completed, total_days, current_date)

        Returns:
            Summary dict with stats
        """
        if symbols is None:
            symbols = self.screener.get_default_universe()

        logger.info(
            f"Backfill bắt đầu: {len(symbols)} symbols, "
            f"days_back={self.days_back}, warmup={self.warmup_days}, "
            f"dry_run={self.dry_run}"
        )

        # ===== PHASE 1: ONE-SHOT OHLCV FETCH =====
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=self.days_back)).strftime('%Y-%m-%d')

        # Fetch VNINDEX
        index_df_full = self._fetch_index(start_date, end_date)

        # Fetch all symbols (reuse screener's fetch with retry)
        price_cache_full = self.screener._fetch_all_stocks(
            symbols, start_date, end_date, self.max_workers
        )
        logger.info(
            f"Fetched {len(price_cache_full)}/{len(symbols)} symbols "
            f"+ VNINDEX ({len(index_df_full) if index_df_full is not None else 0} rows)"
        )

        if not price_cache_full:
            logger.warning("No price data fetched, aborting backfill")
            return {'status': 'error', 'message': 'No price data'}

        # ===== PHASE 2: IDENTIFY TRADING DAYS =====
        trading_days = self._get_trading_days(price_cache_full, index_df_full)

        if not trading_days:
            logger.warning("No valid trading days after warmup, aborting")
            return {'status': 'error', 'message': 'No trading days'}

        logger.info(
            f"Trading days: {len(trading_days)} "
            f"({trading_days[0]} → {trading_days[-1]}), "
            f"warmup skipped = {self.warmup_days} days"
        )

        self._sector_map = self._load_sector_map(symbols)
        self._prev_structures = {}
        self._signal_history = defaultdict(lambda: deque(maxlen=6))

        # ===== PHASE 3: DAY-BY-DAY REPLAY =====
        total_days = len(trading_days)
        total_scores_saved = 0
        errors = 0
        t_start = time.time()

        for day_num, trade_date in enumerate(trading_days):
            try:
                n_saved = self._process_single_day(
                    trade_date, price_cache_full, index_df_full
                )
                total_scores_saved += n_saved

                if progress_callback:
                    progress_callback(day_num + 1, total_days, trade_date)

                # Log progress every 10 days
                if (day_num + 1) % 10 == 0 or day_num == total_days - 1:
                    elapsed = time.time() - t_start
                    rate = (day_num + 1) / elapsed if elapsed > 0 else 0
                    eta = (total_days - day_num - 1) / rate if rate > 0 else 0
                    logger.info(
                        f"[{day_num + 1}/{total_days}] {trade_date} — "
                        f"{n_saved} scores, "
                        f"{rate:.1f} days/s, ETA {eta:.0f}s"
                    )

            except Exception as e:
                errors += 1
                logger.error(f"Error processing day {trade_date}: {e}")

        elapsed_total = time.time() - t_start

        summary = {
            'status': 'completed',
            'total_days': total_days,
            'total_scores_saved': total_scores_saved,
            'errors': errors,
            'date_range': f"{trading_days[0]} → {trading_days[-1]}",
            'elapsed_seconds': round(elapsed_total, 1),
            'dry_run': self.dry_run,
        }
        logger.info(f"Backfill hoàn thành: {summary}")
        return summary

    # =========================================================================
    # INTERNAL METHODS
    # =========================================================================

    def _load_sector_map(self, symbols: List[str]) -> Dict[str, str]:
        """Build symbol -> sector mapping once for the full replay run."""
        try:
            from database.db_manager import get_db_manager

            symbol_set = {s.upper() for s in symbols}
            sector_map: Dict[str, str] = {}
            db = get_db_manager()
            for sector, sector_symbols in db.get_all_sector_watchlists().items():
                for symbol in sector_symbols:
                    if symbol in symbol_set:
                        sector_map[symbol] = sector
            return sector_map
        except Exception as e:
            logger.warning(f"Could not load sector map for backfill: {e}")
            return {}

    def _update_replay_state(self, results: List[StockScore]) -> None:
        """Persist prior-day signal + stage context in memory for next bar."""
        for score in results:
            symbol = score.symbol
            details = getattr(score, 'details', {}) or {}

            self._signal_history[symbol].append(getattr(score, 'signal', '') or '')
            self._prev_structures[symbol] = {
                'stage': details.get('stage', 0) or 0,
                'stage_confidence': details.get('stage_confidence', 0) or 0,
                'stage_name': details.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                'stage_transition_signal': details.get('stage_transition_signal', '') or '',
                'stage_confirmed': bool(details.get('stage_confirmed', False)),
                'stage_confirmation_days': details.get('stage_confirmation_days', 0) or 0,
                'stage_probabilities': details.get('stage_probabilities'),
            }

    def _fetch_index(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Fetch VNINDEX data."""
        try:
            index_df = self.screener.data_fetcher.get_stock_data(
                'VNINDEX', start_date, end_date
            )
            if index_df is not None:
                logger.debug(f"Fetched VNINDEX: {len(index_df)} rows")
            return index_df
        except Exception as e:
            logger.warning(f"Could not fetch VNINDEX: {e}")
            return None

    def _get_trading_days(
        self,
        price_cache: Dict[str, pd.DataFrame],
        index_df: Optional[pd.DataFrame] = None,
    ) -> List[str]:
        """
        Get sorted list of trading dates, skipping warmup period.

        Priority for date source:
          1. VNINDEX index (most reliable — reflects official exchange calendar)
          2. Longest-data symbol in price_cache (fallback)

        Returns dates after skipping the first `warmup_days` trading days.
        """
        if index_df is not None and len(index_df) > 0:
            # Prefer VNINDEX — authoritative exchange trading calendar
            sorted_dates = sorted(
                pd.Timestamp(dt).strftime('%Y-%m-%d') for dt in index_df.index
            )
        elif price_cache:
            # Fallback: use the symbol with the most data points
            longest_df = max(price_cache.values(), key=len)
            sorted_dates = sorted(
                pd.Timestamp(dt).strftime('%Y-%m-%d') for dt in longest_df.index
            )
        else:
            return []

        if len(sorted_dates) <= self.warmup_days:
            return []

        # Skip the first warmup_days trading days
        return sorted_dates[self.warmup_days:]

    def _save_radar_snapshot_for_day(
        self,
        trade_date: str,
        index_change_pct: Optional[float],
    ) -> None:
        """
        Save the full market-radar snapshot for one replay date.

        All reads are scoped to trade_date so historical rebuilds remain
        deterministic even when the database already contains newer sessions.
        """
        from database.db_manager import get_db_manager

        db = get_db_manager()
        full_data, scan_date = db.get_full_export_data(scan_date=trade_date)
        if not full_data or scan_date != trade_date:
            logger.debug(f"No screener export data available for radar on {trade_date}")
            return

        sector_data, _ = db.get_industry_flow_by_date(trade_date)
        sector_history, _ = db.get_industry_flow_history_as_of(
            trade_date, sessions=5
        )
        radar_history = db.get_radar_history_as_of(trade_date, days=10)

        market_session = self.radar_calculator.analyze_market_session(
            full_data=full_data,
            sector_data=sector_data,
            sector_history=sector_history,
            radar_history=radar_history,
            scan_date=trade_date,
            index_change_pct=index_change_pct,
        )
        radar_snapshot = market_session.get('radar_snapshot')
        if radar_snapshot:
            db.save_radar_snapshot(radar_snapshot)

    def _process_single_day(
        self,
        trade_date: str,
        price_cache_full: Dict[str, pd.DataFrame],
        index_df_full: Optional[pd.DataFrame],
    ) -> int:
        """
        Process a single simulated trading day.

        Exactly mirrors the EOD screener's screen_stocks() flow:
        1. Slice all DataFrames up to trade_date (inclusive)
        2. Calculate RS IBD on sliced data
        3. Calculate Mansfield RS on sliced data
        4. Calculate Industry Flows on sliced data
        5. Calculate VNINDEX daily % change
        6. Analyze each symbol via screener._analyze_stock_from_cache()
        7. Save screener tables via screener._save_all_results()
        8. Build/save radar_history for the same replay date

        Returns:
            Number of valid scores produced
        """
        trade_ts = pd.Timestamp(trade_date)

        # --- Step 1: Slice all DataFrames up to trade_date ---
        price_cache_sliced = {}
        for symbol, df in price_cache_full.items():
            sliced = df[df.index <= trade_ts]
            if sliced is not None and len(sliced) >= _MIN_DATA_STOCK:
                price_cache_sliced[symbol] = sliced

        if not price_cache_sliced:
            return 0

        # Slice VNINDEX
        index_sliced = None
        if index_df_full is not None:
            index_sliced = index_df_full[index_df_full.index <= trade_ts]
            if index_sliced is not None and len(index_sliced) < _MIN_DATA_INDEX:
                index_sliced = None

        # --- Step 2 & 3: RS IBD + Mansfield RS (on sliced data) ---
        rs_ibd_map = {}
        mansfield_map = {}

        try:
            rs_ibd_map = calculate_rs_ibd(price_cache_sliced)
        except Exception as e:
            logger.debug(f"RS IBD error on {trade_date}: {e}")

        try:
            mansfield_map = calculate_mansfield_rs_with_slope(
                price_cache_sliced, index_sliced
            )
        except Exception as e:
            logger.debug(f"Mansfield RS error on {trade_date}: {e}")

        # --- Step 4: Industry Flows (on sliced data) ---
        industry_flows = {}
        try:
            industry_flows = self.screener._calculate_industry_flows_from_cache(
                price_cache_sliced
            )
        except Exception as e:
            logger.debug(f"Industry flow error on {trade_date}: {e}")

        # --- Step 5: VNINDEX daily % change ---
        index_change_pct = None
        if index_sliced is not None and len(index_sliced) >= 2:
            prev_close = index_sliced['Close'].iloc[-2]
            curr_close = index_sliced['Close'].iloc[-1]
            if prev_close and prev_close != 0:
                index_change_pct = (
                    (curr_close - prev_close) / prev_close * 100
                )

        # --- Step 6: Per-stock analysis (parallel, identical to EOD) ---
        results = []
        prev_structures = {
            symbol: self._prev_structures[symbol]
            for symbol in price_cache_sliced.keys()
            if symbol in self._prev_structures
        }
        prev_signals = {}
        hysteresis_data = {}

        for symbol in price_cache_sliced.keys():
            signal_history = self._signal_history.get(symbol)
            if not signal_history:
                continue

            recent_signals = list(reversed(signal_history))
            prev_signals[symbol] = recent_signals[0]
            hysteresis_data[symbol] = compute_hysteresis_features(
                recent_signals
            )

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    self.screener._analyze_stock_from_cache,
                    symbol,
                    price_cache_sliced[symbol],
                    index_sliced,
                    industry_flows,
                    rs_ibd_map.get(symbol, 50),
                    mansfield_map.get(symbol, (0.0, 0.0))[0],
                    mansfield_map.get(symbol, (0.0, 0.0))[1],
                    self._sector_map,
                    prev_structures,
                    prev_signals,
                    hysteresis_data,
                ): symbol
                for symbol in price_cache_sliced.keys()
            }

            for future in as_completed(futures):
                try:
                    score = future.result()
                    if score:
                        results.append(score)
                except Exception:
                    pass

        # --- Step 7: Save via UPSERT (identical to EOD) ---
        if results:
            self._update_replay_state(results)

        if not self.dry_run and results:
            self.screener._save_all_results(results, industry_flows, trade_date, index_change_pct)
            self._save_radar_snapshot_for_day(trade_date, index_change_pct)

        return len(results)


# =============================================================================
# CLI ENTRY POINT
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description='Backfill historical screener data for Weight Optimizer'
    )
    parser.add_argument(
        '--days-back', type=int, default=800,
        help='Number of calendar days of OHLCV to fetch (default: 800)'
    )
    parser.add_argument(
        '--warmup', type=int, default=300,
        help='Warmup days to skip (indicators need 300 data points, default: 300)'
    )
    parser.add_argument(
        '--workers', type=int, default=5,
        help='Max parallel workers for per-symbol analysis (default: 5)'
    )
    parser.add_argument(
        '--symbols', nargs='+', default=None,
        help='Specific symbols to backfill (default: full universe)'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Compute but do not write to database'
    )
    parser.add_argument(
        '--verbose', '-v', action='store_true',
        help='Enable verbose (DEBUG) logging'
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%H:%M:%S',
    )

    # Progress callback for CLI
    def cli_progress(done, total, date):
        pct = done / total * 100
        print(f"\r[{done}/{total}] {pct:.0f}% — {date}", end='', flush=True)

    backfiller = BackfillScreener(
        days_back=args.days_back,
        warmup_days=args.warmup,
        max_workers=args.workers,
        dry_run=args.dry_run,
    )

    summary = backfiller.run(
        symbols=args.symbols,
        progress_callback=cli_progress,
    )

    print()  # newline after progress
    print("=" * 60)
    print(f"Backfill Summary:")
    print(f"  Status:       {summary.get('status', 'unknown')}")
    print(f"  Date range:   {summary.get('date_range', 'N/A')}")
    print(f"  Total days:   {summary.get('total_days', 0)}")
    print(f"  Scores saved: {summary.get('total_scores_saved', 0)}")
    print(f"  Errors:       {summary.get('errors', 0)}")
    print(f"  Elapsed:      {summary.get('elapsed_seconds', 0):.1f}s")
    print(f"  Dry run:      {summary.get('dry_run', False)}")
    print("=" * 60)


if __name__ == '__main__':
    main()
