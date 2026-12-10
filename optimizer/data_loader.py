#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Historical Data Loader

Loads historical indicator snapshots and market structure data from 
the SQLite database for replay-based optimization. This avoids 
re-computing indicators from raw OHLCV data (~100x speedup).

Data sources:
- screener_indicators_history: RSI, MFI, ADX, ATR%, volume_ratio, CLV, MACD, VWAP
- market_structure_history: POC, VAH, VAL, Z-scores, MSB, structure, VCP, stage
- screener_history: RS IBD, Mansfield RS, scores, signals (for baseline comparison)
- industry_flow_history: Sector money flow
"""

import sqlite3
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

from utils.paths import DB_PATH


class HistoricalDataLoader:
    """
    Load historical data from SQLite for optimizer replay.
    
    Usage:
        loader = HistoricalDataLoader()
        universe = loader.get_universe(min_days=60)
        snapshots = loader.load_snapshots(universe, '2025-01-01', '2025-12-31')
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DB_PATH
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a read-only connection to prevent accidental writes."""
        # Use URI mode with ?mode=ro for true read-only access.
        # Path must use forward slashes for the URI scheme.
        db_uri = f"file:{str(self.db_path).replace(chr(92), '/')}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _get_table_columns(
        self, conn: sqlite3.Connection, table_name: str,
    ) -> set[str]:
        """Return available column names for a table."""
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {row['name'] for row in rows}

    @staticmethod
    def _optional_select(
        table_alias: str, column_name: str, available_columns: set[str],
    ) -> str:
        """Select a column when present, otherwise expose it as NULL."""
        if column_name in available_columns:
            return f"{table_alias}.{column_name}"
        return f"NULL as {column_name}"

    @staticmethod
    def _parse_lvn_zones(raw_value: Any) -> List[Tuple[float, float]]:
        """Parse JSON-encoded LVN zones into a stable list of tuples."""
        if raw_value in (None, ''):
            return []

        data = raw_value
        if isinstance(raw_value, str):
            try:
                data = json.loads(raw_value)
            except (json.JSONDecodeError, TypeError, ValueError):
                return []

        if not isinstance(data, list):
            return []

        zones: List[Tuple[float, float]] = []
        for zone in data:
            if not isinstance(zone, (list, tuple)) or len(zone) < 2:
                continue
            try:
                zones.append((float(zone[0]), float(zone[1])))
            except (TypeError, ValueError):
                continue
        return zones
    
    def get_universe(
        self, 
        min_days: int = 60,
        sector_filter: Optional[str] = None
    ) -> List[str]:
        """
        Get symbols with sufficient screening history.
        
        Args:
            min_days: Minimum number of scan days in history
            sector_filter: Optional sector name to filter by
            
        Returns:
            List of symbol strings
        """
        conn = self._get_connection()
        try:
            if sector_filter and sector_filter != 'all':
                # Filter by sector via watchlist tables
                query = """
                    SELECT sh.symbol, COUNT(DISTINCT sh.scan_date) as n_days
                    FROM screener_history sh
                    JOIN watchlist_stocks ws ON sh.symbol = ws.symbol
                    JOIN watchlists w ON ws.watchlist_id = w.id
                    WHERE w.name = ? AND w.is_system = 1
                    GROUP BY sh.symbol
                    HAVING n_days >= ?
                    ORDER BY sh.symbol
                """
                rows = conn.execute(query, (sector_filter, min_days)).fetchall()
            else:
                query = """
                    SELECT symbol, COUNT(DISTINCT scan_date) as n_days
                    FROM screener_history
                    GROUP BY symbol
                    HAVING n_days >= ?
                    ORDER BY symbol
                """
                rows = conn.execute(query, (min_days,)).fetchall()
            
            return [row['symbol'] for row in rows]
        finally:
            conn.close()
    
    def get_date_range(self) -> Tuple[str, str]:
        """Get earliest and latest scan dates in the database."""
        conn = self._get_connection()
        try:
            row = conn.execute("""
                SELECT MIN(scan_date) as min_date, MAX(scan_date) as max_date
                FROM screener_history
            """).fetchone()
            return (row['min_date'] or '', row['max_date'] or '')
        finally:
            conn.close()
    
    def load_snapshots(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> List[Dict]:
        """
        Load indicator snapshots for scoring replay.
        
        Uses a single bulk SQL query for all symbols instead of
        per-symbol queries (N queries → 1 query).
        
        Joins screener_indicators_history with market_structure_history
        and screener_history to create complete indicator dicts.
        
        Also loads real industry_flow_5d_trend from industry_flow_history
        via sector-symbol mapping (instead of hardcoding to 0).
        
        Args:
            symbols: List of stock symbols
            start_date: Start date (YYYY-MM-DD), None = all data
            end_date: End date (YYYY-MM-DD), None = all data
            
        Returns:
            List of snapshot dicts, each containing:
            - symbol, date, close, prev_close, indicators dict,
              rs_ibd, mansfield_rs, mansfield_slope
        """
        if not symbols:
            return []
        
        conn = self._get_connection()
        try:
            # Pre-load sector-symbol mapping and flow_5d_trend lookup
            sector_map = self._load_sector_map(conn)
            flow_trend_lookup = self._load_flow_trend_lookup(
                conn, start_date, end_date
            )
            
            return self._load_snapshots_bulk(
                conn, symbols, start_date, end_date,
                sector_map=sector_map,
                flow_trend_lookup=flow_trend_lookup,
            )
        finally:
            conn.close()
    
    def _load_sector_map(self, conn: sqlite3.Connection) -> Dict[str, str]:
        """Build symbol → sector name mapping from watchlist_stocks."""
        import logging
        logger = logging.getLogger(__name__)
        try:
            rows = conn.execute("""
                SELECT ws.symbol, w.name as sector
                FROM watchlist_stocks ws
                JOIN watchlists w ON ws.watchlist_id = w.id
                WHERE w.is_system = 1
            """).fetchall()
            return {row['symbol']: row['sector'] for row in rows}
        except sqlite3.OperationalError as e:
            logger.warning("Sector map unavailable: %s", e)
            return {}
        except Exception as e:
            logger.error("Unexpected error loading sector map: %s", e, exc_info=True)
            return {}
    
    def _load_flow_trend_lookup(
        self,
        conn: sqlite3.Connection,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[Tuple[str, str], float]:
        """Build (sector, date) → flow_5d_trend lookup from industry_flow_history."""
        try:
            date_filter = ""
            params: List[Any] = []
            
            if start_date:
                date_filter += " WHERE flow_date >= ?"
                params.append(start_date)
            if end_date:
                date_filter += " AND flow_date <= ?" if date_filter else " WHERE flow_date <= ?"
                params.append(end_date)
            
            query = f"""
                SELECT sector, flow_date, flow_5d_trend
                FROM industry_flow_history
                {date_filter}
            """
            rows = conn.execute(query, params).fetchall()
            return {
                (row['sector'], row['flow_date']): row['flow_5d_trend'] or 0
                for row in rows
            }
        except sqlite3.OperationalError as e:
            import logging
            logging.getLogger(__name__).warning(
                "industry_flow_history table unavailable: %s. "
                "Industry flow_5d_trend will default to 0 for all stocks.",
                e,
            )
            return {}
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(
                "Unexpected error loading industry flow data: %s. "
                "Industry flow_5d_trend will default to 0 for all stocks.",
                e,
                exc_info=True,
            )
            return {}
    
    def _load_snapshots_bulk(
        self,
        conn: sqlite3.Connection,
        symbols: List[str],
        start_date: Optional[str],
        end_date: Optional[str],
        sector_map: Optional[Dict[str, str]] = None,
        flow_trend_lookup: Optional[Dict[Tuple[str, str], float]] = None,
    ) -> List[Dict]:
        """Load snapshots for all symbols in a single bulk query."""
        # Build date filter
        date_filter = ""
        params = list(symbols)
        
        if start_date:
            date_filter += " AND si.scan_date >= ?"
            params.append(start_date)
        if end_date:
            date_filter += " AND si.scan_date <= ?"
            params.append(end_date)
        
        placeholders = ','.join('?' * len(symbols))

        si_columns = self._get_table_columns(conn, 'screener_indicators_history')
        ms_columns = self._get_table_columns(conn, 'market_structure_history')
        
        # Single bulk query for ALL symbols
        select_parts = [
            "si.symbol",
            "si.scan_date",
            "si.close",
            "si.open",
            "si.high",
            "si.low",
            "si.rsi",
            "si.mfi",
            "si.adx",
            "si.plus_di",
            "si.minus_di",
            "si.atr_pct",
            "si.volume_ratio",
            self._optional_select('si', 'volume_ratio_3d_avg', si_columns),
            "si.clv",
            "si.macd_histogram",
            self._optional_select('si', 'rsi_divergence', si_columns),
            "si.vwap",
            "si.relative_strength",
            "si.distance_to_resistance",
            "si.risk_reward",
            "si.market_regime",
            "ms.poc",
            "ms.poc_slope",
            "ms.vah",
            "ms.val",
            self._optional_select('ms', 'lvn_zones', ms_columns),
            "ms.z_score_poc",
            "ms.z_score_vah",
            "ms.z_score_val",
            "ms.extension_direction",
            "ms.msb_type",
            "ms.structure_bias",
            "ms.current_zone",
            "ms.zone_test_score",
            "ms.sweep_type",
            "ms.sweep_confirmed",
            "ms.vcp_detected",
            "ms.vcp_confidence",
            "ms.vcp_pivot_price",
            self._optional_select('ms', 'vcp_tightness_last', ms_columns),
            "ms.pocket_pivot_detected",
            "ms.pocket_pivot_confidence",
            "ms.stage",
            "ms.stage_name",
            "ms.stage_confidence",
            "ms.stage_transition_signal",
            "ms.stage_confirmed",
            "ms.stage_confirmation_days",
            "ms.stage_probabilities",
            "ms.fib_direction",
            "ms.fib_zone",
            "ms.fib_confluence_score",
            "ms.fib_support",
            "ms.fib_resistance",
            "COALESCE(sh.signal, '') as signal",
            "sh.rs_ibd",
            "sh.mansfield_rs",
            "sh.mansfield_slope",
            "sh.industry_flow",
            "COALESCE(sh.candlestick_score, 50.0) as candlestick_score",
        ]
        query = f"""
            SELECT 
                {', '.join(select_parts)}
            FROM screener_indicators_history si
            LEFT JOIN market_structure_history ms 
                ON si.symbol = ms.symbol AND si.scan_date = ms.scan_date
            LEFT JOIN screener_history sh
                ON si.symbol = sh.symbol AND si.scan_date = sh.scan_date
            WHERE si.symbol IN ({placeholders}){date_filter}
            ORDER BY si.symbol, si.scan_date ASC
        """
        
        rows = conn.execute(query, params).fetchall()
        
        if not rows:
            return []
        
        snapshots = []
        # Track prev_close per symbol (since results are ordered by symbol, date)
        prev_close_by_symbol = {}
        signal_history_by_symbol: Dict[str, List[str]] = {}
        _sector_map = sector_map or {}
        _flow_lookup = flow_trend_lookup or {}

        from core.data.signal_classifier import compute_hysteresis_features
        
        for row in rows:
            row_dict = dict(row)
            symbol = row_dict['symbol']
            close = row_dict['close'] or 0
            scan_date = row_dict['scan_date']

            recent_signal_history = list(
                reversed(signal_history_by_symbol.get(symbol, [])[-6:])
            )
            derived_previous_signal = recent_signal_history[0] if recent_signal_history else ''
            derived_signal_age, derived_flip_count = compute_hysteresis_features(
                recent_signal_history
            )
            row_dict['previous_signal'] = derived_previous_signal
            row_dict['signal_age'] = derived_signal_age
            row_dict['flip_count_5bar'] = derived_flip_count
            
            # Resolve real flow_5d_trend via sector-symbol mapping
            sector = _sector_map.get(symbol)
            flow_5d_trend = 0
            if sector:
                flow_5d_trend = _flow_lookup.get((sector, scan_date), 0)
            
            # Build indicators dict (same format as screener pipeline)
            indicators = self._build_indicators_dict(
                row_dict, flow_5d_trend=flow_5d_trend
            )
            
            prev_close = prev_close_by_symbol.get(symbol)
            price_change_pct = 0.0
            if prev_close and prev_close != 0:
                price_change_pct = (close - prev_close) / prev_close * 100
            indicators['price_change_pct'] = price_change_pct
            
            snapshot = {
                'symbol': symbol,
                'date': scan_date,
                'close': close,
                'open': row_dict.get('open') or None,
                'high': row_dict.get('high') or None,
                'low': row_dict.get('low') or None,
                'prev_close': prev_close or close,
                'indicators': indicators,
                'rs_ibd': row_dict.get('rs_ibd', 50) or 50,
                'mansfield_rs': row_dict.get('mansfield_rs', 0.0) or 0.0,
                'mansfield_slope': row_dict.get('mansfield_slope', 0.0) or 0.0,
            }
            snapshots.append(snapshot)
            prev_close_by_symbol[symbol] = close
            signal_history_by_symbol.setdefault(symbol, []).append(
                row_dict.get('signal') or ''
            )
        
        return snapshots
    
    def _load_symbol_snapshots(
        self,
        conn: sqlite3.Connection,
        symbol: str,
        start_date: Optional[str],
        end_date: Optional[str]
    ) -> List[Dict]:
        """Load snapshots for a single symbol (legacy, kept for compatibility)."""
        return self._load_snapshots_bulk(
            conn, [symbol], start_date, end_date
        )
    
    def _build_indicators_dict(
        self, row: Dict, flow_5d_trend: float = 0,
    ) -> Dict:
        """
        Build indicators dict from DB row, matching the format 
        expected by score_functions and penalty_reward modules.
        """
        # Parse stage probabilities JSON
        stage_probs = None
        if row.get('stage_probabilities'):
            try:
                stage_probs = json.loads(row['stage_probabilities'])
                stage_probs = {int(k): v for k, v in stage_probs.items()}
            except (json.JSONDecodeError, ValueError):
                pass

        lvn_zones = self._parse_lvn_zones(row.get('lvn_zones'))
        volume_ratio_3d_avg = row.get('volume_ratio_3d_avg')
        if volume_ratio_3d_avg is None:
            volume_ratio_3d_avg = row.get('volume_ratio', 1.0) or 1.0
        
        indicators = {
            # Core oscillators
            'rsi': row.get('rsi', 50) or 50,
            'mfi': row.get('mfi', 50) or 50,
            'close': row.get('close', 0) or 0,
            
            # Trend strength
            'adx': row.get('adx', 0) or 0,
            'plus_di': row.get('plus_di', 0) or 0,
            'minus_di': row.get('minus_di', 0) or 0,
            
            # Volatility
            'atr_pct': row.get('atr_pct', 2.0) or 2.0,
            
            # Volume
            'volume_ratio': row.get('volume_ratio', 1.0) or 1.0,
            'clv': row.get('clv', 0) or 0,
            
            # MACD
            'macd_histogram': row.get('macd_histogram', 0) or 0,
            
            # VWAP & RS
            'vwap': row.get('vwap', 0) or 0,
            'relative_strength': row.get('relative_strength', 0) or 0,
            'distance_to_resistance': row.get('distance_to_resistance', 0) or 0,
            'risk_reward_ratio': row.get('risk_reward', 0) or 0,
            
            # Volume Profile
            'poc': row.get('poc', 0) or 0,
            'poc_slope': row.get('poc_slope', 0) or 0,
            'vah': row.get('vah', 0) or 0,
            'val': row.get('val', 0) or 0,
            'lvn_zones': lvn_zones,
            
            # Z-Scores
            'z_score_poc': row.get('z_score_poc', 0) or 0,
            'z_score_vah': row.get('z_score_vah', 0) or 0,
            'z_score_val': row.get('z_score_val', 0) or 0,
            'extension_direction': row.get('extension_direction', 'NEUTRAL') or 'NEUTRAL',
            
            # Market Structure
            'msb_type': row.get('msb_type', 'NONE') or 'NONE',
            'structure_bias': row.get('structure_bias', 'NEUTRAL') or 'NEUTRAL',
            'current_zone': row.get('current_zone', 'NEUTRAL') or 'NEUTRAL',
            'zone_test_score': row.get('zone_test_score', 50) or 50,
            'sweep_type': row.get('sweep_type', 'NONE') or 'NONE',
            'sweep_confirmed': bool(row.get('sweep_confirmed', 0)),
            
            # VCP / Pocket Pivot
            'vcp_detected': bool(row.get('vcp_detected', 0)),
            'vcp_confidence': row.get('vcp_confidence', 0) or 0,
            'vcp_pivot_price': row.get('vcp_pivot_price', 0) or 0,
            'pocket_pivot_detected': bool(row.get('pocket_pivot_detected', 0)),
            'pocket_pivot_confidence': row.get('pocket_pivot_confidence', 0) or 0,
            
            # Stage Analysis
            'stage': row.get('stage', 0) or 0,
            'stage_name': row.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
            'stage_confidence': row.get('stage_confidence', 0) or 0,
            'stage_transition_signal': row.get('stage_transition_signal', '') or '',
            'stage_confirmed': bool(row.get('stage_confirmed', 0)),
            'stage_confirmation_days': row.get('stage_confirmation_days', 0) or 0,
            'stage_probabilities': stage_probs,
            
            # Industry (from screener_history)
            'industry_flow': row.get('industry_flow', 0) or 0,
            
            # Pre-computed candlestick score (from screener_history)
            'candlestick_score': row.get('candlestick_score', 50.0) or 50.0,

            # Signal hysteresis context (derived from screener_history signal sequence)
            'previous_signal': row.get('previous_signal', '') or '',
            'signal_age': int(row.get('signal_age', 0) or 0),
            'flip_count_5bar': int(row.get('flip_count_5bar', 0) or 0),
            
            # Fibonacci levels (from market_structure_history, v2.9)
            'fib_direction': row.get('fib_direction', 'NEUTRAL') or 'NEUTRAL',
            'fib_zone': row.get('fib_zone', 'NEUTRAL') or 'NEUTRAL',
            'fib_confluence_score': row.get('fib_confluence_score', 0) or 0,
            'fib_support': row.get('fib_support', 0) or 0,
            'fib_resistance': row.get('fib_resistance', 0) or 0,
            
            # Replay/runtime fields
            'volume_ratio_3d_avg': volume_ratio_3d_avg,
            'rsi_divergence': row.get('rsi_divergence', 'NONE') or 'NONE',
            'vcp_tightness_last': (
                100.0 if row.get('vcp_tightness_last') is None
                else row.get('vcp_tightness_last')
            ),
            'industry_flow_5d_trend': flow_5d_trend,
        }
        
        return indicators
    
    def load_industry_flow(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load industry flow history for sector context.
        
        Returns:
            DataFrame with columns: sector, flow_date, net_mf, volume_surge, 
            price_roc_5d, flow_5d_trend, signal
        """
        conn = self._get_connection()
        try:
            date_filter = ""
            params = []
            
            if start_date:
                date_filter += " WHERE flow_date >= ?"
                params.append(start_date)
            if end_date:
                date_filter += " AND flow_date <= ?" if date_filter else " WHERE flow_date <= ?"
                params.append(end_date)
            
            query = f"""
                SELECT sector, flow_date, net_mf, volume_surge, 
                       price_roc_5d, flow_5d_trend, signal
                FROM industry_flow_history
                {date_filter}
                ORDER BY flow_date, sector
            """
            
            df = pd.read_sql_query(query, conn, params=params)
            return df
        finally:
            conn.close()
    
    def load_radar_history(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load market radar history for regime context.
        
        Returns:
            DataFrame with market state, breadth, regime data per date.
        """
        conn = self._get_connection()
        try:
            date_filter = ""
            params = []
            
            if start_date:
                date_filter += " WHERE scan_date >= ?"
                params.append(start_date)
            if end_date:
                date_filter += " AND scan_date <= ?" if date_filter else " WHERE scan_date <= ?"
                params.append(end_date)
            
            query = f"""
                SELECT scan_date, combined_score, market_state, signal_score,
                       rs_score, sector_score, confidence, regime,
                       regime_confidence, total_stocks, bullish_pct, bearish_pct,
                       avg_atr_pct, rotation_phase
                FROM radar_history
                {date_filter}
                ORDER BY scan_date
            """
            
            df = pd.read_sql_query(query, conn, params=params)
            return df
        finally:
            conn.close()
    
    def load_screener_scores(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load historical screener scores (for baseline comparison).
        
        Returns:
            DataFrame with symbol, scan_date, total_score, signal, etc.
        """
        conn = self._get_connection()
        try:
            placeholders = ','.join('?' * len(symbols))
            params = list(symbols)
            
            date_filter = ""
            if start_date:
                date_filter += " AND scan_date >= ?"
                params.append(start_date)
            if end_date:
                date_filter += " AND scan_date <= ?"
                params.append(end_date)
            
            query = f"""
                SELECT symbol, scan_date as date, total_score, 
                       trend_score, momentum_score, volume_score, volatility_score,
                       signal, rs_ibd, mansfield_rs, leader_status,
                       p_bullish, p_neutral, p_bearish, signal_confidence,
                       entry_zone_score, industry_flow
                FROM screener_history
                WHERE symbol IN ({placeholders}){date_filter}
                ORDER BY symbol, scan_date
            """
            
            df = pd.read_sql_query(query, conn, params=params)
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            return df
        finally:
            conn.close()
    
    def get_data_summary(self) -> Dict:
        """Get summary statistics about available data."""
        conn = self._get_connection()
        try:
            # Screener history stats
            sh = conn.execute("""
                SELECT COUNT(DISTINCT symbol) as n_symbols,
                       COUNT(*) as n_records,
                       MIN(scan_date) as min_date,
                       MAX(scan_date) as max_date,
                       COUNT(DISTINCT scan_date) as n_days
                FROM screener_history
            """).fetchone()
            
            # Indicators history stats
            si = conn.execute("""
                SELECT COUNT(*) as n_records,
                       COUNT(DISTINCT symbol) as n_symbols
                FROM screener_indicators_history
            """).fetchone()
            
            # Market structure stats
            ms = conn.execute("""
                SELECT COUNT(*) as n_records,
                       COUNT(DISTINCT symbol) as n_symbols
                FROM market_structure_history
            """).fetchone()
            
            return {
                'screener_history': {
                    'n_symbols': sh['n_symbols'],
                    'n_records': sh['n_records'],
                    'date_range': f"{sh['min_date']} to {sh['max_date']}",
                    'n_days': sh['n_days'],
                },
                'indicators_history': {
                    'n_records': si['n_records'],
                    'n_symbols': si['n_symbols'],
                },
                'market_structure': {
                    'n_records': ms['n_records'],
                    'n_symbols': ms['n_symbols'],
                },
            }
        finally:
            conn.close()
