#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Database Manager - Quản lý SQLite cho lịch sử chat
"""

import sqlite3
import json
import yaml
import threading
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple
from contextlib import contextmanager

from utils.logger import LoggerMixin
from utils.paths import DB_PATH, DB_DIR


class DatabaseManager(LoggerMixin):
    """Quản lý database SQLite cho ứng dụng"""
    
    def __init__(self, db_path: Optional[Path] = None):
        """
        Khởi tạo database manager
        
        Args:
            db_path: Đường dẫn file database (mặc định từ config)
        """
        self.db_path = db_path or DB_PATH
        self._init_database()
        self.logger.info(f"Database đã khởi tạo tại: {self.db_path}")
    
    def _init_database(self):
        """Khởi tạo database với schema"""
        schema_path = DB_DIR / "schema.sql"
        industry_flow_schema = DB_DIR / "industry_flow.sql"
        indicators_schema = DB_DIR / "indicators_history.sql"
        
        with self._get_connection() as conn:
            if schema_path.exists():
                with open(schema_path, 'r', encoding='utf-8') as f:
                    conn.executescript(f.read())
            
            # Load industry flow schema
            if industry_flow_schema.exists():
                with open(industry_flow_schema, 'r', encoding='utf-8') as f:
                    conn.executescript(f.read())
            
            # Load indicators schema
            if indicators_schema.exists():
                with open(indicators_schema, 'r', encoding='utf-8') as f:
                    conn.executescript(f.read())
            
            # Load radar history schema (v2.0)
            radar_history_schema = DB_DIR / "radar_history.sql"
            if radar_history_schema.exists():
                with open(radar_history_schema, 'r', encoding='utf-8') as f:
                    conn.executescript(f.read())
            
            # Migration: Thêm cột rs_ibd và mansfield_rs nếu chưa có
            self._migrate_screener_history_rs_columns(conn)
            
            # Migration: Thêm cột decision_layer_data vào messages
            self._migrate_decision_layer_column(conn)
            
            # Migration: Thêm cột leader và breakout
            self._migrate_leader_breakout_columns(conn)
            
            # Migration: Thêm cột breakout_signal_type
            self._migrate_breakout_signal_type_column(conn)
            
            # Migration: Thêm cột VCP/Pivot vào market_structure_history
            self._migrate_vcp_pivot_columns(conn)
            self._migrate_vcp_tightness_column(conn)
            
            # Migration: Thêm cột pre_breakout vào screener_history
            self._migrate_pre_breakout_columns(conn)
            
            # Migration: Thêm cột avg_atr_pct, rotation_phase vào radar_history (v2.1)
            self._migrate_radar_history_v21_columns(conn)
            
            # Migration: Thêm cột industry_flow, entry metrics vào screener_history
            self._migrate_entry_industry_columns(conn)
            
            # Migration: Thêm cột candlestick_score vào screener_history
            self._migrate_candlestick_column(conn)

            # Migration: Thêm replay-only indicators vào screener_indicators_history
            self._migrate_replay_indicator_columns(conn)

            # Migration: Thêm cột LVN zones vào market_structure_history
            self._migrate_lvn_zones_column(conn)
            
            # Migration: Thêm cột index_change_pct vào radar_history (v2.2)
            self._migrate_radar_history_index_change(conn)
            
            # Migration: Thêm cột Fibonacci vào market_structure_history (v2.9)
            self._migrate_fibonacci_columns(conn)

    
    @contextmanager
    def _get_connection(self):
        """Context manager cho database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            self.logger.error(f"Database error: {e}")
            raise
        finally:
            conn.close()
    
    def _migrate_screener_history_rs_columns(self, conn):
        """Migration: Thêm cột rs_ibd, mansfield_rs, mansfield_slope vào bảng screener_history nếu chưa có"""
        try:
            # Kiểm tra cột rs_ibd đã tồn tại chưa
            cursor = conn.execute("PRAGMA table_info(screener_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'rs_ibd' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN rs_ibd INTEGER DEFAULT 50")
                self.logger.info("Đã thêm cột rs_ibd vào screener_history")
            
            if 'mansfield_rs' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN mansfield_rs REAL DEFAULT 0")
                self.logger.info("Đã thêm cột mansfield_rs vào screener_history")
            
            if 'mansfield_slope' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN mansfield_slope REAL DEFAULT 0")
                self.logger.info("Đã thêm cột mansfield_slope vào screener_history")
                
        except Exception as e:
            self.logger.warning(f"Migration RS columns: {e}")
    
    def _migrate_leader_breakout_columns(self, conn):
        """Migration: Thêm các cột leader_status, leadership_score, is_early_breakout, breakout_confidence"""
        try:
            cursor = conn.execute("PRAGMA table_info(screener_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'leader_status' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN leader_status TEXT DEFAULT 'NEUTRAL'")
                self.logger.info("Đã thêm cột leader_status vào screener_history")
            
            if 'leadership_score' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN leadership_score REAL DEFAULT 0")
                self.logger.info("Đã thêm cột leadership_score vào screener_history")
            
            if 'is_early_breakout' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN is_early_breakout INTEGER DEFAULT 0")
                self.logger.info("Đã thêm cột is_early_breakout vào screener_history")
            
            if 'breakout_confidence' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN breakout_confidence REAL DEFAULT 0")
                self.logger.info("Đã thêm cột breakout_confidence vào screener_history")
                
        except Exception as e:
            self.logger.warning(f"Migration leader/breakout columns: {e}")
    
    def _migrate_breakout_signal_type_column(self, conn):
        """Migration: Thêm cột breakout_signal_type vào screener_history"""
        try:
            cursor = conn.execute("PRAGMA table_info(screener_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'breakout_signal_type' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN breakout_signal_type TEXT DEFAULT 'NONE'")
                self.logger.info("Đã thêm cột breakout_signal_type vào screener_history")
        except Exception as e:
            self.logger.warning(f"Migration breakout_signal_type column: {e}")
    
    def _migrate_vcp_pivot_columns(self, conn):
        """Migration: Thêm các cột VCP/Pivot vào market_structure_history"""
        try:
            cursor = conn.execute("PRAGMA table_info(market_structure_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'vcp_detected' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN vcp_detected INTEGER DEFAULT 0")
                self.logger.info("Đã thêm cột vcp_detected vào market_structure_history")
            
            if 'vcp_confidence' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN vcp_confidence REAL DEFAULT 0")
                self.logger.info("Đã thêm cột vcp_confidence vào market_structure_history")
            
            if 'vcp_pivot_price' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN vcp_pivot_price REAL DEFAULT 0")
                self.logger.info("Đã thêm cột vcp_pivot_price vào market_structure_history")
            
            if 'pocket_pivot_detected' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN pocket_pivot_detected INTEGER DEFAULT 0")
                self.logger.info("Đã thêm cột pocket_pivot_detected vào market_structure_history")
            
            if 'pocket_pivot_confidence' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN pocket_pivot_confidence REAL DEFAULT 0")
                self.logger.info("Đã thêm cột pocket_pivot_confidence vào market_structure_history")
            
            # Stage Analysis columns
            if 'stage' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN stage INTEGER DEFAULT 0")
                self.logger.info("Đã thêm cột stage vào market_structure_history")
            
            if 'stage_name' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN stage_name TEXT DEFAULT 'UNKNOWN'")
                self.logger.info("Đã thêm cột stage_name vào market_structure_history")
            
            if 'stage_confidence' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN stage_confidence REAL DEFAULT 0")
                self.logger.info("Đã thêm cột stage_confidence vào market_structure_history")
            
            if 'stage_transition_signal' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN stage_transition_signal TEXT DEFAULT ''")
                self.logger.info("Đã thêm cột stage_transition_signal vào market_structure_history")
            
            # Stage Analysis Whipsaw Prevention columns (v2.7)
            if 'stage_confirmed' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN stage_confirmed INTEGER DEFAULT 0")
                self.logger.info("Đã thêm cột stage_confirmed vào market_structure_history")
            
            if 'stage_confirmation_days' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN stage_confirmation_days INTEGER DEFAULT 0")
                self.logger.info("Đã thêm cột stage_confirmation_days vào market_structure_history")
            
            # Stage Probabilities (v2.8) - JSON format {1: prob, 2: prob, 3: prob, 4: prob}
            if 'stage_probabilities' not in columns:
                conn.execute("ALTER TABLE market_structure_history ADD COLUMN stage_probabilities TEXT DEFAULT NULL")
                self.logger.info("Đã thêm cột stage_probabilities vào market_structure_history")
        except Exception as e:
            self.logger.warning(f"Migration VCP/Pivot columns: {e}")
    
    def _migrate_vcp_tightness_column(self, conn):
        """Migration: add vcp_tightness_last to market_structure_history."""
        try:
            cursor = conn.execute("PRAGMA table_info(market_structure_history)")
            columns = [row['name'] for row in cursor.fetchall()]

            if 'vcp_tightness_last' not in columns:
                conn.execute(
                    "ALTER TABLE market_structure_history "
                    "ADD COLUMN vcp_tightness_last REAL DEFAULT 100"
                )
                self.logger.info("Added vcp_tightness_last to market_structure_history")
        except Exception as e:
            self.logger.warning(f"Migration vcp_tightness_last column: {e}")

    def _migrate_decision_layer_column(self, conn):
        """Migration: Thêm cột decision_layer_data vào bảng messages nếu chưa có"""
        try:
            cursor = conn.execute("PRAGMA table_info(messages)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'decision_layer_data' not in columns:
                conn.execute("ALTER TABLE messages ADD COLUMN decision_layer_data TEXT")
                self.logger.info("Migration: Đã thêm cột decision_layer_data vào messages")
        except Exception as e:
            self.logger.warning(f"Migration decision_layer_column: {e}")
    
    def _migrate_pre_breakout_columns(self, conn):
        """Migration: Thêm các cột Pre-Breakout vào screener_history"""
        try:
            cursor = conn.execute("PRAGMA table_info(screener_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'pre_breakout_stage' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN pre_breakout_stage TEXT DEFAULT 'NONE'")
                self.logger.info("Đã thêm cột pre_breakout_stage vào screener_history")
            
            if 'pre_breakout_confidence' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN pre_breakout_confidence REAL DEFAULT 0")
                self.logger.info("Đã thêm cột pre_breakout_confidence vào screener_history")
            
            if 'pre_breakout_days_estimate' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN pre_breakout_days_estimate INTEGER DEFAULT -1")
                self.logger.info("Đã thêm cột pre_breakout_days_estimate vào screener_history")
        except Exception as e:
            self.logger.warning(f"Migration pre_breakout columns: {e}")
    
    def _migrate_radar_history_v21_columns(self, conn):
        """Migration: Thêm cột avg_atr_pct, rotation_phase, rotation_phase_confidence vào radar_history"""
        try:
            cursor = conn.execute("PRAGMA table_info(radar_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'avg_atr_pct' not in columns:
                conn.execute("ALTER TABLE radar_history ADD COLUMN avg_atr_pct REAL DEFAULT 0")
                self.logger.info("Đã thêm cột avg_atr_pct vào radar_history")
            
            if 'rotation_phase' not in columns:
                conn.execute("ALTER TABLE radar_history ADD COLUMN rotation_phase TEXT DEFAULT 'UNKNOWN'")
                self.logger.info("Đã thêm cột rotation_phase vào radar_history")
            
            if 'rotation_phase_confidence' not in columns:
                conn.execute("ALTER TABLE radar_history ADD COLUMN rotation_phase_confidence INTEGER DEFAULT 0")
                self.logger.info("Đã thêm cột rotation_phase_confidence vào radar_history")
        except Exception as e:
            self.logger.warning(f"Migration radar_history v2.1 columns: {e}")
    
    def _migrate_entry_industry_columns(self, conn):
        """Migration: Thêm cột industry_flow, entry_zone_score, is_pullback_entry, pullback_quality, pullback_type vào screener_history"""
        try:
            cursor = conn.execute("PRAGMA table_info(screener_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'industry_flow' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN industry_flow REAL DEFAULT 0")
                self.logger.info("Đã thêm cột industry_flow vào screener_history")
            
            if 'entry_zone_score' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN entry_zone_score REAL DEFAULT 0")
                self.logger.info("Đã thêm cột entry_zone_score vào screener_history")
            
            if 'is_pullback_entry' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN is_pullback_entry INTEGER DEFAULT 0")
                self.logger.info("Đã thêm cột is_pullback_entry vào screener_history")
            
            if 'pullback_quality' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN pullback_quality REAL DEFAULT 0")
                self.logger.info("Đã thêm cột pullback_quality vào screener_history")
            
            if 'pullback_type' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN pullback_type TEXT DEFAULT 'NONE'")
                self.logger.info("Đã thêm cột pullback_type vào screener_history")
            
            if 'p_bullish' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN p_bullish REAL DEFAULT 0")
                self.logger.info("Đã thêm cột p_bullish vào screener_history")
            
            if 'p_neutral' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN p_neutral REAL DEFAULT 0")
                self.logger.info("Đã thêm cột p_neutral vào screener_history")
            
            if 'p_bearish' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN p_bearish REAL DEFAULT 0")
                self.logger.info("Đã thêm cột p_bearish vào screener_history")
            
            if 'signal_confidence' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN signal_confidence REAL DEFAULT 0")
                self.logger.info("Đã thêm cột signal_confidence vào screener_history")
        except Exception as e:
            self.logger.warning(f"Migration entry/industry columns: {e}")
    
    def _migrate_candlestick_column(self, conn):
        """Migration: Thêm cột candlestick_score vào screener_history"""
        try:
            cursor = conn.execute("PRAGMA table_info(screener_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'candlestick_score' not in columns:
                conn.execute("ALTER TABLE screener_history ADD COLUMN candlestick_score REAL DEFAULT 0")
                self.logger.info("Đã thêm cột candlestick_score vào screener_history")
        except Exception as e:
            self.logger.warning(f"Migration candlestick column: {e}")
    
    def _migrate_replay_indicator_columns(self, conn):
        """Migration: ThÃªm cÃ¡c chá»‰ bÃ¡o replay vÃ o screener_indicators_history."""
        try:
            cursor = conn.execute("PRAGMA table_info(screener_indicators_history)")
            columns = [row['name'] for row in cursor.fetchall()]

            if 'volume_ratio_3d_avg' not in columns:
                conn.execute(
                    "ALTER TABLE screener_indicators_history "
                    "ADD COLUMN volume_ratio_3d_avg REAL DEFAULT NULL"
                )
                self.logger.info(
                    "ÄÃ£ thÃªm cá»™t volume_ratio_3d_avg vÃ o screener_indicators_history"
                )

            if 'rsi_divergence' not in columns:
                conn.execute(
                    "ALTER TABLE screener_indicators_history "
                    "ADD COLUMN rsi_divergence TEXT DEFAULT 'NONE'"
                )
                self.logger.info(
                    "ÄÃ£ thÃªm cá»™t rsi_divergence vÃ o screener_indicators_history"
                )
        except Exception as e:
            self.logger.warning(f"Migration replay indicator columns: {e}")

    def _migrate_lvn_zones_column(self, conn):
        """Migration: ThÃªm cột lvn_zones vÃ o market_structure_history."""
        try:
            cursor = conn.execute("PRAGMA table_info(market_structure_history)")
            columns = [row['name'] for row in cursor.fetchall()]

            if 'lvn_zones' not in columns:
                conn.execute(
                    "ALTER TABLE market_structure_history "
                    "ADD COLUMN lvn_zones TEXT DEFAULT NULL"
                )
                self.logger.info(
                    "ÄÃ£ thÃªm cá»™t lvn_zones vÃ o market_structure_history"
                )
        except Exception as e:
            self.logger.warning(f"Migration lvn_zones column: {e}")

    def _migrate_radar_history_index_change(self, conn):
        """Migration: Thêm cột index_change_pct vào radar_history để lưu VNINDEX % change hàng ngày"""
        try:
            cursor = conn.execute("PRAGMA table_info(radar_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            if 'index_change_pct' not in columns:
                conn.execute("ALTER TABLE radar_history ADD COLUMN index_change_pct REAL DEFAULT NULL")
                self.logger.info("Đã thêm cột index_change_pct vào radar_history")
        except Exception as e:
            self.logger.warning(f"Migration radar_history index_change: {e}")
    
    def _migrate_fibonacci_columns(self, conn):
        """Migration v2.9: Thêm cột Fibonacci vào market_structure_history.
        
        Fixes Data Pipeline Gap: Fibonacci levels computed by 
        core.data.fibonacci were lost after screener analysis because
        save_market_structure_results lacked these columns.
        """
        try:
            cursor = conn.execute("PRAGMA table_info(market_structure_history)")
            columns = [row['name'] for row in cursor.fetchall()]
            
            fib_columns = {
                'fib_direction': "TEXT DEFAULT 'NEUTRAL'",
                'fib_zone': "TEXT DEFAULT 'NEUTRAL'",
                'fib_confluence_score': "REAL DEFAULT 0",
                'fib_support': "REAL DEFAULT 0",
                'fib_resistance': "REAL DEFAULT 0",
            }
            
            for col_name, col_def in fib_columns.items():
                if col_name not in columns:
                    conn.execute(f"ALTER TABLE market_structure_history ADD COLUMN {col_name} {col_def}")
                    self.logger.info(f"Đã thêm cột {col_name} vào market_structure_history")
        except Exception as e:
            self.logger.warning(f"Migration fibonacci columns: {e}")
    
    # ==================== SESSIONS ====================

    
    def create_session(self, symbol: str, title: Optional[str] = None) -> int:
        """
        Tạo phiên phân tích mới
        
        Args:
            symbol: Mã cổ phiếu
            title: Tiêu đề phiên (mặc định: symbol + timestamp)
            
        Returns:
            ID của phiên mới
        """
        if not title:
            title = f"{symbol} - {datetime.now().strftime('%d/%m/%Y %H:%M')}"
        
        with self._get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO sessions (symbol, title) VALUES (?, ?)",
                (symbol.upper(), title)
            )
            session_id = cursor.lastrowid
            self.logger.info(f"Tạo phiên mới: {session_id} - {symbol}")
            return session_id
    
    def get_session(self, session_id: int) -> Optional[Dict]:
        """Lấy thông tin một phiên"""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None
    
    def list_sessions(self, limit: int = 50) -> List[Dict]:
        """
        Lấy danh sách phiên, sắp xếp theo thời gian mới nhất
        
        Args:
            limit: Số phiên tối đa
            
        Returns:
            Danh sách các phiên
        """
        with self._get_connection() as conn:
            rows = conn.execute(
                """SELECT id, symbol, title, created_at, updated_at 
                   FROM sessions 
                   ORDER BY updated_at DESC 
                   LIMIT ?""",
                (limit,)
            ).fetchall()
            return [dict(row) for row in rows]
    
    def delete_session(self, session_id: int) -> bool:
        """Xóa một phiên và tất cả tin nhắn"""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self.logger.info(f"Đã xóa phiên: {session_id}")
            return True
    
    def delete_sessions_batch(self, session_ids: List[int]) -> int:
        """Xóa nhiều phiên cùng lúc
        
        Args:
            session_ids: Danh sách ID các phiên cần xóa
            
        Returns:
            Số phiên đã xóa thành công
        """
        if not session_ids:
            return 0
        
        with self._get_connection() as conn:
            placeholders = ','.join('?' * len(session_ids))
            cursor = conn.execute(
                f"DELETE FROM sessions WHERE id IN ({placeholders})",
                session_ids
            )
            deleted = cursor.rowcount
            self.logger.info(f"Đã xóa {deleted} phiên: {session_ids}")
            return deleted
    
    def update_session_time(self, session_id: int):
        """Cập nhật thời gian updated_at của phiên"""
        with self._get_connection() as conn:
            conn.execute(
                "UPDATE sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,)
            )
    
    # ==================== MESSAGES ====================
    
    def add_message(self, session_id: int, role: str, content: str, 
                   attachments: Optional[List[str]] = None,
                   decision_layer_data: Optional[Dict] = None) -> int:
        """
        Thêm tin nhắn vào phiên
        
        Args:
            session_id: ID phiên
            role: 'user' hoặc 'ai'
            content: Nội dung tin nhắn
            attachments: Danh sách đường dẫn file đính kèm
            decision_layer_data: Dict chứa method_states và confluence (cho tin nhắn AI)
            
        Returns:
            ID của tin nhắn mới
        """
        attachments_json = json.dumps(attachments) if attachments else None
        decision_layer_json = json.dumps(decision_layer_data) if decision_layer_data else None
        
        with self._get_connection() as conn:
            cursor = conn.execute(
                """INSERT INTO messages (session_id, role, content, attachments, decision_layer_data) 
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, role, content, attachments_json, decision_layer_json)
            )
            
            # Cập nhật thời gian phiên
            conn.execute(
                "UPDATE sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,)
            )
            
            return cursor.lastrowid
    
    def get_latest_decision_layer(self, session_id: int) -> Optional[Dict]:
        """
        Lấy Decision Layer mới nhất từ tin nhắn AI trong session
        
        Args:
            session_id: ID phiên
            
        Returns:
            Dict chứa method_states và confluence, hoặc None
        """
        with self._get_connection() as conn:
            row = conn.execute(
                """SELECT decision_layer_data FROM messages 
                   WHERE session_id = ? AND role = 'ai' AND decision_layer_data IS NOT NULL
                   ORDER BY created_at DESC LIMIT 1""",
                (session_id,)
            ).fetchone()
            
            if row and row['decision_layer_data']:
                try:
                    return json.loads(row['decision_layer_data'])
                except json.JSONDecodeError:
                    self.logger.warning(f"Lỗi parse decision_layer_data cho session {session_id}")
                    return None
            return None
    
    def get_session_messages(self, session_id: int) -> List[Dict]:
        """
        Lấy tất cả tin nhắn trong một phiên
        
        Args:
            session_id: ID phiên
            
        Returns:
            Danh sách tin nhắn
        """
        with self._get_connection() as conn:
            rows = conn.execute(
                """SELECT id, role, content, attachments, created_at 
                   FROM messages 
                   WHERE session_id = ? 
                   ORDER BY created_at ASC""",
                (session_id,)
            ).fetchall()
            
            messages = []
            for row in rows:
                msg = dict(row)
                # Parse attachments JSON
                if msg['attachments']:
                    msg['attachments'] = json.loads(msg['attachments'])
                messages.append(msg)
            
            return messages
    
    def get_last_messages(self, session_id: int, limit: int = 10) -> List[Dict]:
        """Lấy n tin nhắn gần nhất trong phiên"""
        with self._get_connection() as conn:
            rows = conn.execute(
                """SELECT id, role, content, attachments, created_at 
                   FROM messages 
                   WHERE session_id = ? 
                   ORDER BY created_at DESC 
                   LIMIT ?""",
                (session_id, limit)
            ).fetchall()
            
            messages = []
            for row in reversed(rows):  # Đảo ngược để có thứ tự thời gian
                msg = dict(row)
                if msg['attachments']:
                    msg['attachments'] = json.loads(msg['attachments'])
                messages.append(msg)
            
            return messages
    
    # ==================== WATCHLISTS ====================
    
    def _load_watchlist_config(self) -> Dict:
        """
        Load watchlist configuration từ config/watchlists.yaml
        
        Returns:
            Dict với keys: watchlists, sector_classification, market_indices
        """
        config_path = self._get_watchlist_yaml_path()
        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
            self.logger.info(f"Loaded YAML config from: {config_path}")
            return data
    
    def _get_watchlist_yaml_path(self) -> Path:
        """Trả về đường dẫn tới config/watchlists.yaml"""
        return Path(__file__).parent.parent / "config" / "watchlists.yaml"
    
    def save_watchlist_to_yaml(self, name: str, symbols: list):
        """
        Lưu/cập nhật một watchlist vào YAML
        
        Args:
            name: Tên watchlist
            symbols: Danh sách mã cổ phiếu
        """
        config_path = self._get_watchlist_yaml_path()
        config = self._load_watchlist_config()
        
        if 'watchlists' not in config:
            config['watchlists'] = {}
        
        # Sorted để YAML output ổn định
        config['watchlists'][name] = sorted(symbols)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
        
        self.logger.info(f"Đã lưu watchlist '{name}' ({len(symbols)} mã) vào YAML")
    
    def delete_watchlist_from_yaml(self, name: str):
        """
        Xóa một watchlist khỏi YAML
        
        Args:
            name: Tên watchlist cần xóa
        """
        config_path = self._get_watchlist_yaml_path()
        config = self._load_watchlist_config()
        
        watchlists = config.get('watchlists', {})
        if name in watchlists:
            del watchlists[name]
            
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
            
            self.logger.info(f"Đã xóa watchlist '{name}' khỏi YAML")
    
    def rename_watchlist_in_yaml(self, old_name: str, new_name: str):
        """
        Đổi tên watchlist trong YAML (giữ nguyên symbols)
        
        Args:
            old_name: Tên cũ
            new_name: Tên mới
        """
        config_path = self._get_watchlist_yaml_path()
        config = self._load_watchlist_config()
        
        watchlists = config.get('watchlists', {})
        if old_name in watchlists:
            # Giữ symbols, đổi key
            symbols = watchlists.pop(old_name)
            watchlists[new_name] = symbols
            
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
            
            self.logger.info(f"Đã đổi tên watchlist YAML: '{old_name}' → '{new_name}'")
    
    def get_watchlist_name_by_id(self, watchlist_id: int) -> Optional[str]:
        """Lấy tên watchlist từ ID"""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT name FROM watchlists WHERE id = ?", (watchlist_id,)
            ).fetchone()
            return row['name'] if row else None
    
    def seed_default_watchlists(self):
        """Tạo các danh sách mặc định từ config/watchlists.yaml"""
        config = self._load_watchlist_config()
        defaults = config.get('watchlists', {})
        
        with self._get_connection() as conn:
            for name, symbols in defaults.items():
                # Kiểm tra đã tồn tại chưa
                existing = conn.execute(
                    "SELECT id FROM watchlists WHERE name = ?", (name,)
                ).fetchone()
                
                if existing:
                    # Đã tồn tại -> Diff-based sync (chỉ thêm/xóa symbols thay đổi)
                    wl_id = existing['id']
                    
                    # Get current symbols in DB
                    current_rows = conn.execute(
                        "SELECT symbol FROM watchlist_stocks WHERE watchlist_id = ?",
                        (wl_id,)
                    ).fetchall()
                    current_symbols = set(row['symbol'] for row in current_rows)
                    target_symbols = set(s.upper() for s in symbols)
                    
                    to_add = target_symbols - current_symbols
                    to_remove = current_symbols - target_symbols
                    
                    if to_remove:
                        rm_placeholders = ','.join('?' * len(to_remove))
                        conn.execute(
                            f"DELETE FROM watchlist_stocks WHERE watchlist_id = ? AND symbol IN ({rm_placeholders})",
                            [wl_id] + list(to_remove)
                        )
                    
                    for symbol in to_add:
                        conn.execute(
                            "INSERT OR IGNORE INTO watchlist_stocks (watchlist_id, symbol) VALUES (?, ?)",
                            (wl_id, symbol)
                        )
                    
                    if to_add or to_remove:
                        self.logger.debug(f"Đã sync danh sách: {name} (+{len(to_add)}/-{len(to_remove)})")
                else:
                    # Chưa có -> Tạo mới
                    cursor = conn.execute(
                        "INSERT INTO watchlists (name, is_system) VALUES (?, 1)",
                        (name,)
                    )
                    wl_id = cursor.lastrowid
                    
                    for symbol in symbols:
                        conn.execute(
                            "INSERT OR IGNORE INTO watchlist_stocks (watchlist_id, symbol) VALUES (?, ?)",
                            (wl_id, symbol.upper())
                        )
                    self.logger.info(f"Đã tạo danh sách mặc định: {name}")
    
    def list_watchlists(self) -> List[Dict]:
        """Lấy danh sách tất cả watchlists"""
        with self._get_connection() as conn:
            rows = conn.execute(
                """SELECT w.id, w.name, w.is_system, w.created_at,
                          COUNT(ws.id) as stock_count
                   FROM watchlists w
                   LEFT JOIN watchlist_stocks ws ON w.id = ws.watchlist_id
                   GROUP BY w.id
                   ORDER BY w.is_system DESC, w.name ASC"""
            ).fetchall()
            return [dict(row) for row in rows]
    
    def create_watchlist(self, name: str) -> Optional[int]:
        """Tạo watchlist mới"""
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "INSERT INTO watchlists (name, is_system) VALUES (?, 0)",
                    (name,)
                )
                self.logger.info(f"Đã tạo watchlist: {name}")
                return cursor.lastrowid
        except Exception as e:
            self.logger.error(f"Lỗi tạo watchlist: {e}")
            return None
    
    def delete_watchlist(self, watchlist_id: int) -> bool:
        """Xóa watchlist"""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT id FROM watchlists WHERE id = ?", (watchlist_id,)
            ).fetchone()
            
            if not row:
                return False
            
            conn.execute("DELETE FROM watchlists WHERE id = ?", (watchlist_id,))
            self.logger.info(f"Đã xóa watchlist: {watchlist_id}")
            return True
    
    def rename_watchlist(self, watchlist_id: int, new_name: str) -> bool:
        """Đổi tên watchlist"""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "UPDATE watchlists SET name = ? WHERE id = ?",
                    (new_name, watchlist_id)
                )
                return True
        except Exception as e:
            self.logger.error(f"Lỗi đổi tên watchlist: {e}")
            return False
    
    def get_watchlist_stocks(self, watchlist_id: int) -> List[str]:
        """Lấy danh sách mã trong watchlist"""
        with self._get_connection() as conn:
            rows = conn.execute(
                """SELECT symbol FROM watchlist_stocks 
                   WHERE watchlist_id = ? 
                   ORDER BY symbol ASC""",
                (watchlist_id,)
            ).fetchall()
            return [row['symbol'] for row in rows]
    
    def add_stock_to_watchlist(self, watchlist_id: int, symbol: str) -> bool:
        """Thêm mã vào watchlist"""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO watchlist_stocks (watchlist_id, symbol) VALUES (?, ?)",
                    (watchlist_id, symbol.upper())
                )
                return True
        except Exception as e:
            self.logger.error(f"Lỗi thêm mã: {e}")
            return False
    
    def remove_stock_from_watchlist(self, watchlist_id: int, symbol: str) -> bool:
        """Xóa mã khỏi watchlist"""
        with self._get_connection() as conn:
            conn.execute(
                "DELETE FROM watchlist_stocks WHERE watchlist_id = ? AND symbol = ?",
                (watchlist_id, symbol.upper())
            )
            return True
    
    # ==================== SECTOR HELPERS ====================
    
    def get_sector_for_symbol(self, symbol: str) -> Optional[str]:
        """
        Tìm ngành của một mã cổ phiếu
        
        Ưu tiên ngành cụ thể hơn (BĐS Dân cư > VN30)
        Loại trừ VN30 vì đó là index, không phải sector
        
        Returns:
            Tên ngành hoặc None nếu không tìm thấy
        """
        with self._get_connection() as conn:
            # Tìm trong các watchlist không phải VN30
            rows = conn.execute("""
                SELECT w.name 
                FROM watchlists w
                JOIN watchlist_stocks ws ON w.id = ws.watchlist_id
                WHERE ws.symbol = ? AND w.name != 'VN30' AND w.is_system = 1
                ORDER BY w.name
                LIMIT 1
            """, (symbol.upper(),)).fetchone()
            return rows['name'] if rows else None
    
    def get_all_sector_watchlists(self) -> Dict[str, List[str]]:
        """
        Lấy tất cả sector watchlists (không bao gồm VN30)
        
        Returns:
            Dict mapping sector_name -> list of symbols
        """
        result = {}
        with self._get_connection() as conn:
            # Lấy tất cả system watchlists trừ VN30
            watchlists = conn.execute("""
                SELECT id, name FROM watchlists 
                WHERE is_system = 1 AND name != 'VN30'
            """).fetchall()
            
            for wl in watchlists:
                symbols = conn.execute("""
                    SELECT symbol FROM watchlist_stocks WHERE watchlist_id = ?
                """, (wl['id'],)).fetchall()
                result[wl['name']] = [s['symbol'] for s in symbols]
        
        return result
    
    def get_sector_symbols(self, sector_name: str) -> List[str]:
        """
        Lấy danh sách mã trong một ngành cụ thể
        
        Args:
            sector_name: Tên ngành (VD: 'Ngân hàng', 'BĐS Dân cư')
            
        Returns:
            List of symbols
        """
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT ws.symbol 
                FROM watchlist_stocks ws
                JOIN watchlists w ON ws.watchlist_id = w.id
                WHERE w.name = ? AND w.is_system = 1
            """, (sector_name,)).fetchall()
            return [row['symbol'] for row in rows]
    
    # ==================== SCREENER HISTORY ====================
    
    def save_screener_results(self, results: List[Any]) -> int:
        """
        Lưu kết quả screener vào lịch sử (UPSERT)
        
        Args:
            results: Danh sách StockScore objects
            
        Returns:
            Số bản ghi đã lưu
        """
        if not results:
            return 0
        
        today = datetime.now().strftime('%Y-%m-%d')
        
        with self._get_connection() as conn:
            # Build params list for executemany
            params_list = []
            for score in results:
                try:
                    scan_date = getattr(score, 'data_date', '') or today
                    params_list.append((
                        score.symbol,
                        scan_date,
                        score.total_score,
                        score.trend_score,
                        score.momentum_score,
                        score.volume_score,
                        score.volatility_score,
                        score.rs_ibd,
                        score.mansfield_rs,
                        getattr(score, 'mansfield_slope', 0.0),
                        score.signal,
                        getattr(score, 'leader_status', 'NEUTRAL'),
                        getattr(score, 'leadership_score', 0.0),
                        1 if getattr(score, 'is_early_breakout', False) else 0,
                        getattr(score, 'breakout_confidence', 0.0),
                        getattr(score, 'breakout_signal_type', 'NONE'),
                        getattr(score, 'pre_breakout_stage', 'NONE'),
                        getattr(score, 'pre_breakout_confidence', 0.0),
                        getattr(score, 'pre_breakout_days_estimate', -1),
                        getattr(score, 'industry_flow', 0.0),
                        getattr(score, 'entry_zone_score', 0.0),
                        1 if getattr(score, 'is_pullback_entry', False) else 0,
                        getattr(score, 'pullback_quality', 0.0),
                        getattr(score, 'pullback_type', 'NONE'),
                        getattr(score, 'p_bullish', 0.0),
                        getattr(score, 'p_neutral', 0.0),
                        getattr(score, 'p_bearish', 0.0),
                        getattr(score, 'signal_confidence', 0.0),
                        getattr(score, 'candlestick_score', 50.0),
                    ))
                except Exception as e:
                    self.logger.error(f"Lỗi chuẩn bị screener history cho {score.symbol}: {e}")
            
            if params_list:
                conn.executemany("""
                    INSERT INTO screener_history 
                    (symbol, scan_date, total_score, trend_score, momentum_score, 
                     volume_score, volatility_score, rs_ibd, mansfield_rs, mansfield_slope, signal,
                     leader_status, leadership_score, is_early_breakout, breakout_confidence,
                     breakout_signal_type, pre_breakout_stage, pre_breakout_confidence, pre_breakout_days_estimate,
                     industry_flow, entry_zone_score, is_pullback_entry, pullback_quality, pullback_type,
                     p_bullish, p_neutral, p_bearish, signal_confidence,
                     candlestick_score)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, scan_date) DO UPDATE SET
                        total_score = excluded.total_score,
                        trend_score = excluded.trend_score,
                        momentum_score = excluded.momentum_score,
                        volume_score = excluded.volume_score,
                        volatility_score = excluded.volatility_score,
                        rs_ibd = excluded.rs_ibd,
                        mansfield_rs = excluded.mansfield_rs,
                        mansfield_slope = excluded.mansfield_slope,
                        signal = excluded.signal,
                        leader_status = excluded.leader_status,
                        leadership_score = excluded.leadership_score,
                        is_early_breakout = excluded.is_early_breakout,
                        breakout_confidence = excluded.breakout_confidence,
                        breakout_signal_type = excluded.breakout_signal_type,
                        pre_breakout_stage = excluded.pre_breakout_stage,
                        pre_breakout_confidence = excluded.pre_breakout_confidence,
                        pre_breakout_days_estimate = excluded.pre_breakout_days_estimate,
                        industry_flow = excluded.industry_flow,
                        entry_zone_score = excluded.entry_zone_score,
                        is_pullback_entry = excluded.is_pullback_entry,
                        pullback_quality = excluded.pullback_quality,
                        pullback_type = excluded.pullback_type,
                        p_bullish = excluded.p_bullish,
                        p_neutral = excluded.p_neutral,
                        p_bearish = excluded.p_bearish,
                        signal_confidence = excluded.signal_confidence,
                        candlestick_score = excluded.candlestick_score,
                        created_at = CURRENT_TIMESTAMP
                """, params_list)
            
            saved = len(params_list)
        
        self.logger.info(f"Đã lưu {saved} kết quả screener vào lịch sử")
        return saved

    
    def save_screener_indicators(self, results: List[Any]) -> int:
        """
        Lưu các chỉ báo kỹ thuật vào bảng screener_indicators_history (UPSERT)
        
        Args:
            results: Danh sách StockScore objects
            
        Returns:
            Số bản ghi đã lưu
        """
        if not results:
            return 0
        
        fallback_date = datetime.now().strftime('%Y-%m-%d')
        
        with self._get_connection() as conn:
            params_list = []
            for score in results:
                try:
                    details = getattr(score, 'details', {}) or {}
                    params_list.append((
                        score.symbol,
                        getattr(score, 'data_date', '') or fallback_date,
                        details.get('close', 0) or 0,
                        details.get('open', 0) or 0,
                        details.get('high', 0) or 0,
                        details.get('low', 0) or 0,
                        details.get('rsi', 0) or 0,
                        details.get('mfi', 0) or 0,
                        details.get('adx', 0) or 0,
                        details.get('plus_di', 0) or 0,
                        details.get('minus_di', 0) or 0,
                        details.get('atr_pct', 0) or 0,
                        details.get('volume_ratio', 0) or 0,
                        details.get('volume_ratio_3d_avg'),
                        details.get('clv', 0) or 0,
                        details.get('macd_hist', 0) or 0,
                        details.get('rsi_divergence', 'NONE') or 'NONE',
                        details.get('vwap', 0) or 0,
                        details.get('relative_strength', 0) or 0,
                        details.get('distance_to_resistance', 0) or 0,
                        details.get('risk_reward', 0) or 0,
                        details.get('market_regime', 'N/A') or 'N/A'
                    ))
                except Exception as e:
                    self.logger.error(f"Lỗi chuẩn bị indicators cho {score.symbol}: {e}")
            
            if params_list:
                conn.executemany("""
                    INSERT INTO screener_indicators_history 
                    (symbol, scan_date, close, open, high, low, rsi, mfi, adx, plus_di, minus_di,
                     atr_pct, volume_ratio, volume_ratio_3d_avg, clv, macd_histogram, rsi_divergence, vwap,
                     relative_strength, distance_to_resistance, risk_reward, market_regime)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, scan_date) DO UPDATE SET
                        close = excluded.close,
                        open = excluded.open,
                        high = excluded.high,
                        low = excluded.low,
                        rsi = excluded.rsi,
                        mfi = excluded.mfi,
                        adx = excluded.adx,
                        plus_di = excluded.plus_di,
                        minus_di = excluded.minus_di,
                        atr_pct = excluded.atr_pct,
                        volume_ratio = excluded.volume_ratio,
                        volume_ratio_3d_avg = excluded.volume_ratio_3d_avg,
                        clv = excluded.clv,
                        macd_histogram = excluded.macd_histogram,
                        rsi_divergence = excluded.rsi_divergence,
                        vwap = excluded.vwap,
                        relative_strength = excluded.relative_strength,
                        distance_to_resistance = excluded.distance_to_resistance,
                        risk_reward = excluded.risk_reward,
                        market_regime = excluded.market_regime,
                        created_at = CURRENT_TIMESTAMP
                """, params_list)
            
            saved = len(params_list)
        
        self.logger.info(f"Đã lưu {saved} kết quả indicators vào lịch sử")
        return saved
    
    def get_score_history(self, symbol: str, days: int = 90) -> List[Dict]:
        """
        Lấy lịch sử điểm của một cổ phiếu
        
        Args:
            symbol: Mã cổ phiếu
            days: Số ngày lịch sử (mặc định 90)
            
        Returns:
            Danh sách dict với scan_date và các điểm
        """
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT scan_date, total_score, trend_score, momentum_score,
                       volume_score, volatility_score, signal
                FROM screener_history
                WHERE symbol = ?
                  AND scan_date >= date('now', ?)
                ORDER BY scan_date ASC
            """, (symbol.upper(), f'-{days} days')).fetchall()
            return [dict(row) for row in rows]
    
    def get_scores_history_multi(self, symbols: List[str], days: int = 90) -> Dict[str, List[Dict]]:
        """
        Lấy lịch sử điểm của nhiều cổ phiếu (để so sánh)
        
        Args:
            symbols: Danh sách mã cổ phiếu
            days: Số ngày lịch sử
            
        Returns:
            Dict mapping symbol -> list of score records
        """
        if not symbols:
            return {}
        
        result = {symbol.upper(): [] for symbol in symbols}
        
        with self._get_connection() as conn:
            placeholders = ','.join('?' * len(symbols))
            rows = conn.execute(f"""
                SELECT symbol, scan_date, total_score, trend_score, momentum_score,
                       volume_score, volatility_score, signal
                FROM screener_history
                WHERE symbol IN ({placeholders})
                  AND scan_date >= date('now', ?)
                ORDER BY symbol, scan_date ASC
            """, [s.upper() for s in symbols] + [f'-{days} days']).fetchall()
            
            for row in rows:
                row_dict = dict(row)
                symbol = row_dict.pop('symbol')
                result[symbol].append(row_dict)
        
        return result
    
    def batch_get_latest_signals(self, symbols: List[str]) -> Dict[str, str]:
        """
        Batch fetch latest signal for multiple symbols (one query).
        Used for signal hysteresis - avoids N+1 per-symbol DB calls in threads.
        
        Args:
            symbols: List of stock symbols
            
        Returns:
            Dict mapping symbol -> previous signal string
        """
        if not symbols:
            return {}
        with self._get_connection() as conn:
            placeholders = ','.join('?' * len(symbols))
            rows = conn.execute(f"""
                SELECT sh.symbol, sh.signal
                FROM screener_history sh
                INNER JOIN (
                    SELECT symbol, MAX(scan_date) as max_date
                    FROM screener_history
                    WHERE symbol IN ({placeholders})
                    GROUP BY symbol
                ) latest ON sh.symbol = latest.symbol AND sh.scan_date = latest.max_date
            """, [s.upper() for s in symbols]).fetchall()
            return {row['symbol']: row['signal'] for row in rows}
    
    def batch_get_recent_signals(self, symbols: List[str], n_bars: int = 6) -> Dict[str, List[str]]:
        """
        Batch fetch the most recent N signal strings per symbol from screener_history.
        Pure DB fetch — no computation logic.
        
        Args:
            symbols: List of stock symbols
            n_bars: Number of recent bars to fetch per symbol (default 6)
            
        Returns:
            Dict mapping symbol -> List[signal_str] ordered newest-first
        """
        if not symbols:
            return {}
        with self._get_connection() as conn:
            placeholders = ','.join('?' * len(symbols))
            rows = conn.execute(f"""
                SELECT symbol, signal, scan_date
                FROM screener_history
                WHERE symbol IN ({placeholders})
                ORDER BY symbol, scan_date DESC
            """, [s.upper() for s in symbols]).fetchall()
        
        result: Dict[str, List[str]] = {}
        for row in rows:
            sym = row['symbol']
            if sym not in result:
                result[sym] = []
            if len(result[sym]) < n_bars:
                result[sym].append(row['signal'])
        return result
    
    def get_latest_screener_results(self) -> tuple[List[Dict], Optional[str]]:
        """
        Lấy kết quả quét gần nhất từ database
        
        Returns:
            Tuple (danh sách kết quả, ngày quét) hoặc ([], None) nếu không có
        """
        with self._get_connection() as conn:
            # Tìm ngày quét gần nhất
            latest_date_row = conn.execute("""
                SELECT MAX(scan_date) as latest_date FROM screener_history
            """).fetchone()
            
            if not latest_date_row or not latest_date_row['latest_date']:
                return [], None
            
            latest_date = latest_date_row['latest_date']
            
            # Lấy tất cả kết quả của ngày đó
            rows = conn.execute("""
                SELECT symbol, total_score, trend_score, momentum_score,
                       volume_score, volatility_score, signal
                FROM screener_history
                WHERE scan_date = ?
                ORDER BY total_score DESC
            """, (latest_date,)).fetchall()
            
            results = [dict(row) for row in rows]
            return results, latest_date
    
    def get_latest_screener_results_by_sector(self, sector_name: Optional[str] = None) -> tuple[List[Dict], Optional[str]]:
        """
        Lấy kết quả quét gần nhất, có thể lọc theo ngành
        
        Args:
            sector_name: Tên ngành để lọc, None = tất cả
            
        Returns:
            Tuple (danh sách kết quả, ngày quét) hoặc ([], None) nếu không có
        """
        with self._get_connection() as conn:
            # Tìm ngày quét gần nhất
            latest_date_row = conn.execute("""
                SELECT MAX(scan_date) as latest_date FROM screener_history
            """).fetchone()
            
            if not latest_date_row or not latest_date_row['latest_date']:
                return [], None
            
            latest_date = latest_date_row['latest_date']
            
            if sector_name is None:
                # Lấy tất cả kết quả
                rows = conn.execute("""
                    SELECT symbol, total_score, trend_score, momentum_score,
                           volume_score, volatility_score, rs_ibd, mansfield_rs, signal
                    FROM screener_history
                    WHERE scan_date = ?
                    ORDER BY total_score DESC
                """, (latest_date,)).fetchall()
            else:
                # Lấy kết quả lọc theo ngành (JOIN với watchlist)
                rows = conn.execute("""
                    SELECT sh.symbol, sh.total_score, sh.trend_score, sh.momentum_score,
                           sh.volume_score, sh.volatility_score, sh.rs_ibd, sh.mansfield_rs, sh.signal
                    FROM screener_history sh
                    JOIN watchlist_stocks ws ON UPPER(sh.symbol) = UPPER(ws.symbol)
                    JOIN watchlists w ON ws.watchlist_id = w.id
                    WHERE sh.scan_date = ? 
                      AND w.name = ? 
                      AND w.is_system = 1
                    ORDER BY sh.total_score DESC
                """, (latest_date, sector_name)).fetchall()
            
            results = [dict(row) for row in rows]
            return results, latest_date
    
    # ==================== INDUSTRY FLOW ====================
    
    def save_industry_flow_results(self, results: Dict, flow_date: Optional[str] = None) -> int:
        """
        Lưu kết quả industry flow vào database
        
        Args:
            results: Dict[sector_name, IndustryFlowResult]
            flow_date: Last trading date (YYYY-MM-DD), None = use datetime.now()
            
        Returns:
            Số bản ghi đã lưu
        """
        if not results:
            return 0
        
        from datetime import datetime
        today = flow_date or datetime.now().strftime('%Y-%m-%d')
        saved = 0
        
        with self._get_connection() as conn:
            for sector, flow in results.items():
                try:
                    conn.execute("""
                        INSERT INTO industry_flow_history 
                        (sector, flow_date, net_mf, volume_surge, price_roc_5d, flow_5d_trend, signal)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(sector, flow_date) DO UPDATE SET
                            net_mf = excluded.net_mf,
                            volume_surge = excluded.volume_surge,
                            price_roc_5d = excluded.price_roc_5d,
                            flow_5d_trend = excluded.flow_5d_trend,
                            signal = excluded.signal,
                            created_at = CURRENT_TIMESTAMP
                    """, (
                        sector,
                        today,
                        flow.net_mf,
                        flow.volume_surge,
                        flow.price_roc_5d,
                        flow.flow_5d_trend,
                        flow.signal
                    ))
                    saved += 1
                except Exception as e:
                    self.logger.error(f"Lỗi lưu industry flow cho {sector}: {e}")
        
        self.logger.info(f"Đã lưu {saved} kết quả industry flow")
        
        # Tự động xóa dữ liệu cũ
        self.cleanup_old_industry_flow(keep_sessions=25)
        
        return saved
    
    def cleanup_old_industry_flow(self, keep_sessions: int = 25) -> int:
        """
        Xóa dữ liệu industry flow cũ hơn N phiên giao dịch gần nhất
        
        Args:
            keep_sessions: Số phiên giao dịch gần nhất cần giữ lại
            
        Returns:
            Số bản ghi đã xóa
        """
        with self._get_connection() as conn:
            # Tìm các ngày cần giữ lại (N phiên gần nhất)
            keep_dates = conn.execute("""
                SELECT DISTINCT flow_date FROM industry_flow_history
                ORDER BY flow_date DESC
                LIMIT ?
            """, (keep_sessions,)).fetchall()
            
            if len(keep_dates) < keep_sessions:
                # Chưa đủ dữ liệu để xóa
                return 0
            
            oldest_keep_date = keep_dates[-1]['flow_date']
            
            # Xóa dữ liệu cũ hơn ngày giữ lại cuối cùng
            cursor = conn.execute("""
                DELETE FROM industry_flow_history
                WHERE flow_date < ?
            """, (oldest_keep_date,))
            
            deleted = cursor.rowcount
            if deleted > 0:
                self.logger.info(f"Đã xóa {deleted} bản ghi industry flow cũ (giữ {keep_sessions} phiên gần nhất)")
            return deleted
    
    def get_industry_flow_history(self, sessions: int = 20) -> Tuple[List[Dict], List[str]]:
        """
        Lấy lịch sử Net MF của tất cả ngành trong N phiên gần nhất
        
        Args:
            sessions: Số phiên giao dịch gần nhất cần lấy
            
        Returns:
            Tuple (list of dicts với sector và net_mf data cho từng phiên, list of dates)
            Mỗi dict có format: {'sector': 'Ngân hàng', 'net_mf_0': 10.5, 'net_mf_1': 8.2, ...}
            Dates được sắp xếp từ mới nhất đến cũ nhất
        """
        with self._get_connection() as conn:
            # Lấy N ngày gần nhất có dữ liệu
            dates = conn.execute("""
                SELECT DISTINCT flow_date FROM industry_flow_history
                ORDER BY flow_date DESC
                LIMIT ?
            """, (sessions,)).fetchall()
            
            if not dates:
                return [], []
            
            date_list = [d['flow_date'] for d in dates]  # Mới nhất -> Cũ nhất
            
            # Fetch ALL data in ONE query (replaces N+1 nested loop)
            placeholders = ','.join('?' * len(date_list))
            all_data = conn.execute(f"""
                SELECT sector, flow_date, net_mf, volume_surge, price_roc_5d, flow_5d_trend, signal
                FROM industry_flow_history
                WHERE flow_date IN ({placeholders})
                ORDER BY sector, flow_date DESC
            """, date_list).fetchall()
            
            # Build date index map for O(1) lookup
            date_index = {d: i for i, d in enumerate(date_list)}
            
            # Pivot into per-sector rows
            sector_data = {}
            for row in all_data:
                sector = row['sector']
                if sector not in sector_data:
                    sector_data[sector] = {'sector': sector}
                idx = date_index.get(row['flow_date'])
                if idx is not None:
                    sector_data[sector][f'net_mf_{idx}'] = row['net_mf']
                    # Chỉ lấy các metrics khác cho phiên mới nhất (idx=0)
                    if idx == 0:
                        sector_data[sector]['volume_surge'] = row['volume_surge']
                        sector_data[sector]['price_roc_5d'] = row['price_roc_5d']
                        sector_data[sector]['flow_5d_trend'] = row['flow_5d_trend']
                        sector_data[sector]['signal'] = row['signal']
            
            # Fill missing dates with None
            for sd in sector_data.values():
                for i in range(len(date_list)):
                    sd.setdefault(f'net_mf_{i}', None)
            
            results = list(sector_data.values())
            
            # Sort by net_mf_0 (phiên mới nhất) descending
            results.sort(key=lambda x: x.get('net_mf_0') or -999, reverse=True)
            
            return results, date_list

    def get_industry_flow_history_as_of(
        self,
        flow_date: str,
        sessions: int = 20,
    ) -> Tuple[List[Dict], List[str]]:
        """
        Lấy lịch sử industry flow tính tới một phiên cụ thể (inclusive).

        Dùng cho backfill/replay để tránh future leak khi DB đã có dữ liệu
        của các phiên sau ngày đang mô phỏng.
        """
        if not flow_date:
            return [], []

        with self._get_connection() as conn:
            dates = conn.execute("""
                SELECT DISTINCT flow_date FROM industry_flow_history
                WHERE flow_date <= ?
                ORDER BY flow_date DESC
                LIMIT ?
            """, (flow_date, sessions)).fetchall()

            if not dates:
                return [], []

            date_list = [d['flow_date'] for d in dates]
            placeholders = ','.join('?' * len(date_list))
            all_data = conn.execute(f"""
                SELECT sector, flow_date, net_mf, volume_surge, price_roc_5d, flow_5d_trend, signal
                FROM industry_flow_history
                WHERE flow_date IN ({placeholders})
                ORDER BY sector, flow_date DESC
            """, date_list).fetchall()

            date_index = {d: i for i, d in enumerate(date_list)}
            sector_data = {}
            for row in all_data:
                sector = row['sector']
                if sector not in sector_data:
                    sector_data[sector] = {'sector': sector}
                idx = date_index.get(row['flow_date'])
                if idx is not None:
                    sector_data[sector][f'net_mf_{idx}'] = row['net_mf']
                    if idx == 0:
                        sector_data[sector]['volume_surge'] = row['volume_surge']
                        sector_data[sector]['price_roc_5d'] = row['price_roc_5d']
                        sector_data[sector]['flow_5d_trend'] = row['flow_5d_trend']
                        sector_data[sector]['signal'] = row['signal']

            for sd in sector_data.values():
                for i in range(len(date_list)):
                    sd.setdefault(f'net_mf_{i}', None)

            results = list(sector_data.values())
            results.sort(key=lambda x: x.get('net_mf_0') or -999, reverse=True)
            return results, date_list

    def get_industry_flow_by_date(self, flow_date: str) -> Tuple[List[Dict], Optional[str]]:
        """
        Lấy industry flow của đúng một phiên giao dịch.

        Dùng cho backfill/replay để không phụ thuộc MAX(flow_date).
        """
        if not flow_date:
            return [], None

        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT sector, net_mf, volume_surge, price_roc_5d, flow_5d_trend, signal
                FROM industry_flow_history
                WHERE flow_date = ?
                ORDER BY net_mf DESC
            """, (flow_date,)).fetchall()

            if not rows:
                return [], None

            return [dict(row) for row in rows], flow_date

    def get_latest_industry_flow(self) -> Tuple[List[Dict], Optional[str]]:
        """
        Lấy kết quả industry flow gần nhất từ database
        
        Returns:
            Tuple (danh sách kết quả, ngày) hoặc ([], None)
        """
        with self._get_connection() as conn:
            # Tìm ngày gần nhất
            latest_row = conn.execute("""
                SELECT MAX(flow_date) as latest_date FROM industry_flow_history
            """).fetchone()
            
            if not latest_row or not latest_row['latest_date']:
                return [], None
            
            latest_date = latest_row['latest_date']
            
            # Lấy tất cả kết quả của ngày đó
            rows = conn.execute("""
                SELECT sector, net_mf, volume_surge, price_roc_5d, flow_5d_trend, signal
                FROM industry_flow_history
                WHERE flow_date = ?
                ORDER BY net_mf DESC
            """, (latest_date,)).fetchall()
            
            return [dict(row) for row in rows], latest_date
    
    # ==================== MARKET STRUCTURE HISTORY ====================
    
    def save_market_structure_results(self, results: List[Any]) -> int:
        """
        Lưu kết quả market structure vào lịch sử (UPSERT)
        
        Args:
            results: Danh sách StockScore objects (có details chứa market structure data)
            
        Returns:
            Số bản ghi đã lưu
        """
        if not results:
            return 0
        
        fallback_date = datetime.now().strftime('%Y-%m-%d')
        
        with self._get_connection() as conn:
            params_list = []
            for score in results:
                try:
                    details = getattr(score, 'details', {}) or {}
                    
                    # FIX Bug #5: Read VCP/Pocket Pivot data from top-level details keys
                    # (set by market_structure.analyze() → indicators.update(struct_data))
                    # instead of fragile nested breakout_breakdown dict
                    vcp_detected = details.get('vcp_detected', False)
                    vcp_confidence = details.get('vcp_confidence', 0) or 0
                    vcp_pivot_price = details.get('vcp_pivot_price', 0) or 0
                    vcp_tightness_last = details.get('vcp_tightness_last')
                    if vcp_tightness_last is None:
                        vcp_tightness_last = 100.0
                    pocket_pivot_detected = details.get('pocket_pivot_detected', False)
                    pocket_pivot_confidence = details.get('pocket_pivot_confidence', 0) or 0
                    
                    params_list.append((
                        score.symbol,
                        getattr(score, 'data_date', '') or fallback_date,
                        details.get('poc', 0) or 0,
                        details.get('poc_slope', 0) or 0,
                        details.get('vah', 0) or 0,
                        details.get('val', 0) or 0,
                        json.dumps(details.get('lvn_zones', [])),
                        details.get('z_score_poc', 0) or 0,
                        details.get('z_score_vah', 0) or 0,
                        details.get('z_score_val', 0) or 0,
                        details.get('extension_direction', 'NEUTRAL') or 'NEUTRAL',
                        details.get('msb_type', 'NONE') or 'NONE',
                        details.get('structure_bias', 'NEUTRAL') or 'NEUTRAL',
                        details.get('current_zone', 'NEUTRAL') or 'NEUTRAL',
                        details.get('zone_test_score', 50) or 50,
                        details.get('sweep_type', 'NONE') or 'NONE',
                        1 if details.get('sweep_confirmed', False) else 0,
                        # VCP/Pivot data (Bug #5 fix: direct keys, not from breakout_breakdown)
                        1 if vcp_detected else 0,
                        vcp_confidence,
                        vcp_pivot_price,
                        vcp_tightness_last,
                        1 if pocket_pivot_detected else 0,
                        pocket_pivot_confidence,
                        # Stage Analysis data
                        details.get('stage', 0) or 0,
                        details.get('stage_name', 'UNKNOWN') or 'UNKNOWN',
                        details.get('stage_confidence', 0) or 0,
                        details.get('stage_transition_signal', '') or '',
                        # Stage Whipsaw Prevention fields
                        1 if details.get('stage_confirmed', False) else 0,
                        details.get('stage_confirmation_days', 0) or 0,
                        # Stage Probabilities - serialize dict to JSON
                        json.dumps(details.get('stage_probabilities')) if details.get('stage_probabilities') else None,
                        # Fibonacci data (v2.9 - fix data pipeline gap)
                        details.get('fib_direction', 'NEUTRAL') or 'NEUTRAL',
                        details.get('fib_zone', 'NEUTRAL') or 'NEUTRAL',
                        details.get('fib_confluence_score', 0) or 0,
                        details.get('fib_support', 0) or 0,
                        details.get('fib_resistance', 0) or 0,
                    ))
                except Exception as e:
                    self.logger.error(f"Lỗi chuẩn bị market structure cho {score.symbol}: {e}")
            
            if params_list:
                conn.executemany("""
                    INSERT INTO market_structure_history 
                    (symbol, scan_date, poc, poc_slope, vah, val, lvn_zones,
                     z_score_poc, z_score_vah, z_score_val, extension_direction,
                     msb_type, structure_bias, current_zone, zone_test_score,
                     sweep_type, sweep_confirmed,
                     vcp_detected, vcp_confidence, vcp_pivot_price, vcp_tightness_last,
                     pocket_pivot_detected, pocket_pivot_confidence,
                     stage, stage_name, stage_confidence, stage_transition_signal,
                     stage_confirmed, stage_confirmation_days, stage_probabilities,
                     fib_direction, fib_zone, fib_confluence_score,
                     fib_support, fib_resistance)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, scan_date) DO UPDATE SET
                        poc = excluded.poc,
                        poc_slope = excluded.poc_slope,
                        vah = excluded.vah,
                        val = excluded.val,
                        lvn_zones = excluded.lvn_zones,
                        z_score_poc = excluded.z_score_poc,
                        z_score_vah = excluded.z_score_vah,
                        z_score_val = excluded.z_score_val,
                        extension_direction = excluded.extension_direction,
                        msb_type = excluded.msb_type,
                        structure_bias = excluded.structure_bias,
                        current_zone = excluded.current_zone,
                        zone_test_score = excluded.zone_test_score,
                        sweep_type = excluded.sweep_type,
                        sweep_confirmed = excluded.sweep_confirmed,
                        vcp_detected = excluded.vcp_detected,
                        vcp_confidence = excluded.vcp_confidence,
                        vcp_pivot_price = excluded.vcp_pivot_price,
                        vcp_tightness_last = excluded.vcp_tightness_last,
                        pocket_pivot_detected = excluded.pocket_pivot_detected,
                        pocket_pivot_confidence = excluded.pocket_pivot_confidence,
                        stage = excluded.stage,
                        stage_name = excluded.stage_name,
                        stage_confidence = excluded.stage_confidence,
                        stage_transition_signal = excluded.stage_transition_signal,
                        stage_confirmed = excluded.stage_confirmed,
                        stage_confirmation_days = excluded.stage_confirmation_days,
                        stage_probabilities = excluded.stage_probabilities,
                        fib_direction = excluded.fib_direction,
                        fib_zone = excluded.fib_zone,
                        fib_confluence_score = excluded.fib_confluence_score,
                        fib_support = excluded.fib_support,
                        fib_resistance = excluded.fib_resistance,
                        created_at = CURRENT_TIMESTAMP
                """, params_list)
            
            saved = len(params_list)
        
        self.logger.info(f"Đã lưu {saved} kết quả market structure vào lịch sử")
        return saved
    
    def get_latest_market_structure(self, symbol: str) -> Optional[Dict]:
        """
        Lấy market structure record mới nhất của symbol (để dùng cho Stage Analysis hysteresis)
        
        Args:
            symbol: Mã cổ phiếu
            
        Returns:
            Dict với stage, stage_confirmed, stage_confidence, stage_confirmation_days
            hoặc None nếu không có dữ liệu
        """
        with self._get_connection() as conn:
            row = conn.execute("""
                SELECT stage, stage_confidence, stage_name, stage_transition_signal,
                       stage_confirmed, stage_confirmation_days, stage_probabilities
                FROM market_structure_history
                WHERE symbol = ?
                ORDER BY scan_date DESC
                LIMIT 1
            """, (symbol.upper(),)).fetchone()
            
            if row:
                # Parse stage_probabilities from JSON
                stage_probs = None
                if row['stage_probabilities']:
                    try:
                        stage_probs = json.loads(row['stage_probabilities'])
                        # Convert string keys back to int (JSON only supports string keys)
                        stage_probs = {int(k): v for k, v in stage_probs.items()}
                    except (json.JSONDecodeError, ValueError):
                        stage_probs = None
                
                return {
                    'stage': row['stage'] or 0,
                    'stage_confidence': row['stage_confidence'] or 0,
                    'stage_name': row['stage_name'] or 'UNKNOWN',
                    'stage_transition_signal': row['stage_transition_signal'] or '',
                    'stage_confirmed': bool(row['stage_confirmed']) if row['stage_confirmed'] is not None else False,
                    'stage_confirmation_days': row['stage_confirmation_days'] or 0,
                    'stage_probabilities': stage_probs
                }
            return None
    
    def batch_get_latest_market_structures(self, symbols: List[str]) -> Dict[str, Dict]:
        """
        Batch fetch latest market structure for multiple symbols (one query).
        Avoids N+1 per-symbol DB calls for Stage Analysis hysteresis.
        
        Args:
            symbols: List of stock symbols
            
        Returns:
            Dict mapping symbol -> stage/structure dict
        """
        if not symbols:
            return {}
        with self._get_connection() as conn:
            placeholders = ','.join('?' * len(symbols))
            rows = conn.execute(f"""
                SELECT ms.symbol, ms.stage, ms.stage_confidence, ms.stage_name,
                       ms.stage_transition_signal, ms.stage_confirmed,
                       ms.stage_confirmation_days, ms.stage_probabilities
                FROM market_structure_history ms
                INNER JOIN (
                    SELECT symbol, MAX(scan_date) as max_date
                    FROM market_structure_history
                    WHERE symbol IN ({placeholders})
                    GROUP BY symbol
                ) latest ON ms.symbol = latest.symbol AND ms.scan_date = latest.max_date
            """, [s.upper() for s in symbols]).fetchall()
        
        result = {}
        for row in rows:
            stage_probs = None
            if row['stage_probabilities']:
                try:
                    stage_probs = json.loads(row['stage_probabilities'])
                    stage_probs = {int(k): v for k, v in stage_probs.items()}
                except (json.JSONDecodeError, ValueError):
                    stage_probs = None
            result[row['symbol']] = {
                'stage': row['stage'] or 0,
                'stage_confidence': row['stage_confidence'] or 0,
                'stage_name': row['stage_name'] or 'UNKNOWN',
                'stage_transition_signal': row['stage_transition_signal'] or '',
                'stage_confirmed': bool(row['stage_confirmed']) if row['stage_confirmed'] is not None else False,
                'stage_confirmation_days': row['stage_confirmation_days'] or 0,
                'stage_probabilities': stage_probs
            }
        return result
    
    def get_latest_market_structure_by_sector(self, sector_name: Optional[str] = None, scan_date: Optional[str] = None) -> Tuple[List[Dict], Optional[str]]:
        """
        Lấy kết quả screener + market structure, có thể lọc theo ngành và ngày
        
        Args:
            sector_name: Tên ngành để lọc, None = tất cả
            scan_date: Ngày quét (YYYY-MM-DD), None = ngày gần nhất
            
        Returns:
            Tuple (danh sách kết quả với z_score_poc, ngày quét)
        """
        with self._get_connection() as conn:
            if scan_date is None:
                # Tìm ngày quét gần nhất
                latest_date_row = conn.execute("""
                    SELECT MAX(scan_date) as latest_date FROM screener_history
                """).fetchone()
                
                if not latest_date_row or not latest_date_row['latest_date']:
                    return [], None
                
                scan_date = latest_date_row['latest_date']
            
            latest_date = scan_date
            
            if sector_name is None:
                # LEFT JOIN để lấy market structure + indicators data nếu có
                rows = conn.execute("""
                    SELECT sh.symbol, sh.total_score, sh.trend_score, sh.momentum_score,
                           sh.volume_score, sh.volatility_score, sh.rs_ibd, sh.mansfield_rs, 
                           COALESCE(sh.mansfield_slope, 0) as mansfield_slope, sh.signal,
                           COALESCE(sh.leader_status, 'NEUTRAL') as leader_status,
                           COALESCE(sh.leadership_score, 0) as leadership_score,
                           COALESCE(sh.is_early_breakout, 0) as is_early_breakout,
                           COALESCE(sh.breakout_confidence, 0) as breakout_confidence,
                           COALESCE(sh.breakout_signal_type, 'NONE') as breakout_signal_type,
                           COALESCE(sh.pre_breakout_stage, 'NONE') as pre_breakout_stage,
                           COALESCE(sh.pre_breakout_confidence, 0) as pre_breakout_confidence,
                           COALESCE(sh.pre_breakout_days_estimate, -1) as pre_breakout_days_estimate,
                           COALESCE(sh.industry_flow, 0) as industry_flow,
                           COALESCE(sh.entry_zone_score, 0) as entry_zone_score,
                           COALESCE(sh.is_pullback_entry, 0) as is_pullback_entry,
                           COALESCE(sh.pullback_quality, 0) as pullback_quality,
                           COALESCE(sh.pullback_type, 'NONE') as pullback_type,
                           COALESCE(sh.p_bullish, 0) as p_bullish,
                           COALESCE(sh.p_neutral, 0) as p_neutral,
                           COALESCE(sh.p_bearish, 0) as p_bearish,
                           COALESCE(sh.signal_confidence, 0) as signal_confidence,
                           COALESCE(ms.z_score_poc, 0) as z_score_poc,
                           COALESCE(ms.extension_direction, 'NEUTRAL') as extension_direction,
                           COALESCE(ms.msb_type, 'NONE') as msb_type,
                           COALESCE(ms.structure_bias, 'NEUTRAL') as structure_bias,
                           COALESCE(ms.current_zone, 'NEUTRAL') as current_zone,
                           COALESCE(ms.vcp_detected, 0) as vcp_detected,
                           COALESCE(ms.vcp_confidence, 0) as vcp_confidence,
                           COALESCE(ms.vcp_pivot_price, 0) as vcp_pivot_price,
                           COALESCE(ms.vcp_tightness_last, 100) as vcp_tightness_last,
                           COALESCE(ms.pocket_pivot_detected, 0) as pocket_pivot_detected,
                           COALESCE(ms.pocket_pivot_confidence, 0) as pocket_pivot_confidence,
                           COALESCE(si.close, 0) as close,
                           COALESCE(si.rsi, 0) as rsi
                    FROM screener_history sh
                    LEFT JOIN market_structure_history ms 
                        ON sh.symbol = ms.symbol AND sh.scan_date = ms.scan_date
                    LEFT JOIN screener_indicators_history si
                        ON sh.symbol = si.symbol AND sh.scan_date = si.scan_date
                    WHERE sh.scan_date = ?
                    ORDER BY sh.total_score DESC
                """, (latest_date,)).fetchall()

            else:
                # Lọc theo ngành + JOIN market structure + indicators
                rows = conn.execute("""
                    SELECT sh.symbol, sh.total_score, sh.trend_score, sh.momentum_score,
                           sh.volume_score, sh.volatility_score, sh.rs_ibd, sh.mansfield_rs,
                           COALESCE(sh.mansfield_slope, 0) as mansfield_slope, sh.signal,
                           COALESCE(sh.leader_status, 'NEUTRAL') as leader_status,
                           COALESCE(sh.leadership_score, 0) as leadership_score,
                           COALESCE(sh.is_early_breakout, 0) as is_early_breakout,
                           COALESCE(sh.breakout_confidence, 0) as breakout_confidence,
                           COALESCE(sh.breakout_signal_type, 'NONE') as breakout_signal_type,
                           COALESCE(sh.pre_breakout_stage, 'NONE') as pre_breakout_stage,
                           COALESCE(sh.pre_breakout_confidence, 0) as pre_breakout_confidence,
                           COALESCE(sh.pre_breakout_days_estimate, -1) as pre_breakout_days_estimate,
                           COALESCE(sh.industry_flow, 0) as industry_flow,
                           COALESCE(sh.entry_zone_score, 0) as entry_zone_score,
                           COALESCE(sh.is_pullback_entry, 0) as is_pullback_entry,
                           COALESCE(sh.pullback_quality, 0) as pullback_quality,
                           COALESCE(sh.pullback_type, 'NONE') as pullback_type,
                           COALESCE(sh.p_bullish, 0) as p_bullish,
                           COALESCE(sh.p_neutral, 0) as p_neutral,
                           COALESCE(sh.p_bearish, 0) as p_bearish,
                           COALESCE(sh.signal_confidence, 0) as signal_confidence,
                           COALESCE(ms.z_score_poc, 0) as z_score_poc,
                           COALESCE(ms.extension_direction, 'NEUTRAL') as extension_direction,
                           COALESCE(ms.msb_type, 'NONE') as msb_type,
                           COALESCE(ms.structure_bias, 'NEUTRAL') as structure_bias,
                           COALESCE(ms.current_zone, 'NEUTRAL') as current_zone,
                           COALESCE(ms.vcp_detected, 0) as vcp_detected,
                           COALESCE(ms.vcp_confidence, 0) as vcp_confidence,
                           COALESCE(ms.vcp_pivot_price, 0) as vcp_pivot_price,
                           COALESCE(ms.vcp_tightness_last, 100) as vcp_tightness_last,
                           COALESCE(ms.pocket_pivot_detected, 0) as pocket_pivot_detected,
                           COALESCE(ms.pocket_pivot_confidence, 0) as pocket_pivot_confidence,
                           COALESCE(si.close, 0) as close,
                           COALESCE(si.rsi, 0) as rsi
                    FROM screener_history sh
                    LEFT JOIN market_structure_history ms 
                        ON sh.symbol = ms.symbol AND sh.scan_date = ms.scan_date
                    LEFT JOIN screener_indicators_history si
                        ON sh.symbol = si.symbol AND sh.scan_date = si.scan_date
                    JOIN watchlist_stocks ws ON UPPER(sh.symbol) = UPPER(ws.symbol)
                    JOIN watchlists w ON ws.watchlist_id = w.id
                    WHERE sh.scan_date = ? 
                      AND w.name = ? 
                      AND w.is_system = 1
                    ORDER BY sh.total_score DESC
                """, (latest_date, sector_name)).fetchall()

            
            results = [dict(row) for row in rows]
            return results, latest_date
    
    def get_full_export_data(self, sector_name: Optional[str] = None, 
                              scan_date: Optional[str] = None) -> Tuple[List[Dict], Optional[str]]:
        """
        Lấy dữ liệu đầy đủ cho export (JOIN screener + indicators + market structure)
        
        Args:
            sector_name: Tên ngành để lọc, None = tất cả
            scan_date: Ngày quét, None = ngày gần nhất
            
        Returns:
            Tuple (danh sách kết quả đầy đủ, ngày quét)
        """
        with self._get_connection() as conn:
            # Xác định ngày quét
            if scan_date is None:
                latest_row = conn.execute("""
                    SELECT MAX(scan_date) as latest_date FROM screener_history
                """).fetchone()
                if not latest_row or not latest_row['latest_date']:
                    return [], None
                scan_date = latest_row['latest_date']
            
            # Base query với JOIN
            base_query = """
                SELECT 
                    sh.symbol, sh.scan_date,
                    -- Screener Scores
                    sh.total_score, sh.trend_score, sh.momentum_score,
                    sh.volume_score, sh.volatility_score, sh.rs_ibd, sh.mansfield_rs, sh.signal,
                    -- Technical Indicators
                    COALESCE(si.close, 0) as close,
                    si.rsi as rsi,
                    si.mfi as mfi,
                    COALESCE(si.adx, 0) as adx,
                    COALESCE(si.atr_pct, 0) as atr_pct,
                    COALESCE(si.volume_ratio, 0) as volume_ratio,
                    COALESCE(si.clv, 0) as clv,
                    COALESCE(si.macd_histogram, 0) as macd_histogram,
                    COALESCE(si.relative_strength, 0) as relative_strength,
                    COALESCE(si.market_regime, 'N/A') as market_regime,
                    -- Market Structure
                    COALESCE(ms.poc, 0) as poc,
                    COALESCE(ms.poc_slope, 0) as poc_slope,
                    COALESCE(ms.vah, 0) as vah,
                    COALESCE(ms.val, 0) as val,
                    COALESCE(ms.z_score_poc, 0) as z_score_poc,
                    COALESCE(ms.extension_direction, 'NEUTRAL') as extension_direction,
                    COALESCE(ms.msb_type, 'NONE') as msb_type,
                    COALESCE(ms.structure_bias, 'NEUTRAL') as structure_bias,
                    COALESCE(ms.current_zone, 'NEUTRAL') as current_zone,
                    COALESCE(ms.zone_test_score, 50) as zone_test_score,
                    COALESCE(ms.sweep_type, 'NONE') as sweep_type
                FROM screener_history sh
                LEFT JOIN screener_indicators_history si 
                    ON sh.symbol = si.symbol AND sh.scan_date = si.scan_date
                LEFT JOIN market_structure_history ms 
                    ON sh.symbol = ms.symbol AND sh.scan_date = ms.scan_date
                WHERE sh.scan_date = ?
            """
            
            params = [scan_date]
            
            if sector_name is not None:
                # Lọc theo ngành
                base_query += """
                    AND sh.symbol IN (
                        SELECT ws.symbol FROM watchlist_stocks ws
                        JOIN watchlists w ON ws.watchlist_id = w.id
                        WHERE w.name = ? AND w.is_system = 1
                    )
                """
                params.append(sector_name)
            
            base_query += " ORDER BY sh.total_score DESC"
            
            rows = conn.execute(base_query, params).fetchall()
            results = [dict(row) for row in rows]
            
            return results, scan_date
    
    def get_available_scan_dates(self, limit: int = 10) -> List[str]:
        """Lấy danh sách các ngày quét gần nhất"""
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT DISTINCT scan_date FROM screener_history
                ORDER BY scan_date DESC
                LIMIT ?
            """, (limit,)).fetchall()
            return [row['scan_date'] for row in rows]
    
    # ==================== RADAR HISTORY (v2.0) ====================
    
    def save_radar_snapshot(self, data: Dict) -> bool:
        """
        Lưu snapshot radar data cho một ngày (UPSERT)
        
        Args:
            data: Dict chứa tất cả metrics từ MarketRadarCalculator
            
        Returns:
            True nếu thành công
        """
        today = data.get('scan_date') or datetime.now().strftime('%Y-%m-%d')

        # Merge pending index_change_pct from save_index_daily_change if it was
        # queued before this snapshot was created. Always pop to avoid stale
        # in-memory entries when callers now pass index_change_pct explicitly.
        pending = None
        if hasattr(self, '_pending_index_changes'):
            pending = self._pending_index_changes.pop(today, None)
        if data.get('index_change_pct') is None and pending is not None:
            data['index_change_pct'] = pending
        
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO radar_history (
                        scan_date, combined_score, market_state, signal_score, rs_score, sector_score, confidence,
                        total_stocks, bullish_pct, bearish_pct, momentum_positive_pct, avg_rs_ibd, rs_leaders_count,
                        breadth_velocity, momentum_velocity, combined_velocity, velocity_interpretation,
                        divergence_type, divergence_strength, regime, regime_confidence, regime_strength,
                        avg_atr_pct, rotation_phase, rotation_phase_confidence,
                        bullish_probability, bearish_probability, sideways_probability, expected_direction,
                        risk_score, risk_level, new_highs_count, new_lows_count, advance_decline_ratio,
                        action, traffic_light, position_sizing, index_change_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scan_date) DO UPDATE SET
                        combined_score = excluded.combined_score,
                        market_state = excluded.market_state,
                        signal_score = excluded.signal_score,
                        rs_score = excluded.rs_score,
                        sector_score = excluded.sector_score,
                        confidence = excluded.confidence,
                        total_stocks = excluded.total_stocks,
                        bullish_pct = excluded.bullish_pct,
                        bearish_pct = excluded.bearish_pct,
                        momentum_positive_pct = excluded.momentum_positive_pct,
                        avg_rs_ibd = excluded.avg_rs_ibd,
                        rs_leaders_count = excluded.rs_leaders_count,
                        breadth_velocity = excluded.breadth_velocity,
                        momentum_velocity = excluded.momentum_velocity,
                        combined_velocity = excluded.combined_velocity,
                        velocity_interpretation = excluded.velocity_interpretation,
                        divergence_type = excluded.divergence_type,
                        divergence_strength = excluded.divergence_strength,
                        regime = excluded.regime,
                        regime_confidence = excluded.regime_confidence,
                        regime_strength = excluded.regime_strength,
                        avg_atr_pct = excluded.avg_atr_pct,
                        rotation_phase = excluded.rotation_phase,
                        rotation_phase_confidence = excluded.rotation_phase_confidence,
                        bullish_probability = excluded.bullish_probability,
                        bearish_probability = excluded.bearish_probability,
                        sideways_probability = excluded.sideways_probability,
                        expected_direction = excluded.expected_direction,
                        risk_score = excluded.risk_score,
                        risk_level = excluded.risk_level,
                        new_highs_count = excluded.new_highs_count,
                        new_lows_count = excluded.new_lows_count,
                        advance_decline_ratio = excluded.advance_decline_ratio,
                        action = excluded.action,
                        traffic_light = excluded.traffic_light,
                        position_sizing = excluded.position_sizing,
                        index_change_pct = excluded.index_change_pct,
                        created_at = CURRENT_TIMESTAMP
                """, (
                    today,
                    data.get('combined_score', 0),
                    data.get('market_state', 'NEUTRAL'),
                    data.get('signal_score', 0),
                    data.get('rs_score', 0),
                    data.get('sector_score', 0),
                    data.get('confidence', 50),
                    data.get('total_stocks', 0),
                    data.get('bullish_pct', 0),
                    data.get('bearish_pct', 0),
                    data.get('momentum_positive_pct', 0),
                    data.get('avg_rs_ibd', 50),
                    data.get('rs_leaders_count', 0),
                    data.get('breadth_velocity', 0),
                    data.get('momentum_velocity', 0),
                    data.get('combined_velocity', 0),
                    data.get('velocity_interpretation', 'STABLE'),
                    data.get('divergence_type', 'NONE'),
                    data.get('divergence_strength', 0),
                    data.get('regime', 'RANGING'),
                    data.get('regime_confidence', 50),
                    data.get('regime_strength', 0),
                    data.get('avg_atr_pct', 0),
                    data.get('rotation_phase', 'UNKNOWN'),
                    data.get('rotation_phase_confidence', 0),
                    data.get('bullish_probability', 0.33),
                    data.get('bearish_probability', 0.33),
                    data.get('sideways_probability', 0.34),
                    data.get('expected_direction', 'SIDEWAYS'),
                    data.get('risk_score', 50),
                    data.get('risk_level', 'MEDIUM'),
                    data.get('new_highs_count', 0),
                    data.get('new_lows_count', 0),
                    data.get('advance_decline_ratio', 1.0),
                    data.get('action', 'WAIT'),
                    data.get('traffic_light', 'CAUTION'),
                    data.get('position_sizing', 'NONE'),
                    data.get('index_change_pct')
                ))
                
            self.logger.info(f"Đã lưu radar snapshot cho ngày {today}")
            return True
            
        except Exception as e:
            self.logger.error(f"Lỗi lưu radar snapshot: {e}")
            return False
    
    def save_index_daily_change(self, scan_date: str, change_pct: float) -> bool:
        """
        Lưu VNINDEX % change hàng ngày vào radar_history.
        
        Được gọi bởi screener sau khi fetch VNINDEX data.
        Sử dụng UPSERT: nếu row đã tồn tại (từ radar snapshot trước),
        chỉ cập nhật index_change_pct.
        
        Args:
            scan_date: Ngày giao dịch (YYYY-MM-DD)
            change_pct: % thay đổi VNINDEX so với phiên trước
            
        Returns:
            True nếu thành công
        """
        if not scan_date or change_pct is None:
            return False
        
        try:
            with self._get_connection() as conn:
                # FIX Bug #2: UPDATE-only — never INSERT orphan rows.
                # An INSERT with only scan_date + index_change_pct would create
                # a row with all other metrics at DEFAULT (0/NULL), corrupting
                # velocity, divergence, and trend analysis in get_radar_history().
                cursor = conn.execute("""
                    UPDATE radar_history
                    SET index_change_pct = ?
                    WHERE scan_date = ?
                """, (change_pct, scan_date))
                
                if cursor.rowcount == 0:
                    # No radar snapshot for this date yet — store for later
                    # merge by save_radar_snapshot()
                    if not hasattr(self, '_pending_index_changes'):
                        self._pending_index_changes = {}
                    self._pending_index_changes[scan_date] = change_pct
                    self.logger.debug(
                        f"No radar row for {scan_date} yet, "
                        f"storing index_change_pct={change_pct:.2f}% for later merge"
                    )
                    return True
                    
            self.logger.info(f"Đã lưu VNINDEX change {change_pct:.2f}% cho ngày {scan_date}")
            return True
        except Exception as e:
            self.logger.error(f"Lỗi lưu index_change_pct: {e}")
            return False
    
    def get_radar_history(self, days: int = 20) -> List[Dict]:
        """
        Lấy lịch sử radar data cho N ngày gần nhất
        
        Args:
            days: Số ngày lịch sử (mặc định 20)
            
        Returns:
            List of dict với radar data, newest first
        """
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT * FROM radar_history
                ORDER BY scan_date DESC
                LIMIT ?
            """, (days,)).fetchall()
            
            return [dict(row) for row in rows]

    def get_radar_history_as_of(self, scan_date: str, days: int = 20) -> List[Dict]:
        """
        Lấy radar history tính tới một ngày cụ thể (inclusive).

        Dùng cho backfill/replay để tránh lẫn future rows khi DB đã có dữ liệu
        của các phiên sau.
        """
        if not scan_date:
            return []

        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT * FROM radar_history
                WHERE scan_date <= ?
                ORDER BY scan_date DESC
                LIMIT ?
            """, (scan_date, days)).fetchall()

            return [dict(row) for row in rows]
    
    def get_radar_by_date(self, date: str) -> Optional[Dict]:
        """
        Lấy radar snapshot cho một ngày cụ thể
        
        Args:
            date: Ngày cần lấy (YYYY-MM-DD)
            
        Returns:
            Dict với radar data hoặc None
        """
        with self._get_connection() as conn:
            row = conn.execute("""
                SELECT * FROM radar_history
                WHERE scan_date = ?
            """, (date,)).fetchone()
            
            return dict(row) if row else None
    
    def get_symbol_full_details(self, symbol: str, scan_date: Optional[str] = None) -> Optional[Dict]:
        """
        Lấy toàn bộ chi tiết kỹ thuật của một symbol cho StockDetailDialog
        
        JOIN 3 bảng: screener_history + screener_indicators_history + market_structure_history
        
        Args:
            symbol: Mã cổ phiếu
            scan_date: Ngày quét (None = ngày gần nhất)
            
        Returns:
            Dict với tất cả dữ liệu hoặc None nếu không tìm thấy
        """
        with self._get_connection() as conn:
            # Xác định ngày quét
            if scan_date is None:
                latest_row = conn.execute("""
                    SELECT MAX(scan_date) as latest_date FROM screener_history
                    WHERE symbol = ?
                """, (symbol.upper(),)).fetchone()
                if not latest_row or not latest_row['latest_date']:
                    return None
                scan_date = latest_row['latest_date']
            
            # Query JOIN 3 bảng
            row = conn.execute("""
                SELECT 
                    sh.symbol, sh.scan_date,
                    -- Screener Scores
                    sh.total_score, sh.trend_score, sh.momentum_score,
                    sh.volume_score, sh.volatility_score, sh.signal,
                    -- RS Strength
                    COALESCE(sh.rs_ibd, 50) as rs_ibd,
                    COALESCE(sh.mansfield_rs, 0) as mansfield_rs,
                    COALESCE(sh.mansfield_slope, 0) as mansfield_slope,
                    COALESCE(sh.leader_status, 'NEUTRAL') as leader_status,
                    COALESCE(sh.leadership_score, 0) as leadership_score,
                    -- Breakout Status
                    COALESCE(sh.is_early_breakout, 0) as is_early_breakout,
                    COALESCE(sh.breakout_confidence, 0) as breakout_confidence,
                    COALESCE(sh.breakout_signal_type, 'NONE') as breakout_signal_type,
                    COALESCE(sh.pre_breakout_stage, 'NONE') as pre_breakout_stage,
                    COALESCE(sh.pre_breakout_confidence, 0) as pre_breakout_confidence,
                    COALESCE(sh.pre_breakout_days_estimate, -1) as pre_breakout_days_estimate,
                    -- Candlestick Pattern
                    COALESCE(sh.candlestick_score, 0) as candlestick_score,
                    -- Technical Indicators
                    COALESCE(si.close, 0) as close,
                    COALESCE(si.rsi, 0) as rsi,
                    COALESCE(si.mfi, 0) as mfi,
                    COALESCE(si.adx, 0) as adx,
                    COALESCE(si.plus_di, 0) as plus_di,
                    COALESCE(si.minus_di, 0) as minus_di,
                    COALESCE(si.atr_pct, 0) as atr_pct,
                    COALESCE(si.volume_ratio, 0) as volume_ratio,
                    COALESCE(si.clv, 0) as clv,
                    COALESCE(si.macd_histogram, 0) as macd_histogram,
                    COALESCE(si.vwap, 0) as vwap,
                    COALESCE(si.relative_strength, 0) as relative_strength,
                    COALESCE(si.distance_to_resistance, 0) as distance_to_resistance,
                    COALESCE(si.risk_reward, 0) as risk_reward,
                    COALESCE(si.market_regime, 'N/A') as market_regime,
                    -- Market Structure (Volume Profile)
                    COALESCE(ms.poc, 0) as poc,
                    COALESCE(ms.poc_slope, 0) as poc_slope,
                    COALESCE(ms.vah, 0) as vah,
                    COALESCE(ms.val, 0) as val,
                    COALESCE(ms.z_score_poc, 0) as z_score_poc,
                    COALESCE(ms.z_score_vah, 0) as z_score_vah,
                    COALESCE(ms.z_score_val, 0) as z_score_val,
                    COALESCE(ms.extension_direction, 'NEUTRAL') as extension_direction,
                    -- Market Structure (MSB/CHoCH)
                    COALESCE(ms.msb_type, 'NONE') as msb_type,
                    COALESCE(ms.structure_bias, 'NEUTRAL') as structure_bias,
                    COALESCE(ms.current_zone, 'NEUTRAL') as current_zone,
                    COALESCE(ms.zone_test_score, 50) as zone_test_score,
                    COALESCE(ms.sweep_type, 'NONE') as sweep_type,
                    COALESCE(ms.sweep_confirmed, 0) as sweep_confirmed,
                    -- VCP/Pocket Pivot
                    COALESCE(ms.vcp_detected, 0) as vcp_detected,
                    COALESCE(ms.vcp_confidence, 0) as vcp_confidence,
                    COALESCE(ms.vcp_pivot_price, 0) as vcp_pivot_price,
                    COALESCE(ms.vcp_tightness_last, 100) as vcp_tightness_last,
                    COALESCE(ms.pocket_pivot_detected, 0) as pocket_pivot_detected,
                    COALESCE(ms.pocket_pivot_confidence, 0) as pocket_pivot_confidence,
                    -- Stage Analysis
                    COALESCE(ms.stage, 0) as stage,
                    COALESCE(ms.stage_name, 'UNKNOWN') as stage_name,
                    COALESCE(ms.stage_confidence, 0) as stage_confidence,
                    COALESCE(ms.stage_transition_signal, '') as stage_transition_signal,
                    COALESCE(ms.stage_confirmed, 0) as stage_confirmed,
                    COALESCE(ms.stage_confirmation_days, 0) as stage_confirmation_days,
                    ms.stage_probabilities
                FROM screener_history sh
                LEFT JOIN screener_indicators_history si 
                    ON sh.symbol = si.symbol AND sh.scan_date = si.scan_date
                LEFT JOIN market_structure_history ms 
                    ON sh.symbol = ms.symbol AND sh.scan_date = ms.scan_date
                WHERE sh.symbol = ? AND sh.scan_date = ?
            """, (symbol.upper(), scan_date)).fetchone()
            
            if not row:
                return None
            
            result = dict(row)
            
            # Parse stage_probabilities from JSON
            if result.get('stage_probabilities'):
                try:
                    probs = json.loads(result['stage_probabilities'])
                    result['stage_probabilities'] = {int(k): v for k, v in probs.items()}
                except (json.JSONDecodeError, ValueError):
                    result['stage_probabilities'] = None
            
            return result


# Singleton instance (thread-safe)

_db_manager: Optional[DatabaseManager] = None
_db_manager_lock = threading.Lock()

def get_db_manager() -> DatabaseManager:
    """Lấy instance singleton của DatabaseManager (thread-safe)"""
    global _db_manager
    if _db_manager is None:
        with _db_manager_lock:
            if _db_manager is None:  # Double-checked locking
                _db_manager = DatabaseManager()
                # Seed default watchlists khi khởi tạo
                _db_manager.seed_default_watchlists()
    return _db_manager
