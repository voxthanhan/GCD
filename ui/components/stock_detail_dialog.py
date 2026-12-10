#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stock Detail Dialog - Hiển thị chi tiết kỹ thuật cổ phiếu
"""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QFrame,
    QGridLayout, QProgressBar, QScrollArea, QWidget
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QColor
from typing import Dict, Optional

from database.db_manager import get_db_manager


class StockDetailDialog(QDialog):
    """Dialog hiển thị chi tiết kỹ thuật của một cổ phiếu"""
    
    def __init__(self, symbol: str, parent=None):
        super().__init__(parent)
        self.symbol = symbol.upper()
        self.db_manager = get_db_manager()
        self.data: Optional[Dict] = None
        
        self._setup_ui()
        self._load_data()
    
    def _setup_ui(self):
        """Thiết lập giao diện"""
        self.setWindowTitle(f"📊 {self.symbol} - Chi tiết kỹ thuật")
        self.setMinimumSize(500, 600)
        self.setMaximumSize(700, 900)
        
        # Main layout with scroll
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        container = QWidget()
        self.content_layout = QVBoxLayout(container)
        self.content_layout.setContentsMargins(15, 15, 15, 15)
        self.content_layout.setSpacing(12)
        
        scroll.setWidget(container)
        main_layout.addWidget(scroll)
    
    def _load_data(self):
        """Load dữ liệu từ database"""
        self.data = self.db_manager.get_symbol_full_details(self.symbol)
        
        if not self.data:
            self._show_no_data()
            return
        
        self._build_header()
        self._build_scores_section()
        self._build_rs_section()
        self._build_stage_section()
        self._build_breakout_section()
        self._build_market_structure_section()
        self._build_indicators_section()
        
        # Add stretch at end
        self.content_layout.addStretch()
    
    def _show_no_data(self):
        """Hiển thị khi không có dữ liệu"""
        label = QLabel(f"Không tìm thấy dữ liệu cho {self.symbol}")
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("color: #f38ba8; font-size: 14px; padding: 50px;")
        self.content_layout.addWidget(label)
    
    def _create_section(self, title: str) -> QFrame:
        """Tạo một section container"""
        frame = QFrame()
        frame.setObjectName("sectionFrame")
        frame.setStyleSheet("""
            QFrame#sectionFrame {
                background-color: rgba(30, 30, 46, 0.7);
                border: 1px solid #45475a;
                border-radius: 8px;
                padding: 10px;
            }
        """)
        
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        
        # Title
        title_label = QLabel(title)
        title_label.setFont(QFont("Segoe UI", 11, QFont.Bold))
        title_label.setStyleSheet("color: #cdd6f4; border: none; background: transparent;")
        layout.addWidget(title_label)
        
        return frame
    
    def _build_header(self):
        """Xây dựng header với giá, RSI, signal"""
        d = self.data
        
        header = QFrame()
        header.setStyleSheet("""
            QFrame {
                background-color: rgba(49, 50, 68, 0.9);
                border-radius: 10px;
                padding: 12px;
            }
        """)
        header_layout = QHBoxLayout(header)
        header_layout.setSpacing(20)
        
        # Giá
        price = d.get('close', 0)
        price_label = QLabel(f"💰 {price:,.0f}")
        price_label.setFont(QFont("Segoe UI", 16, QFont.Bold))
        price_label.setStyleSheet("color: #f9e2af;")
        header_layout.addWidget(price_label)
        
        # RSI
        rsi = d.get('rsi', 0)
        rsi_color = "#a6e3a1" if 40 <= rsi <= 60 else "#f9e2af" if 30 <= rsi <= 70 else "#f38ba8"
        rsi_label = QLabel(f"📈 RSI: {rsi:.1f}")
        rsi_label.setFont(QFont("Segoe UI", 12))
        rsi_label.setStyleSheet(f"color: {rsi_color};")
        header_layout.addWidget(rsi_label)
        
        # Signal
        signal = d.get('signal', 'N/A')
        signal_color = self._get_signal_color(signal)
        signal_label = QLabel(f"📊 {signal}")
        signal_label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        signal_label.setStyleSheet(f"color: {signal_color};")
        header_layout.addWidget(signal_label)
        
        header_layout.addStretch()
        
        # Scan date
        scan_date = d.get('scan_date', '')
        date_label = QLabel(f"📅 {scan_date}")
        date_label.setStyleSheet("color: #6c7086; font-size: 11px;")
        header_layout.addWidget(date_label)
        
        self.content_layout.addWidget(header)
    
    def _build_scores_section(self):
        """Xây dựng section điểm số"""
        d = self.data
        section = self._create_section("📊 ĐIỂM SỐ")
        layout = section.layout()
        
        scores = [
            ("Total Score", d.get('total_score', 0)),
            ("Trend", d.get('trend_score', 0)),
            ("Momentum", d.get('momentum_score', 0)),
            ("Volume", d.get('volume_score', 0)),
            ("Volatility", d.get('volatility_score', 0)),
            ("Candlestick", d.get('candlestick_score', 0)),
        ]
        
        for name, value in scores:
            row = QHBoxLayout()
            
            label = QLabel(name)
            label.setMinimumWidth(80)
            label.setStyleSheet("color: #a6adc8; border: none; background: transparent;")
            row.addWidget(label)
            
            # Progress bar
            progress = QProgressBar()
            progress.setRange(0, 100)
            progress.setValue(int(value or 0))
            progress.setTextVisible(False)
            progress.setMinimumHeight(16)
            progress.setStyleSheet(self._get_progress_style(value))
            row.addWidget(progress)
            
            value_label = QLabel(f"{value:.1f}")
            value_label.setMinimumWidth(45)
            value_label.setAlignment(Qt.AlignRight)
            value_label.setStyleSheet(f"color: {self._get_score_color(value)}; border: none; background: transparent; font-weight: bold;")
            row.addWidget(value_label)
            
            layout.addLayout(row)
        
        self.content_layout.addWidget(section)
    
    def _build_rs_section(self):
        """Xây dựng section RS Strength"""
        d = self.data
        section = self._create_section("💪 RELATIVE STRENGTH")
        layout = section.layout()
        
        grid = QGridLayout()
        grid.setSpacing(8)
        
        # RS IBD
        rs_ibd = d.get('rs_ibd', 50)
        rs_color = "#a6e3a1" if rs_ibd >= 80 else "#94e2d5" if rs_ibd >= 60 else "#f9e2af" if rs_ibd >= 40 else "#f38ba8"
        self._add_grid_item(grid, 0, 0, "RS IBD", str(rs_ibd), rs_color)
        
        # Mansfield RS
        mansfield = d.get('mansfield_rs', 0)
        mf_color = "#a6e3a1" if mansfield >= 10 else "#94e2d5" if mansfield >= 0 else "#f9e2af" if mansfield >= -10 else "#f38ba8"
        self._add_grid_item(grid, 0, 1, "Mansfield", f"{mansfield:+.1f}%", mf_color)
        
        # Leader Status
        leader = d.get('leader_status', 'NEUTRAL')
        leader_icon = {'SUPER_LEADER': '🏆', 'LEADER': '⭐', 'EMERGING_LEADER': '📈', 'OUTPERFORMER': '📊'}.get(leader, '-')
        leader_color = {'SUPER_LEADER': '#f9e2af', 'LEADER': '#a6e3a1', 'EMERGING_LEADER': '#94e2d5'}.get(leader, '#6c7086')
        self._add_grid_item(grid, 1, 0, "Leader", f"{leader_icon} {leader}", leader_color, colspan=2)
        
        layout.addLayout(grid)
        self.content_layout.addWidget(section)
    
    def _build_stage_section(self):
        """Xây dựng section Stage Analysis"""
        d = self.data
        stage = d.get('stage', 0)
        
        if stage == 0:
            return  # Không có dữ liệu stage
        
        section = self._create_section("📈 STAGE ANALYSIS")
        layout = section.layout()
        
        grid = QGridLayout()
        grid.setSpacing(8)
        
        # Stage number + name
        stage_name = d.get('stage_name', 'UNKNOWN')
        stage_icons = {1: '🔄', 2: '🚀', 3: '📦', 4: '📉'}
        stage_colors = {1: '#89b4fa', 2: '#a6e3a1', 3: '#f9e2af', 4: '#f38ba8'}
        icon = stage_icons.get(stage, '❓')
        color = stage_colors.get(stage, '#6c7086')
        
        confirmed = d.get('stage_confirmed', 0)
        conf_text = "✓" if confirmed else "?"
        days = d.get('stage_confirmation_days', 0)
        
        stage_text = f"{icon} Stage {stage} - {stage_name} ({conf_text} {days}d)"
        self._add_grid_item(grid, 0, 0, "Stage", stage_text, color, colspan=2)
        
        # Confidence
        confidence = d.get('stage_confidence', 0)
        conf_color = "#a6e3a1" if confidence >= 70 else "#f9e2af" if confidence >= 50 else "#f38ba8"
        self._add_grid_item(grid, 1, 0, "Confidence", f"{confidence:.0f}%", conf_color)
        
        # Transition signal
        transition = d.get('stage_transition_signal', '')
        if transition:
            self._add_grid_item(grid, 1, 1, "Transition", transition, "#89b4fa")
        
        layout.addLayout(grid)
        self.content_layout.addWidget(section)
    
    def _build_breakout_section(self):
        """Xây dựng section Breakout Status"""
        d = self.data
        
        is_breakout = d.get('is_early_breakout', 0)
        pre_breakout = d.get('pre_breakout_stage', 'NONE')
        
        if not is_breakout and pre_breakout == 'NONE':
            return  # Không có breakout signal
        
        section = self._create_section("🚀 BREAKOUT STATUS")
        layout = section.layout()
        
        grid = QGridLayout()
        grid.setSpacing(8)
        
        if is_breakout:
            signal_type = d.get('breakout_signal_type', 'STANDARD')
            confidence = d.get('breakout_confidence', 0)
            pivot_price = d.get('vcp_pivot_price', 0)
            
            icon = {'VCP': '🚀', 'POCKET_PIVOT': '🎯'}.get(signal_type, '⚡')
            self._add_grid_item(grid, 0, 0, "Breakout", f"{icon} {signal_type}", "#a6e3a1")
            self._add_grid_item(grid, 0, 1, "Confidence", f"{confidence:.0f}%", "#a6e3a1")
            
            if pivot_price > 0:
                self._add_grid_item(grid, 1, 0, "Pivot Price", f"{pivot_price:,.0f}", "#f9e2af", colspan=2)
        
        if pre_breakout != 'NONE':
            pre_conf = d.get('pre_breakout_confidence', 0)
            days_est = d.get('pre_breakout_days_estimate', -1)
            
            icon = '🔔' if pre_breakout == 'READY' else '👀'
            days_text = f" ({days_est}d)" if days_est > 0 else ""
            self._add_grid_item(grid, 2 if is_breakout else 0, 0, "Pre-Breakout", 
                               f"{icon} {pre_breakout}{days_text}", "#fab387")
            self._add_grid_item(grid, 2 if is_breakout else 0, 1, "Pre Conf.", 
                               f"{pre_conf:.0f}%", "#fab387")
        
        layout.addLayout(grid)
        self.content_layout.addWidget(section)
    
    def _build_market_structure_section(self):
        """Xây dựng section Market Structure"""
        d = self.data
        section = self._create_section("🏗️ MARKET STRUCTURE")
        layout = section.layout()
        
        grid = QGridLayout()
        grid.setSpacing(8)
        
        # Volume Profile
        poc = d.get('poc', 0)
        vah = d.get('vah', 0)
        val = d.get('val', 0)
        
        if poc > 0:
            self._add_grid_item(grid, 0, 0, "POC", f"{poc:,.0f}", "#89b4fa")
            self._add_grid_item(grid, 0, 1, "VAH/VAL", f"{vah:,.0f} / {val:,.0f}", "#89b4fa")
        
        # Z-Score
        z_score = d.get('z_score_poc', 0)
        z_color = "#a6e3a1" if -1 <= z_score <= 1 else "#f9e2af" if -2 <= z_score <= 2 else "#f38ba8"
        self._add_grid_item(grid, 1, 0, "Z-Score POC", f"{z_score:+.2f}", z_color)
        
        # Structure Bias
        bias = d.get('structure_bias', 'NEUTRAL')
        bias_color = {'BULLISH': '#a6e3a1', 'BEARISH': '#f38ba8'}.get(bias, '#6c7086')
        self._add_grid_item(grid, 1, 1, "Bias", bias, bias_color)
        
        # MSB Type
        msb = d.get('msb_type', 'NONE')
        if msb != 'NONE':
            msb_color = '#a6e3a1' if msb == 'BULLISH' else '#f38ba8'
            self._add_grid_item(grid, 2, 0, "MSB", msb, msb_color)
        
        # Current Zone
        zone = d.get('current_zone', 'NEUTRAL')
        zone_color = {'DEMAND': '#a6e3a1', 'SUPPLY': '#f38ba8'}.get(zone, '#6c7086')
        self._add_grid_item(grid, 2, 1, "Zone", zone, zone_color)
        
        layout.addLayout(grid)
        self.content_layout.addWidget(section)
    
    def _build_indicators_section(self):
        """Xây dựng section Indicators"""
        d = self.data
        section = self._create_section("📉 TECHNICAL INDICATORS")
        layout = section.layout()
        
        grid = QGridLayout()
        grid.setSpacing(8)
        
        # ADX
        adx = d.get('adx', 0)
        plus_di = d.get('plus_di', 0)
        minus_di = d.get('minus_di', 0)
        adx_color = "#a6e3a1" if adx >= 25 else "#f9e2af" if adx >= 15 else "#6c7086"
        self._add_grid_item(grid, 0, 0, "ADX", f"{adx:.1f}", adx_color)
        self._add_grid_item(grid, 0, 1, "+DI / -DI", f"{plus_di:.0f} / {minus_di:.0f}", "#89b4fa")
        
        # MFI
        mfi = d.get('mfi', 0)
        mfi_color = "#a6e3a1" if 40 <= mfi <= 60 else "#f9e2af" if 20 <= mfi <= 80 else "#f38ba8"
        self._add_grid_item(grid, 1, 0, "MFI", f"{mfi:.1f}", mfi_color)
        
        # Volume Ratio
        vol_ratio = d.get('volume_ratio', 0)
        vol_color = "#a6e3a1" if vol_ratio >= 1.5 else "#89b4fa" if vol_ratio >= 1 else "#6c7086"
        self._add_grid_item(grid, 1, 1, "Vol Ratio", f"{vol_ratio:.2f}x", vol_color)
        
        # ATR%
        atr_pct = d.get('atr_pct', 0)
        self._add_grid_item(grid, 2, 0, "ATR%", f"{atr_pct:.2f}%", "#89b4fa")
        
        # MACD Histogram
        macd = d.get('macd_histogram', 0)
        macd_color = "#a6e3a1" if macd > 0 else "#f38ba8"
        self._add_grid_item(grid, 2, 1, "MACD Hist", f"{macd:+.3f}", macd_color)
        
        # CLV
        clv = d.get('clv', 0)
        clv_color = "#a6e3a1" if clv > 0.3 else "#f38ba8" if clv < -0.3 else "#f9e2af"
        self._add_grid_item(grid, 3, 0, "CLV", f"{clv:+.2f}", clv_color)
        
        # Market Regime
        regime = d.get('market_regime', 'N/A')
        regime_color = {'STRONG_TREND': '#a6e3a1', 'MODERATE_TREND': '#94e2d5', 'SIDEWAY': '#f9e2af'}.get(regime, '#6c7086')
        self._add_grid_item(grid, 3, 1, "Regime", regime, regime_color)
        
        layout.addLayout(grid)
        self.content_layout.addWidget(section)
    
    def _add_grid_item(self, grid: QGridLayout, row: int, col: int, 
                       label: str, value: str, color: str = "#cdd6f4", colspan: int = 1):
        """Helper để thêm item vào grid"""
        container = QFrame()
        container.setStyleSheet("border: none; background: transparent;")
        h_layout = QHBoxLayout(container)
        h_layout.setContentsMargins(0, 2, 0, 2)
        h_layout.setSpacing(6)
        
        lbl = QLabel(f"{label}:")
        lbl.setStyleSheet("color: #a6adc8; font-size: 11px; border: none; background: transparent;")
        h_layout.addWidget(lbl)
        
        val = QLabel(value)
        val.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 11px; border: none; background: transparent;")
        h_layout.addWidget(val)
        h_layout.addStretch()
        
        grid.addWidget(container, row, col, 1, colspan)
    
    def _get_signal_color(self, signal: str) -> str:
        """Lấy màu theo tín hiệu"""
        if "MUA MẠNH" in signal:
            return "#a6e3a1"
        elif "MUA" in signal:
            return "#94e2d5"
        elif "BÁN" in signal:
            return "#f38ba8"
        return "#f9e2af"
    
    def _get_score_color(self, score: float) -> str:
        """Lấy màu theo điểm số"""
        if score >= 75:
            return "#a6e3a1"
        elif score >= 60:
            return "#94e2d5"
        elif score >= 40:
            return "#f9e2af"
        return "#f38ba8"
    
    def _get_progress_style(self, value: float) -> str:
        """Lấy style cho progress bar theo giá trị"""
        if value >= 75:
            chunk_color = "#a6e3a1"
        elif value >= 60:
            chunk_color = "#94e2d5"
        elif value >= 40:
            chunk_color = "#f9e2af"
        else:
            chunk_color = "#f38ba8"
        
        return f"""
            QProgressBar {{
                background-color: #1e1e2e;
                border: 1px solid #45475a;
                border-radius: 4px;
            }}
            QProgressBar::chunk {{
                background-color: {chunk_color};
                border-radius: 3px;
            }}
        """
