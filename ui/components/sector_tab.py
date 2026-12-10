#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sector Tab Component - Dashboard theo dõi Dòng tiền Ngành
Đọc kết quả từ database (đã được tính khi chạy Screener)
Hiển thị 20 phiên Net MF gần nhất
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QPushButton, QLabel, QProgressBar, QHeaderView, QFrame,
    QSplitter, QScrollArea, QGridLayout
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QColor
from typing import Dict, List, Optional
from datetime import datetime

from database.db_manager import get_db_manager


# Số phiên Net MF hiển thị
NUM_MF_SESSIONS = 20


class SectorTab(QWidget):
    """
    Tab theo dõi dòng tiền ngành
    
    Workflow:
    1. Screener chạy → Tính industry flow → Lưu vào DB
    2. SectorTab đọc từ DB → Hiển thị (không fetch lại)
    
    Columns:
    - Ngành (fixed width nhỏ)
    - D0-D19: Net MF 20 phiên (D0 = mới nhất)
    - Vol Surge, ROC 5D, Trend, Signal
    """
    
    sector_selected = Signal(str)  # Signal khi chọn một ngành
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = get_db_manager()
        self._first_show = True
        self._date_list = []  # Lưu danh sách ngày để hiển thị tooltip
        self._setup_ui()
    
    def showEvent(self, event):
        """Override showEvent để auto-load từ DB khi hiển thị"""
        super().showEvent(event)
        if self._first_show:
            self._first_show = False
            self._load_from_database()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        
        # ===== HEADER =====
        header = QFrame()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 10)
        
        title = QLabel("Dòng tiền Ngành")
        title.setObjectName("titleLabel")
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        header_layout.addWidget(title)
        
        header_layout.addStretch()
        
        # Nút refresh
        self.refresh_btn = QPushButton("🔄 Làm mới")
        self.refresh_btn.setToolTip("Đọc lại từ database")
        self.refresh_btn.clicked.connect(self._load_from_database)
        header_layout.addWidget(self.refresh_btn)
        
        layout.addWidget(header)
        
        # ===== TABLE =====
        self.table = QTableWidget()
        self._setup_table_columns()
        
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        
        layout.addWidget(self.table)
        
        # ===== FOOTER =====
        footer = QFrame()
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 10, 0, 0)
        
        self.status_label = QLabel("Chạy Screener để cập nhật dữ liệu dòng tiền ngành")
        footer_layout.addWidget(self.status_label)
        footer_layout.addStretch()
        
        # Legend
        legend = QLabel("🟢 Tiền vào | 🔴 Tiền rút | ⚪ Trung lập")
        legend.setStyleSheet("color: #a6adc8;")
        footer_layout.addWidget(legend)
        
        layout.addWidget(footer)
    
    def _setup_table_columns(self):
        """Thiết lập cấu trúc cột cho table"""
        # Tổng cột: 1 (Ngành) + 20 (Net MF) + 4 (metrics) = 25 cột
        total_cols = 1 + NUM_MF_SESSIONS + 4
        self.table.setColumnCount(total_cols)
        
        # Tên cột
        headers = ["Ngành"]
        # Thêm các cột Net MF với tên ngắn (D0, D1, ..., D19)
        for i in range(NUM_MF_SESSIONS):
            headers.append(f"D{i}")
        headers.extend(["Vol", "ROC", "Trend", "Tín hiệu"])
        
        self.table.setHorizontalHeaderLabels(headers)
        
        header_view = self.table.horizontalHeader()
        
        # Cột Ngành - fixed width nhỏ
        header_view.setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 100)
        
        # Các cột Net MF - fixed width nhỏ
        for col in range(1, 1 + NUM_MF_SESSIONS):
            header_view.setSectionResizeMode(col, QHeaderView.Fixed)
            self.table.setColumnWidth(col, 50)
        
        # Các cột metrics cuối - fixed width
        metric_cols_start = 1 + NUM_MF_SESSIONS
        metric_widths = [50, 60, 60, 110]  # Vol, ROC, Trend, Signal
        for i, width in enumerate(metric_widths):
            col = metric_cols_start + i
            header_view.setSectionResizeMode(col, QHeaderView.Fixed)
            self.table.setColumnWidth(col, width)
    
    def _load_from_database(self):
        """Đọc kết quả industry flow từ database"""
        results, date_list = self.db_manager.get_industry_flow_history(sessions=NUM_MF_SESSIONS)
        self._date_list = date_list
        
        if not results:
            self.status_label.setText("Chưa có dữ liệu. Hãy chạy Screener trước.")
            self.table.setRowCount(0)
            return
        
        self._populate_table(results)
        
        # Format ngày mới nhất
        formatted_date = ""
        if date_list:
            try:
                date_obj = datetime.strptime(date_list[0], '%Y-%m-%d')
                formatted_date = date_obj.strftime('%d/%m/%Y')
            except:
                formatted_date = date_list[0]
        
        # Thống kê dựa trên net_mf_0 (phiên mới nhất)
        inflow = sum(1 for r in results if (r.get('net_mf_0') or 0) > 10)
        outflow = sum(1 for r in results if (r.get('net_mf_0') or 0) < -10)
        
        self.status_label.setText(
            f"📅 {formatted_date} | {len(results)} ngành | {len(date_list)} phiên | "
            f"🟢 {inflow} tiền vào | 🔴 {outflow} tiền rút"
        )
    
    def _populate_table(self, results: List[Dict]):
        """Đổ dữ liệu vào table"""
        self.table.setRowCount(len(results))
        
        for row, flow in enumerate(results):
            col = 0
            
            # Cột 0: Tên ngành
            sector_item = QTableWidgetItem(flow['sector'])
            sector_item.setToolTip(flow['sector'])
            self.table.setItem(row, col, sector_item)
            col += 1
            
            # Cột 1-20: Net MF cho 20 phiên
            for i in range(NUM_MF_SESSIONS):
                net_mf = flow.get(f'net_mf_{i}')
                if net_mf is not None:
                    mf_item = QTableWidgetItem(f"{net_mf:+.0f}")
                    mf_item.setTextAlignment(Qt.AlignCenter)
                    self._set_mf_color(mf_item, net_mf)
                    # Thêm tooltip với ngày
                    if i < len(self._date_list):
                        try:
                            date_obj = datetime.strptime(self._date_list[i], '%Y-%m-%d')
                            date_str = date_obj.strftime('%d/%m')
                            mf_item.setToolTip(f"{date_str}: {net_mf:+.1f}")
                        except:
                            mf_item.setToolTip(f"{net_mf:+.1f}")
                else:
                    mf_item = QTableWidgetItem("-")
                    mf_item.setTextAlignment(Qt.AlignCenter)
                    mf_item.setForeground(QColor("#6c7086"))
                self.table.setItem(row, col, mf_item)
                col += 1
            
            # Volume Surge
            vol = flow.get('volume_surge')
            if vol is not None:
                surge_item = QTableWidgetItem(f"{vol:.1f}x")
                surge_item.setTextAlignment(Qt.AlignCenter)
                if vol > 1.5:
                    surge_item.setForeground(QColor("#f9e2af"))
            else:
                surge_item = QTableWidgetItem("-")
                surge_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, col, surge_item)
            col += 1
            
            # ROC 5D
            roc = flow.get('price_roc_5d')
            if roc is not None:
                roc_item = QTableWidgetItem(f"{roc:+.1f}")
                roc_item.setTextAlignment(Qt.AlignCenter)
                self._set_mf_color(roc_item, roc)
            else:
                roc_item = QTableWidgetItem("-")
                roc_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, col, roc_item)
            col += 1
            
            # Trend
            trend = flow.get('flow_5d_trend')
            if trend is not None:
                trend_item = QTableWidgetItem(f"{trend:+.1f}")
                trend_item.setTextAlignment(Qt.AlignCenter)
            else:
                trend_item = QTableWidgetItem("-")
                trend_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, col, trend_item)
            col += 1
            
            # Signal - với font nhỏ hơn
            signal = flow.get('signal', '')
            signal_item = QTableWidgetItem(signal)
            signal_item.setTextAlignment(Qt.AlignCenter)
            self._set_signal_color(signal_item, signal)
            self.table.setItem(row, col, signal_item)
    
    def _set_mf_color(self, item: QTableWidgetItem, value: float):
        """Đặt màu theo giá trị MF"""
        if value > 10:
            item.setForeground(QColor("#a6e3a1"))
        elif value < -10:
            item.setForeground(QColor("#f38ba8"))
        else:
            item.setForeground(QColor("#cdd6f4"))
    
    def _set_signal_color(self, item: QTableWidgetItem, signal: str):
        """Đặt màu theo tín hiệu - với font size nhỏ hơn"""
        # Font nhỏ hơn cho cột Signal
        small_font = QFont("Segoe UI", 8)
        small_font_bold = QFont("Segoe UI", 8, QFont.Bold)
        
        if 'STRONG_INFLOW' in signal:
            item.setForeground(QColor("#a6e3a1"))
            item.setFont(small_font_bold)
        elif 'INFLOW' in signal:
            item.setForeground(QColor("#94e2d5"))
            item.setFont(small_font)
        elif 'STRONG_OUTFLOW' in signal:
            item.setForeground(QColor("#f38ba8"))
            item.setFont(small_font_bold)
        elif 'OUTFLOW' in signal:
            item.setForeground(QColor("#fab387"))
            item.setFont(small_font)
        else:
            item.setForeground(QColor("#6c7086"))
            item.setFont(small_font)
    
    def _on_cell_double_clicked(self, row: int, col: int):
        """Xử lý double click"""
        sector_item = self.table.item(row, 0)
        if sector_item:
            self.sector_selected.emit(sector_item.text())
    
    def refresh(self):
        """Public method để refresh từ bên ngoài"""
        self._load_from_database()
