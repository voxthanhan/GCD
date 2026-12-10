#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Score Chart Widget - Biểu đồ xu hướng điểm screener với pyqtgraph
"""

import pyqtgraph as pg
from pyqtgraph import DateAxisItem
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QButtonGroup, QFrame
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QColor
from typing import Dict, List, Optional
from datetime import datetime

from database.db_manager import get_db_manager


# Color palette cho multi-stock comparison
STOCK_COLORS = [
    '#a6e3a1',  # Green
    '#89b4fa',  # Blue
    '#f9e2af',  # Yellow
    '#f38ba8',  # Red
    '#cba6f7',  # Purple
    '#94e2d5',  # Teal
    '#fab387',  # Peach
    '#74c7ec',  # Sapphire
]


class ScoreChartWidget(QWidget):
    """Widget biểu đồ hiển thị xu hướng điểm screener"""
    
    period_changed = Signal(int)  # Signal khi đổi period
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = get_db_manager()
        self._selected_symbols: List[str] = []
        self._current_period = 90  # Mặc định 3 tháng
        self._plot_items: Dict[str, pg.PlotDataItem] = {}
        self._date_map: Dict[float, str] = {}  # Mapping timestamp -> date string
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 5, 0, 0)
        layout.setSpacing(5)
        
        # ===== HEADER =====
        header = QFrame()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(5, 0, 5, 0)
        
        title = QLabel("📈 Xu hướng điểm")
        title.setFont(QFont("Segoe UI", 11, QFont.Bold))
        header_layout.addWidget(title)
        
        header_layout.addStretch()
        
        # Period selector buttons
        self.period_group = QButtonGroup(self)
        self.period_group.setExclusive(True)
        
        for days, label in [(30, "1M"), (90, "3M"), (180, "6M")]:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setFixedSize(50, 28)  # Chiều rộng 50, cao 28
            btn.setProperty("period", days)
            if days == 90:
                btn.setChecked(True)
            self.period_group.addButton(btn)
            header_layout.addWidget(btn)
        
        self.period_group.buttonClicked.connect(self._on_period_changed)
        
        layout.addWidget(header)
        
        # ===== CHART =====
        # Cấu hình pyqtgraph cho dark theme
        pg.setConfigOptions(antialias=True, background='#1e1e2e', foreground='#cdd6f4')
        
        # Sử dụng DateAxisItem để hiển thị ngày trên trục x
        date_axis = DateAxisItem(orientation='bottom')
        self.plot_widget = pg.PlotWidget(axisItems={'bottom': date_axis})
        self.plot_widget.setMinimumHeight(180)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel('left', 'Điểm')
        self.plot_widget.setLabel('bottom', 'Ngày giao dịch')
        
        # Cải thiện khả năng tương tác
        self.plot_widget.setMouseEnabled(x=True, y=True)
        self.plot_widget.getPlotItem().getViewBox().setMouseMode(pg.ViewBox.RectMode)
        
        # CrossHair
        self.vLine = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#6c7086', width=1))
        self.hLine = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen('#6c7086', width=1))
        self.plot_widget.addItem(self.vLine, ignoreBounds=True)
        self.plot_widget.addItem(self.hLine, ignoreBounds=True)
        
        # Tooltip label
        self.tooltip = pg.TextItem(anchor=(0, 1), color='#cdd6f4')
        self.plot_widget.addItem(self.tooltip)
        self.tooltip.hide()
        
        # Connect mouse move
        self.plot_widget.scene().sigMouseMoved.connect(self._on_mouse_moved)
        
        layout.addWidget(self.plot_widget)
        
        # ===== LEGEND =====
        self.legend_layout = QHBoxLayout()
        self.legend_layout.setContentsMargins(5, 0, 5, 0)
        self.legend_layout.addStretch()
        layout.addLayout(self.legend_layout)
        
        # Empty state
        self._show_empty_state()
    
    def _show_empty_state(self):
        """Hiển thị trạng thái trống"""
        self.empty_text = pg.TextItem(
            text="Chọn cổ phiếu từ bảng trên để xem xu hướng",
            color='#6c7086',
            anchor=(0.5, 0.5)
        )
        self.empty_text.setFont(QFont("Segoe UI", 10))
        self.plot_widget.addItem(self.empty_text)
        self.empty_text.setPos(0.5, 50)
    
    def _hide_empty_state(self):
        """Ẩn trạng thái trống"""
        if hasattr(self, 'empty_text'):
            self.plot_widget.removeItem(self.empty_text)
            del self.empty_text
    
    def _on_period_changed(self, btn: QPushButton):
        """Xử lý khi đổi period"""
        self._current_period = btn.property("period")
        self.period_changed.emit(self._current_period)
        self._refresh_chart()
    
    def _on_mouse_moved(self, pos):
        """Xử lý mouse move để hiển thị crosshair + tooltip"""
        if not self._selected_symbols:
            return
        
        if self.plot_widget.sceneBoundingRect().contains(pos):
            mouse_point = self.plot_widget.getPlotItem().vb.mapSceneToView(pos)
            x = mouse_point.x()
            y = mouse_point.y()
            
            self.vLine.setPos(x)
            self.hLine.setPos(y)
            
            # Tìm ngày gần nhất từ date_map
            date_str = ""
            if self._date_map:
                closest_ts = min(self._date_map.keys(), key=lambda ts: abs(ts - x))
                date_str = self._date_map.get(closest_ts, "")
            
            tooltip_text = f"📅 {date_str}\n" if date_str else ""
            for symbol, item in self._plot_items.items():
                x_data = item.xData
                y_data = item.yData
                if x_data is not None and len(x_data) > 0:
                    idx = min(range(len(x_data)), key=lambda i: abs(x_data[i] - x))
                    if 0 <= idx < len(y_data):
                        tooltip_text += f"{symbol}: {y_data[idx]:.1f}\n"
            
            self.tooltip.setText(tooltip_text.strip())
            self.tooltip.setPos(x, y)
            self.tooltip.show()
        else:
            self.tooltip.hide()
    
    def set_symbols(self, symbols: List[str]):
        """
        Đặt danh sách symbols để hiển thị
        
        Args:
            symbols: Danh sách mã cổ phiếu
        """
        self._selected_symbols = symbols[:8]  # Max 8 stocks
        self._refresh_chart()
    
    def add_symbol(self, symbol: str):
        """Thêm một symbol vào chart"""
        if symbol not in self._selected_symbols and len(self._selected_symbols) < 8:
            self._selected_symbols.append(symbol)
            self._refresh_chart()
    
    def remove_symbol(self, symbol: str):
        """Xóa một symbol khỏi chart"""
        if symbol in self._selected_symbols:
            self._selected_symbols.remove(symbol)
            self._refresh_chart()
    
    def toggle_symbol(self, symbol: str):
        """Toggle một symbol on/off"""
        if symbol in self._selected_symbols:
            self.remove_symbol(symbol)
        else:
            self.add_symbol(symbol)
    
    def clear(self):
        """Xóa tất cả data"""
        self._selected_symbols = []
        self._refresh_chart()
    
    def _refresh_chart(self):
        """Cập nhật chart với dữ liệu mới"""
        # Clear existing plots
        for item in self._plot_items.values():
            self.plot_widget.removeItem(item)
        self._plot_items.clear()
        self._date_map.clear()
        
        # Clear legend
        while self.legend_layout.count() > 1:
            item = self.legend_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        if not self._selected_symbols:
            self._show_empty_state()
            return
        
        self._hide_empty_state()
        
        # Fetch data
        data = self.db_manager.get_scores_history_multi(
            self._selected_symbols, 
            self._current_period
        )
        
        # Plot each symbol
        for idx, symbol in enumerate(self._selected_symbols):
            history = data.get(symbol, [])
            if not history:
                continue
            
            color = STOCK_COLORS[idx % len(STOCK_COLORS)]
            
            # Convert dates to timestamps for x-axis
            x_vals = []
            y_vals = []
            for record in history:
                # Parse scan_date và chuyển thành timestamp
                scan_date = record['scan_date']
                if isinstance(scan_date, str):
                    dt = datetime.strptime(scan_date, '%Y-%m-%d')
                else:
                    dt = scan_date
                timestamp = dt.timestamp()
                x_vals.append(timestamp)
                y_vals.append(record['total_score'])
                
                # Lưu mapping để hiển thị tooltip
                self._date_map[timestamp] = dt.strftime('%d/%m/%Y')
            
            if x_vals:
                pen = pg.mkPen(color=color, width=2)
                plot_item = self.plot_widget.plot(
                    x_vals, y_vals, 
                    pen=pen, 
                    name=symbol,
                    symbol='o',
                    symbolSize=5,
                    symbolBrush=color
                )
                self._plot_items[symbol] = plot_item
                
                # Add legend item
                legend_label = QLabel(f"● {symbol}")
                legend_label.setStyleSheet(f"color: {color}; font-weight: bold;")
                self.legend_layout.insertWidget(self.legend_layout.count() - 1, legend_label)
        
        # Auto-scale
        self.plot_widget.autoRange()
    
    def get_selected_symbols(self) -> List[str]:
        """Lấy danh sách symbols đang được chọn"""
        return self._selected_symbols.copy()
