#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Screener Tab Component - Tab xếp hạng cổ phiếu
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QPushButton, QLabel, QComboBox, QProgressBar, QHeaderView, QFrame,
    QSplitter, QCheckBox, QMessageBox
)
from PySide6.QtCore import Qt, Signal, QThread
from PySide6.QtGui import QFont, QColor
from typing import List, Optional

from core.data.screener import get_screener, StockScore
from core.data.tier_rules import generate_note
from database.db_manager import get_db_manager
from ui.components.watchlist_dialog import WatchlistDialog
from ui.components.score_chart_widget import ScoreChartWidget
from ui.components.stock_detail_dialog import StockDetailDialog


class ScreenerWorker(QThread):
    """Worker thread để chạy screener"""
    
    finished = Signal(list)  # List of StockScore
    progress = Signal(int)
    error = Signal(str)
    
    def __init__(self, symbols: Optional[List[str]] = None):
        super().__init__()
        self.symbols = symbols
    
    def run(self):
        try:
            screener = get_screener()
            def on_progress(completed, total):
                if total > 0:
                    self.progress.emit(int(completed / total * 100))
            results = screener.screen_stocks(
                symbols=self.symbols,
                progress_callback=on_progress
            )
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))


class ScreenerTab(QWidget):
    """Tab xếp hạng cổ phiếu theo tín hiệu kỹ thuật"""
    
    stock_selected = Signal(str)  # Signal khi chọn một mã
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = get_db_manager()
        self.worker = None
        self._last_results: List[StockScore] = []  # Cache kết quả quét gần nhất
        self._setup_ui()
        self._load_watchlists()
        self._load_sector_filter()
        self._load_scan_dates()
        # Auto-load kết quả quét gần nhất khi khởi động
        self._load_previous_results()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        
        # ===== HEADER =====
        header = QFrame()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 10)
        
        title = QLabel("Xếp hạng cổ phiếu")
        title.setObjectName("titleLabel")
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        header_layout.addWidget(title)
        
        header_layout.addStretch()
        
        # Dropdown chọn danh sách
        header_layout.addWidget(QLabel("Danh sách:"))
        self.universe_combo = QComboBox()
        self.universe_combo.setMinimumWidth(180)
        header_layout.addWidget(self.universe_combo)
        
        # Dropdown lọc theo ngành
        header_layout.addWidget(QLabel("Ngành:"))
        self.sector_filter_combo = QComboBox()
        self.sector_filter_combo.setMinimumWidth(150)
        self.sector_filter_combo.currentIndexChanged.connect(self._on_sector_filter_changed)
        header_layout.addWidget(self.sector_filter_combo)
        
        # Nút quản lý danh sách
        self.manage_btn = QPushButton("⚙ Quản lý")
        self.manage_btn.setToolTip("Quản lý danh sách cổ phiếu")
        self.manage_btn.clicked.connect(self._on_manage_watchlists)
        header_layout.addWidget(self.manage_btn)
        
        # Dropdown chọn ngày quét
        header_layout.addWidget(QLabel("📅 Ngày:"))
        self.date_combo = QComboBox()
        self.date_combo.setMinimumWidth(130)
        self.date_combo.setToolTip("Chọn ngày quét để xem lại")
        self.date_combo.currentIndexChanged.connect(self._on_date_filter_changed)
        header_layout.addWidget(self.date_combo)
        
        # Nút quét
        self.scan_btn = QPushButton("🔍 Quét ngay")
        self.scan_btn.setObjectName("primaryButton")
        self.scan_btn.clicked.connect(self._on_scan)
        header_layout.addWidget(self.scan_btn)
        
        layout.addWidget(header)
        
        # ===== PROGRESS BAR =====
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 0)  # Indeterminate
        layout.addWidget(self.progress_bar)
        
        # ===== SPLITTER (Table + Chart) =====
        self.splitter = QSplitter(Qt.Vertical)
        
        # ===== TABLE =====
        self.table = QTableWidget()
        self.table.setColumnCount(15)  # Thêm cột Leader và Breakout
        self.table.setHorizontalHeaderLabels([
            "☑", "Mã", "Score", "Trend", "Momen", 
            "Volume", "Volatility", "RS IBD", "Mansfield", "Leader", "Breakout",
            "Tín hiệu", "Giá", "RSI", "Ghi chú"
        ])
        
        # Column widths - Smart Resizing
        header_view = self.table.horizontalHeader()
        
        # Fixed width columns (không thay đổi)
        header_view.setSectionResizeMode(0, QHeaderView.Fixed)   # Checkbox
        self.table.setColumnWidth(0, 35)
        header_view.setSectionResizeMode(1, QHeaderView.Fixed)   # Mã
        self.table.setColumnWidth(1, 60)
        
        # Score columns - Interactive (để user có thể kéo thu nhỏ nếu cần)
        for col in range(2, 6):  # Score, Trend, Momen, Volume
            header_view.setSectionResizeMode(col, QHeaderView.Interactive)
            self.table.setColumnWidth(col, 70)
        
        # Volatility, RS IBD, Mansfield - ResizeToContents (autosize)
        header_view.setSectionResizeMode(6, QHeaderView.ResizeToContents)   # Volatility
        header_view.setSectionResizeMode(7, QHeaderView.ResizeToContents)   # RS IBD
        header_view.setSectionResizeMode(8, QHeaderView.ResizeToContents)   # Mansfield
        
        # NEW: Leader column - Interactive (có thể dài nếu SUPER_LEADER)
        header_view.setSectionResizeMode(9, QHeaderView.Interactive)
        self.table.setColumnWidth(9, 90)
        
        # NEW: Breakout column - Fixed (hiển thị icon + %, pre-breakout stages)
        header_view.setSectionResizeMode(10, QHeaderView.Fixed)
        self.table.setColumnWidth(10, 85)
        
        # Tín hiệu, Giá, RSI - autosize for Giá and RSI
        header_view.setSectionResizeMode(11, QHeaderView.Interactive)  # Tín hiệu
        self.table.setColumnWidth(11, 85)
        header_view.setSectionResizeMode(12, QHeaderView.ResizeToContents)  # Giá
        header_view.setSectionResizeMode(13, QHeaderView.ResizeToContents)  # RSI
        
        # Ghi chú - Stretch (để hấp thụ không gian thừa)
        header_view.setSectionResizeMode(14, QHeaderView.Stretch)
        
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        
        self.splitter.addWidget(self.table)
        
        # ===== CHART =====
        self.chart_widget = ScoreChartWidget()
        self.splitter.addWidget(self.chart_widget)
        
        # Tỷ lệ mặc định: 60% table, 40% chart
        self.splitter.setSizes([600, 400])
        
        layout.addWidget(self.splitter)
        
        # ===== FOOTER =====
        footer = QFrame()
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 10, 0, 0)
        
        self.status_label = QLabel("Chưa quét. Bấm 'Quét ngay' để bắt đầu.")
        footer_layout.addWidget(self.status_label)
        footer_layout.addStretch()
        
        layout.addWidget(footer)
    
    def _load_watchlists(self):
        """Load danh sách watchlists từ database"""
        self.universe_combo.blockSignals(True)
        current_id = self.universe_combo.currentData()
        self.universe_combo.clear()
        
        # Thêm tùy chọn mặc định
        self.universe_combo.addItem("📋 Tất cả (mặc định)", None)
        
        # Load từ database
        watchlists = self.db_manager.list_watchlists()
        for wl in watchlists:
            display = f"📁 {wl['name']} ({wl['stock_count']})"
            self.universe_combo.addItem(display, wl['id'])
        
        # Khôi phục lựa chọn
        if current_id:
            for i in range(self.universe_combo.count()):
                if self.universe_combo.itemData(i) == current_id:
                    self.universe_combo.setCurrentIndex(i)
                    break
        
        self.universe_combo.blockSignals(False)
    
    def _on_manage_watchlists(self):
        """Mở dialog quản lý danh sách"""
        dialog = WatchlistDialog(self)
        dialog.watchlist_changed.connect(self._load_watchlists)
        dialog.exec()
    
    def _load_sector_filter(self):
        """Load danh sách ngành vào dropdown filter"""
        self.sector_filter_combo.blockSignals(True)
        current_sector = self.sector_filter_combo.currentData()
        self.sector_filter_combo.clear()
        
        # Option mặc định: Tất cả
        self.sector_filter_combo.addItem("🌐 Tất cả ngành", None)
        
        # Lấy danh sách sectors từ DB
        sectors = self.db_manager.get_all_sector_watchlists()
        for sector_name in sorted(sectors.keys()):
            count = len(sectors[sector_name])
            self.sector_filter_combo.addItem(f"📁 {sector_name} ({count})", sector_name)
        
        # Khôi phục lựa chọn
        if current_sector:
            for i in range(self.sector_filter_combo.count()):
                if self.sector_filter_combo.itemData(i) == current_sector:
                    self.sector_filter_combo.setCurrentIndex(i)
                    break
        
        self.sector_filter_combo.blockSignals(False)
    
    def _load_scan_dates(self):
        """Load danh sách ngày quét vào dropdown"""
        self.date_combo.blockSignals(True)
        current_date = self.date_combo.currentData()
        self.date_combo.clear()
        
        # Option mặc định: Mới nhất
        self.date_combo.addItem("Mới nhất", None)
        
        # Load từ database
        dates = self.db_manager.get_available_scan_dates(limit=30)
        for date_str in dates:
            try:
                from datetime import datetime
                date_obj = datetime.strptime(date_str, '%Y-%m-%d')
                display = date_obj.strftime('%d/%m/%Y')
            except:
                display = date_str
            self.date_combo.addItem(display, date_str)
        
        # Khôi phục lựa chọn
        if current_date:
            for i in range(self.date_combo.count()):
                if self.date_combo.itemData(i) == current_date:
                    self.date_combo.setCurrentIndex(i)
                    break
        
        self.date_combo.blockSignals(False)
    
    def _on_sector_filter_changed(self, index: int):
        """Xử lý khi thay đổi filter ngành - Query lại từ DB"""
        self._load_previous_results()
    
    def _on_date_filter_changed(self, index: int):
        """Xử lý khi thay đổi ngày quét - Query lại từ DB"""
        self._load_previous_results()
    
    def _load_previous_results(self):
        """Load kết quả quét từ database theo ngày và ngành đã chọn"""
        # Lấy filter ngành hiện tại
        selected_sector = self.sector_filter_combo.currentData() if hasattr(self, 'sector_filter_combo') else None
        # Lấy ngày quét đã chọn (None = mới nhất)
        selected_date = self.date_combo.currentData() if hasattr(self, 'date_combo') else None
        
        results, scan_date = self.db_manager.get_latest_market_structure_by_sector(
            selected_sector, scan_date=selected_date
        )
        
        if not results:
            self.status_label.setText("Chưa có dữ liệu. Bấm 'Quét ngay' để bắt đầu.")
            return
        
        # Populate table từ dữ liệu DB
        self._populate_table_from_db(results)
        
        # Format ngày hiển thị
        try:
            from datetime import datetime
            date_obj = datetime.strptime(scan_date, '%Y-%m-%d')
            formatted_date = date_obj.strftime('%d/%m/%Y')
        except:
            formatted_date = scan_date
        
        if selected_sector:
            self.status_label.setText(f"📅 {formatted_date} - {len(results)} mã [{selected_sector}]")
        else:
            self.status_label.setText(f"📅 Dữ liệu ngày {formatted_date} - {len(results)} cổ phiếu")
    
    def _populate_table_from_db(self, results: List[dict]):
        """Đổ dữ liệu từ DB vào table (format khác với StockScore)"""
        self.table.setRowCount(0)
        self.table.setRowCount(len(results))
        
        for row, data in enumerate(results):
            # Checkbox để chọn so sánh
            checkbox = QCheckBox()
            checkbox.setProperty("symbol", data['symbol'])
            checkbox.stateChanged.connect(self._on_checkbox_changed)
            checkbox_widget = QWidget()
            checkbox_layout = QHBoxLayout(checkbox_widget)
            checkbox_layout.addWidget(checkbox)
            checkbox_layout.setAlignment(Qt.AlignCenter)
            checkbox_layout.setContentsMargins(0, 0, 0, 0)
            self.table.setCellWidget(row, 0, checkbox_widget)
            
            # Mã
            self.table.setItem(row, 1, QTableWidgetItem(data['symbol']))
            
            # Điểm tổng
            total_item = QTableWidgetItem(f"{data['total_score']:.2f}")
            total_item.setTextAlignment(Qt.AlignCenter)
            self._set_score_color(total_item, data['total_score'])
            self.table.setItem(row, 2, total_item)
            
            # Các điểm thành phần
            for col, key in enumerate(['trend_score', 'momentum_score', 
                                        'volume_score', 'volatility_score'], start=3):
                value = data.get(key, 0) or 0
                item = QTableWidgetItem(f"{value:.2f}")
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, item)
            
            # RS IBD
            rs_ibd = data.get('rs_ibd', 50) or 50
            rs_ibd_item = QTableWidgetItem(str(rs_ibd))
            rs_ibd_item.setTextAlignment(Qt.AlignCenter)
            self._set_rs_color(rs_ibd_item, rs_ibd)
            self.table.setItem(row, 7, rs_ibd_item)
            
            # Mansfield RS
            mansfield = data.get('mansfield_rs', 0) or 0
            mansfield_item = QTableWidgetItem(f"{mansfield:.1f}%")
            mansfield_item.setTextAlignment(Qt.AlignCenter)
            self._set_mansfield_color(mansfield_item, mansfield)
            self.table.setItem(row, 8, mansfield_item)
            
            # Leader Status (NEW - column 9)
            leader_status = data.get('leader_status', 'NEUTRAL') or 'NEUTRAL'
            leader_item = self._create_leader_item(leader_status)
            self.table.setItem(row, 9, leader_item)
            
            # Early Breakout / Pre-Breakout (column 10)
            is_breakout = data.get('is_early_breakout', 0)
            breakout_conf = data.get('breakout_confidence', 0) or 0
            signal_type = data.get('breakout_signal_type', 'NONE') or 'NONE'
            pre_breakout_stage = data.get('pre_breakout_stage', 'NONE') or 'NONE'
            pre_breakout_conf = data.get('pre_breakout_confidence', 0) or 0
            breakout_item = self._create_breakout_item(
                is_breakout, breakout_conf, signal_type,
                pre_breakout_stage, pre_breakout_conf
            )
            self.table.setItem(row, 10, breakout_item)

            
            # Tín hiệu (shifted to column 11)
            signal = data.get('signal', 'N/A') or 'N/A'
            p_bull = data.get('p_bullish', 0) or 0
            p_neut = data.get('p_neutral', 0) or 0
            p_bear = data.get('p_bearish', 0) or 0
            sig_conf = data.get('signal_confidence', 0) or 0
            
            signal_text = signal
            if sig_conf > 0:
                signal_text = f"{signal} ({sig_conf:.0%})"
            signal_item = QTableWidgetItem(signal_text)
            signal_item.setTextAlignment(Qt.AlignCenter)
            if p_bull > 0 or p_bear > 0:
                signal_item.setToolTip(
                    f"\U0001f7e2 Bullish: {p_bull:.1%}\n"
                    f"\U0001f7e1 Neutral: {p_neut:.1%}\n"
                    f"\U0001f534 Bearish: {p_bear:.1%}"
                )
                self._set_signal_color(signal_item, signal, p_bull, p_bear)
            else:
                self._set_signal_color_legacy(signal_item, signal)
            self.table.setItem(row, 11, signal_item)
            
            # Giá (shifted to column 12)
            close = data.get('close', 0) or 0
            if close > 0:
                price_item = QTableWidgetItem(f"{close:,.2f}")
                price_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            else:
                price_item = QTableWidgetItem("-")
                price_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 12, price_item)
            
            # RSI (shifted to column 13)
            rsi = data.get('rsi', 0) or 0
            if rsi > 0:
                rsi_item = QTableWidgetItem(f"{rsi:.2f}")
                rsi_item.setTextAlignment(Qt.AlignCenter)
            else:
                rsi_item = QTableWidgetItem("-")
                rsi_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 13, rsi_item)
            
            # Ghi chú (shifted to column 14)
            z_score = data.get('z_score_poc', 0) or 0
            mansfield_slope = data.get('mansfield_slope', 0) or 0
            note = generate_note(
                data.get('total_score', 0) or 0,
                rs_ibd,
                mansfield,
                z_score,
                signal,
                mansfield_slope
            )
            note_item = QTableWidgetItem(note)
            note_item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.table.setItem(row, 14, note_item)
    
    def _on_scan(self):
        """Bắt đầu quét cổ phiếu"""
        if self.worker and self.worker.isRunning():
            return
        
        # Cleanup previous worker to avoid stale signal connections
        if self.worker is not None:
            try:
                self.worker.finished.disconnect()
                self.worker.error.disconnect()
                self.worker.progress.disconnect()
            except RuntimeError:
                pass  # Already disconnected
            self.worker.deleteLater()
            self.worker = None
        
        self.scan_btn.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.status_label.setText("Đang quét...")
        
        # Chọn danh sách symbols
        symbols = self._get_selected_symbols()
        
        # Chạy worker
        self.worker = ScreenerWorker(symbols)
        self.worker.finished.connect(self._on_scan_finished)
        self.worker.error.connect(self._on_scan_error)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.start()
    
    def _get_selected_symbols(self) -> Optional[List[str]]:
        """Lấy danh sách symbols theo lựa chọn từ database"""
        watchlist_id = self.universe_combo.currentData()
        
        if watchlist_id is None:
            # Sử dụng mặc định từ screener
            return None
        
        # Lấy từ database
        symbols = self.db_manager.get_watchlist_stocks(watchlist_id)
        return symbols if symbols else None
    
    def _on_scan_finished(self, results: List[StockScore]):
        """Xử lý khi quét xong - Load từ DB để hiển thị"""
        self.scan_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        self._last_results = results
        
        # Kết quả đã được lưu trong screen_stocks() (screener.py)
        # UI chỉ load lại từ DB để hiển thị
        self._load_scan_dates()
        self._load_previous_results()
        self.status_label.setText(f"Đã quét xong {len(results)} mã")
    
    def _on_scan_error(self, error: str):
        """Xử lý lỗi"""
        self.scan_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText(f"Lỗi: {error}")
    
    def _populate_table(self, results: List[StockScore]):
        """Đổ dữ liệu vào table"""
        self.table.setRowCount(0)
        self.table.setRowCount(len(results))
        
        for row, score in enumerate(results):
            # Checkbox để chọn so sánh
            checkbox = QCheckBox()
            checkbox.setProperty("symbol", score.symbol)
            checkbox.stateChanged.connect(self._on_checkbox_changed)
            checkbox_widget = QWidget()
            checkbox_layout = QHBoxLayout(checkbox_widget)
            checkbox_layout.addWidget(checkbox)
            checkbox_layout.setAlignment(Qt.AlignCenter)
            checkbox_layout.setContentsMargins(0, 0, 0, 0)
            self.table.setCellWidget(row, 0, checkbox_widget)
            
            # Mã
            self.table.setItem(row, 1, QTableWidgetItem(score.symbol))
            
            # Điểm tổng
            total_item = QTableWidgetItem(f"{score.total_score:.2f}")
            total_item.setTextAlignment(Qt.AlignCenter)
            self._set_score_color(total_item, score.total_score)
            self.table.setItem(row, 2, total_item)
            
            # Các điểm thành phần
            for col, value in enumerate([
                score.trend_score, score.momentum_score, 
                score.volume_score, score.volatility_score
            ], start=3):
                item = QTableWidgetItem(f"{value:.2f}")
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, item)
            
            # RS IBD
            rs_ibd_item = QTableWidgetItem(str(score.rs_ibd))
            rs_ibd_item.setTextAlignment(Qt.AlignCenter)
            self._set_rs_color(rs_ibd_item, score.rs_ibd)
            self.table.setItem(row, 7, rs_ibd_item)
            
            # Mansfield RS
            mansfield_item = QTableWidgetItem(f"{score.mansfield_rs:.1f}%")
            mansfield_item.setTextAlignment(Qt.AlignCenter)
            self._set_mansfield_color(mansfield_item, score.mansfield_rs)
            self.table.setItem(row, 8, mansfield_item)
            
            # Leader Status (NEW - column 9)
            leader_status = getattr(score, 'leader_status', 'NEUTRAL') or 'NEUTRAL'
            leader_item = self._create_leader_item(leader_status)
            self.table.setItem(row, 9, leader_item)
            
            # Early Breakout / Pre-Breakout (column 10)
            is_breakout = getattr(score, 'is_early_breakout', False)
            breakout_conf = getattr(score, 'breakout_confidence', 0) or 0
            signal_type = getattr(score, 'breakout_signal_type', 'NONE') or 'NONE'
            pre_breakout_stage = getattr(score, 'pre_breakout_stage', 'NONE') or 'NONE'
            pre_breakout_conf = getattr(score, 'pre_breakout_confidence', 0) or 0
            breakout_item = self._create_breakout_item(
                is_breakout, breakout_conf, signal_type,
                pre_breakout_stage, pre_breakout_conf
            )
            self.table.setItem(row, 10, breakout_item)

            
            # Tín hiệu (shifted to column 11)
            p_bull = getattr(score, 'p_bullish', 0) or 0
            p_neut = getattr(score, 'p_neutral', 0) or 0
            p_bear = getattr(score, 'p_bearish', 0) or 0
            sig_conf = getattr(score, 'signal_confidence', 0) or 0
            
            signal_text = score.signal
            if sig_conf > 0:
                signal_text = f"{score.signal} ({sig_conf:.0%})"
            signal_item = QTableWidgetItem(signal_text)
            signal_item.setTextAlignment(Qt.AlignCenter)
            if p_bull > 0 or p_bear > 0:
                signal_item.setToolTip(
                    f"\U0001f7e2 Bullish: {p_bull:.1%}\n"
                    f"\U0001f7e1 Neutral: {p_neut:.1%}\n"
                    f"\U0001f534 Bearish: {p_bear:.1%}"
                )
                self._set_signal_color(signal_item, score.signal, p_bull, p_bear)
            else:
                self._set_signal_color_legacy(signal_item, score.signal)
            self.table.setItem(row, 11, signal_item)
            
            # Giá (shifted to column 12)
            _details = score.details or {}
            price = _details.get('close', 0)
            price_item = QTableWidgetItem(f"{price:,.2f}")
            price_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(row, 12, price_item)
            
            # RSI (shifted to column 13)
            rsi = _details.get('rsi', 0)
            rsi_item = QTableWidgetItem(f"{rsi:.2f}")
            rsi_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 13, rsi_item)
            
            # Ghi chú (shifted to column 14)
            z_score = _details.get('z_score_poc', 0) or 0
            note = generate_note(
                score.total_score,
                score.rs_ibd,
                score.mansfield_rs,
                z_score,
                score.signal,
                getattr(score, 'mansfield_slope', 0.0)
            )
            note_item = QTableWidgetItem(note)
            note_item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.table.setItem(row, 14, note_item)
    
    def _on_checkbox_changed(self, state: int):
        """Xử lý khi checkbox thay đổi"""
        checkbox = self.sender()
        if checkbox:
            symbol = checkbox.property("symbol")
            # PySide6: state là Qt.CheckState enum, so sánh với giá trị int (2 = Checked)
            if state == 2:  # Qt.CheckState.Checked.value
                self.chart_widget.add_symbol(symbol)
            else:
                self.chart_widget.remove_symbol(symbol)
    
    def _set_score_color(self, item: QTableWidgetItem, score: float):
        """Đặt màu theo điểm số"""
        if score >= 75:
            item.setForeground(QColor("#a6e3a1"))  # Xanh lá
        elif score >= 60:
            item.setForeground(QColor("#94e2d5"))  # Xanh ngọc
        elif score >= 40:
            item.setForeground(QColor("#f9e2af"))  # Vàng
        else:
            item.setForeground(QColor("#f38ba8"))  # Đỏ
    
    def _set_signal_color(self, item: QTableWidgetItem, signal: str,
                           p_bullish: float = 0, p_bearish: float = 0):
        """Đặt màu dựa trên probability (ưu tiên) hoặc string matching (fallback)"""
        if p_bullish >= 0.70:
            item.setForeground(QColor("#a6e3a1"))  # Xanh lá mạnh
            item.setFont(QFont("Segoe UI", 10, QFont.Bold))
        elif p_bullish >= 0.55:
            item.setForeground(QColor("#94e2d5"))  # Xanh ngọc
        elif p_bearish >= 0.70:
            item.setForeground(QColor("#f38ba8"))  # Đỏ đậm
            item.setFont(QFont("Segoe UI", 10, QFont.Bold))
        elif p_bearish >= 0.55:
            item.setForeground(QColor("#f38ba8"))  # Đỏ
        else:
            item.setForeground(QColor("#f9e2af"))  # Vàng (neutral)
    
    def _set_signal_color_legacy(self, item: QTableWidgetItem, signal: str):
        """Đặt màu theo tín hiệu (legacy string matching cho dữ liệu DB cũ)"""
        if "MUA MẠNH" in signal:
            item.setForeground(QColor("#a6e3a1"))
            item.setFont(QFont("Segoe UI", 10, QFont.Bold))
        elif "MUA" in signal:
            item.setForeground(QColor("#94e2d5"))
        elif "BÁN" in signal:
            item.setForeground(QColor("#f38ba8"))
        else:
            item.setForeground(QColor("#f9e2af"))
    
    def _set_rs_color(self, item: QTableWidgetItem, rs_value: int):
        """Đặt màu theo RS IBD ranking (1-99)"""
        if rs_value >= 80:
            item.setForeground(QColor("#a6e3a1"))  # Xanh lá - Rất mạnh
            item.setFont(QFont("Segoe UI", 10, QFont.Bold))
        elif rs_value >= 60:
            item.setForeground(QColor("#94e2d5"))  # Xanh ngọc - Mạnh
        elif rs_value >= 40:
            item.setForeground(QColor("#cdd6f4"))  # Trắng - Trung bình
        elif rs_value >= 20:
            item.setForeground(QColor("#f9e2af"))  # Vàng - Yếu
        else:
            item.setForeground(QColor("#f38ba8"))  # Đỏ - Rất yếu
    
    def _set_mansfield_color(self, item: QTableWidgetItem, value: float):
        """Đặt màu theo Mansfield RS (%)"""
        if value >= 10:
            item.setForeground(QColor("#a6e3a1"))  # Xanh lá - Outperform mạnh
            item.setFont(QFont("Segoe UI", 10, QFont.Bold))
        elif value >= 0:
            item.setForeground(QColor("#94e2d5"))  # Xanh ngọc - Outperform
        elif value >= -10:
            item.setForeground(QColor("#f9e2af"))  # Vàng - Underperform nhẹ
        else:
            item.setForeground(QColor("#f38ba8"))  # Đỏ - Underperform mạnh
    
    def _create_leader_item(self, leader_status: str) -> QTableWidgetItem:
        """
        Tạo item hiển thị Leader Status với icon và màu sắc phù hợp
        
        Status mapping:
        - SUPER_LEADER: 🏆 vàng kim, bold
        - LEADER: ⭐ xanh lá, bold  
        - EMERGING_LEADER: 📈 xanh ngọc
        - OUTPERFORMER: 📊 trắng
        - NEUTRAL: - xám
        - LAGGARD: ⬇ đỏ
        """
        icon_map = {
            'SUPER_LEADER': '🏆',
            'LEADER': '⭐',
            'EMERGING_LEADER': '📈',
            'OUTPERFORMER': '📊',
            'NEUTRAL': '-',
            'LAGGARD': '⬇'
        }
        
        color_map = {
            'SUPER_LEADER': '#f9e2af',   # Vàng kim
            'LEADER': '#a6e3a1',          # Xanh lá
            'EMERGING_LEADER': '#94e2d5', # Xanh ngọc
            'OUTPERFORMER': '#cdd6f4',    # Trắng
            'NEUTRAL': '#6c7086',         # Xám
            'LAGGARD': '#f38ba8'          # Đỏ
        }
        
        # Display text: icon only for compact view (vẫn rõ ràng)
        icon = icon_map.get(leader_status, '-')
        display_text = icon
        
        # Nếu là SUPER_LEADER hoặc LEADER, hiển thị thêm text ngắn
        if leader_status == 'SUPER_LEADER':
            display_text = '🏆 Super'
        elif leader_status == 'LEADER':
            display_text = '⭐ Leader'
        elif leader_status == 'EMERGING_LEADER':
            display_text = '📈 Emerging'
        
        item = QTableWidgetItem(display_text)
        item.setTextAlignment(Qt.AlignCenter)
        item.setForeground(QColor(color_map.get(leader_status, '#6c7086')))
        
        # Bold cho top leaders
        if leader_status in ['SUPER_LEADER', 'LEADER']:
            item.setFont(QFont("Segoe UI", 9, QFont.Bold))
        
        return item
    
    def _create_breakout_item(self, is_breakout: bool, confidence: float, 
                               signal_type: str = 'NONE',
                               pre_breakout_stage: str = 'NONE',
                               pre_breakout_confidence: float = 0) -> QTableWidgetItem:
        """
        Tạo item hiển thị Breakout / Pre-Breakout với icon và confidence %
        
        Priority: TRIGGERED > READY > WATCHING > NONE
        
        Signal types (TRIGGERED):
        - VCP: 🚀 (Volatility Contraction Pattern)
        - POCKET_PIVOT: 🎯 (Pocket Pivot)
        - STANDARD: ⚡ (Standard breakout)
        
        Pre-Breakout stages:
        - READY: 🔔 (Imminent breakout, 1-2 sessions)
        - WATCHING: 👀 (Conditions forming, 3-5 sessions)
        - NONE: - (No signals)
        
        Color by confidence:
        - >= 70: xanh lá, bold
        - >= 50: xanh ngọc
        - < 50: vàng / cam
        """
        # Convert từ DB (0/1) sang bool nếu cần
        is_breakout_bool = bool(is_breakout)
        
        # Priority 1: TRIGGERED (is_early_breakout = True)
        if is_breakout_bool and confidence > 0:
            # Chọn icon theo signal_type
            if signal_type == 'VCP':
                icon = "🚀"  # VCP pattern
            elif signal_type == 'POCKET_PIVOT':
                icon = "🎯"  # Pocket Pivot
            else:
                icon = "⚡"  # Standard breakout
            
            display_text = f"{icon} {confidence:.0f}%"
            item = QTableWidgetItem(display_text)
            item.setTextAlignment(Qt.AlignCenter)
            
            # Màu theo confidence level
            if confidence >= 70:
                item.setForeground(QColor("#a6e3a1"))  # Xanh lá
                item.setFont(QFont("Segoe UI", 9, QFont.Bold))
            elif confidence >= 50:
                item.setForeground(QColor("#94e2d5"))  # Xanh ngọc
            else:
                item.setForeground(QColor("#f9e2af"))  # Vàng
            
            return item
        
        # Priority 2: READY (Pre-breakout imminent)
        if pre_breakout_stage == 'READY' and pre_breakout_confidence > 0:
            display_text = f"🔔 {pre_breakout_confidence:.0f}%"
            item = QTableWidgetItem(display_text)
            item.setTextAlignment(Qt.AlignCenter)
            
            if pre_breakout_confidence >= 75:
                item.setForeground(QColor("#fab387"))  # Cam sáng
                item.setFont(QFont("Segoe UI", 9, QFont.Bold))
            else:
                item.setForeground(QColor("#f9e2af"))  # Vàng
            
            return item
        
        # Priority 3: WATCHING (Pre-breakout forming)
        if pre_breakout_stage == 'WATCHING' and pre_breakout_confidence > 0:
            display_text = f"👀 {pre_breakout_confidence:.0f}%"
            item = QTableWidgetItem(display_text)
            item.setTextAlignment(Qt.AlignCenter)
            item.setForeground(QColor("#89b4fa"))  # Xanh dương nhạt
            
            return item
        
        # Default: No signals
        item = QTableWidgetItem("-")
        item.setTextAlignment(Qt.AlignCenter)
        item.setForeground(QColor("#6c7086"))  # Xám
        return item




    def _on_cell_double_clicked(self, row: int, col: int):
        """Xử lý double click vào ô - Hiển thị popup chi tiết kỹ thuật"""
        symbol_item = self.table.item(row, 1)  # Cột 1 là Mã (sau checkbox)
        if symbol_item:
            symbol = symbol_item.text()
            dialog = StockDetailDialog(symbol, self)
            dialog.exec()
    
    def get_chart_widget(self) -> ScoreChartWidget:
        """Lấy chart widget để dùng bên ngoài nếu cần"""
        return self.chart_widget
