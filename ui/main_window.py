#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main Window - Giao diện chính của ứng dụng Stock AI
"""

import os
import logging
from pathlib import Path
from typing import Optional, List

# Setup logger
logger = logging.getLogger(__name__)

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QTabWidget, QLineEdit, QPushButton, QLabel, QFrame,
    QFileDialog, QMessageBox, QTextEdit, QComboBox
)
from PySide6.QtCore import Qt, Signal, QThread, Slot
from PySide6.QtGui import QFont, QAction

from ui.components.chat_list import ChatListWidget
from ui.components.history_panel import HistoryPanel
from ui.components.screener_tab import ScreenerTab
from ui.components.sector_tab import SectorTab
from ui.components.export_tab import ExportTab
from ui.components.radar_tab import RadarTab
from ui.components.decision_layer_widget import DecisionLayerWidget
from database.db_manager import get_db_manager
from core.analysis_service import get_analysis_service
from utils.paths import STYLES_DIR


class AnalysisWorker(QThread):
    """Worker thread cho việc phân tích cổ phiếu"""
    
    finished = Signal(dict)  # Kết quả phân tích
    error = Signal(str)      # Thông báo lỗi
    
    def __init__(self, symbol: str, query: str, 
                 attachments: List[str] = None,
                 attachment_types: List[str] = None,
                 style: str = 'standard'):
        super().__init__()
        self.symbol = symbol
        self.query = query
        self.attachments = attachments or []
        self.attachment_types = attachment_types or []
        self.style = style
    
    def run(self):
        try:
            logger.info(f"[AnalysisWorker] Bắt đầu phân tích: {self.symbol} (style={self.style})")
            logger.debug(f"[AnalysisWorker] Query: {self.query}")
            logger.debug(f"[AnalysisWorker] Attachments: {self.attachments}")
            
            service = get_analysis_service()
            result = service.analyze_stock(
                symbol=self.symbol,
                user_query=self.query,
                attachments=self.attachments,
                attachment_types=self.attachment_types,
                style=self.style
            )
            logger.info(f"[AnalysisWorker] Phân tích hoàn tất: {self.symbol}")
            self.finished.emit(result)
        except Exception as e:
            logger.error(f"[AnalysisWorker] Lỗi phân tích {self.symbol}: {e}", exc_info=True)
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Cửa sổ chính của ứng dụng"""
    
    # Class-level cache cho stylesheets (tránh đọc file lặp lại)
    _stylesheet_cache = {}
    
    def __init__(self):
        super().__init__()
        logger.info("[MainWindow] Khởi tạo cửa sổ chính...")
        self.db_manager = get_db_manager()
        self.current_session_id = None
        self.attachments = []        # Danh sách file đính kèm
        self.attachment_types = []   # Loại file tương ứng
        self.worker = None
        
        self._setup_ui()
        self._load_stylesheet()
        self._connect_signals()
        logger.info("[MainWindow] Khởi tạo hoàn tất")
    
    def _setup_ui(self):
        """Thiết lập giao diện"""
        self.setWindowTitle("GIA CÁT DỰ - THUA GIA CÁT LƯỢNG MỖI CÁI QUẠT")
        self.setMinimumSize(1200, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # Tab widget
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)
        
        # ===== TAB 1: PHÂN TÍCH =====
        analysis_tab = QWidget()
        analysis_layout = QHBoxLayout(analysis_tab)
        analysis_layout.setContentsMargins(0, 0, 0, 0)
        
        # Splitter chia sidebar và chat area
        splitter = QSplitter(Qt.Horizontal)
        
        # Sidebar (30%) - Lịch sử
        self.history_panel = HistoryPanel()
        self.history_panel.setMaximumWidth(300)
        splitter.addWidget(self.history_panel)
        
        # Chat area (70%)
        chat_area = QWidget()
        chat_layout = QVBoxLayout(chat_area)
        chat_layout.setContentsMargins(10, 10, 10, 10)
        chat_layout.setSpacing(10)
        
        # Header
        header_frame = QFrame()
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(0, 0, 0, 10)
        
        self.symbol_label = QLabel("Nhập mã cổ phiếu để phân tích")
        self.symbol_label.setObjectName("titleLabel")
        self.symbol_label.setFont(QFont("Segoe UI", 16, QFont.Bold))
        header_layout.addWidget(self.symbol_label)
        
        header_layout.addStretch()
        
        # Nút Dashboard (Toggle Sidebar)
        self.dashboard_btn = QPushButton("📊 Dashboard")
        self.dashboard_btn.setCheckable(True)
        self.dashboard_btn.setObjectName("secondaryButton")
        self.dashboard_btn.setToolTip("Hiện/Ẩn bảng điều khiển chi tiết (Decision Layer)")
        self.dashboard_btn.setAccessibleName("Toggle Dashboard")
        header_layout.addWidget(self.dashboard_btn)
        
        chat_layout.addWidget(header_frame)
        
        # Chat list (hiển thị hội thoại)
        self.chat_list = ChatListWidget()
        chat_layout.addWidget(self.chat_list, 1)
        
        # Attachments display
        self.attachments_label = QLabel()
        self.attachments_label.setWordWrap(True)
        self.attachments_label.setStyleSheet("color: #94e2d5; font-size: 11px;")
        self.attachments_label.setVisible(False)
        chat_layout.addWidget(self.attachments_label)
        
        # Input area
        input_frame = QFrame()
        input_layout = QHBoxLayout(input_frame)
        input_layout.setContentsMargins(0, 10, 0, 0)
        input_layout.setSpacing(8)
        
        # Symbol input
        self.symbol_input = QLineEdit()
        self.symbol_input.setPlaceholderText("Mã CP (VD: FPT)")
        self.symbol_input.setMaximumWidth(100)
        self.symbol_input.setAccessibleName("Stock Symbol")
        self.symbol_input.setAccessibleDescription("Enter stock symbol like FPT, VNM, VIC")
        input_layout.addWidget(self.symbol_input)
        
        # Style combo box
        self.style_combo = QComboBox()
        self.style_combo.addItem("Standard", "standard")
        self.style_combo.addItem("Smart Money (SMC)", "smc")
        self.style_combo.addItem("Wyckoff", "wyckoff")
        self.style_combo.addItem("Elliott Wave", "elliott")
        self.style_combo.addItem("Ichimoku", "ichimoku")
        self.style_combo.addItem("Nhanh", "quick")
        self.style_combo.setToolTip("Chọn phong cách phân tích")
        self.style_combo.setMaximumWidth(150)
        self.style_combo.setAccessibleName("Analysis Style")
        input_layout.addWidget(self.style_combo)
        
        # Query input
        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText("Nhập câu hỏi (VD: Phân tích mã này, có nên mua không?)")
        self.query_input.returnPressed.connect(self._on_analyze)
        self.query_input.setAccessibleName("Analysis Question")
        self.query_input.setAccessibleDescription("Enter your analysis question or leave empty for default")
        input_layout.addWidget(self.query_input, 1)
        
        # Attach button
        self.attach_btn = QPushButton("📎")
        self.attach_btn.setToolTip("Đính kèm file (Ảnh, JSON)")
        self.attach_btn.setMaximumWidth(40)
        self.attach_btn.setAccessibleName("Attach File")
        self.attach_btn.clicked.connect(self._on_attach_file)
        input_layout.addWidget(self.attach_btn)
        
        # Analyze button
        self.analyze_btn = QPushButton("Phân tích")
        self.analyze_btn.setObjectName("primaryButton")
        self.analyze_btn.setAccessibleName("Analyze Stock")
        self.analyze_btn.clicked.connect(self._on_analyze)
        input_layout.addWidget(self.analyze_btn)
        
        chat_layout.addWidget(input_frame)
        
        splitter.addWidget(chat_area)
        
        # Sidebar Phải (Decision Layer Dashboard)
        self.decision_layer_widget = DecisionLayerWidget()
        self.decision_layer_widget.setMinimumWidth(320)
        self.decision_layer_widget.setMaximumWidth(550)
        self.decision_layer_widget.setVisible(False)
        splitter.addWidget(self.decision_layer_widget)
        
        # Thiết lập tỷ lệ splitter (20% - 50% - 30%)
        splitter.setSizes([240, 600, 360])
        
        analysis_layout.addWidget(splitter)
        self.tab_widget.addTab(analysis_tab, "📊 Phân tích")
        
        # ===== TAB 2: XẾP HẠNG =====
        self.screener_tab = ScreenerTab()
        self.tab_widget.addTab(self.screener_tab, "🏆 Xếp hạng")
        
        # ===== TAB 3: DÒNG TIỀN NGÀNH =====
        self.sector_tab = SectorTab()
        self.tab_widget.addTab(self.sector_tab, "🌊 Dòng tiền Ngành")
        
        # ===== TAB 4: XUẤT DỮ LIỆU =====
        self.export_tab = ExportTab()
        self.tab_widget.addTab(self.export_tab, "📤 Xuất dữ liệu")
        
        # ===== TAB 5: RADAR MARKET =====
        self.radar_tab = RadarTab()
        self.tab_widget.addTab(self.radar_tab, "🎯 Radar")
        
        # Menu bar
        self._setup_menu()
    
    def _setup_menu(self):
        """Thiết lập menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        new_action = QAction("Phân tích mới", self)
        new_action.setShortcut("Ctrl+N")
        new_action.triggered.connect(self._on_new_chat)
        file_menu.addAction(new_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("Thoát", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # View menu
        view_menu = menubar.addMenu("View")
        
        dark_action = QAction("Dark Mode", self)
        dark_action.triggered.connect(lambda: self._load_stylesheet("dark"))
        view_menu.addAction(dark_action)
        
        light_action = QAction("Light Mode", self)
        light_action.triggered.connect(lambda: self._load_stylesheet("light"))
        view_menu.addAction(light_action)
    
    def _load_stylesheet(self, theme: str = "dark"):
        """Tải stylesheet (với cache để tránh đọc file lặp lại)"""
        logger.debug(f"[MainWindow] Đang tải theme: {theme}")
        
        # Kiểm tra cache trước
        if theme not in self._stylesheet_cache:
            qss_file = STYLES_DIR / f"{theme}.qss"
            if qss_file.exists():
                with open(qss_file, 'r', encoding='utf-8') as f:
                    self._stylesheet_cache[theme] = f.read()
        
        # Áp dụng stylesheet từ cache
        if theme in self._stylesheet_cache:
            self.setStyleSheet(self._stylesheet_cache[theme])
    
    def _connect_signals(self):
        """Kết nối các signal"""
        self.history_panel.session_selected.connect(self._on_session_selected)
        self.history_panel.new_chat_requested.connect(self._on_new_chat)
        self.screener_tab.stock_selected.connect(self._on_stock_selected_from_screener)
        self.dashboard_btn.clicked.connect(self._toggle_dashboard)
        self.decision_layer_widget.close_requested.connect(lambda: self._toggle_dashboard(False))

    def _toggle_dashboard(self, checked=None):
        """Hiện/Ẩn sidebar Dashboad"""
        if checked is None:
            checked = self.dashboard_btn.isChecked()
        
        self.dashboard_btn.setChecked(checked)
        self.decision_layer_widget.setVisible(checked)
        
        if checked:
            logger.info("[MainWindow] Hiện Dashboard Decision Layer")
        else:
            logger.info("[MainWindow] Ẩn Dashboard Decision Layer")
    
    def _on_new_chat(self):
        """Bắt đầu phiên mới"""
        logger.info("[MainWindow] Tạo phiên chat mới")
        self.current_session_id = None
        self.chat_list.clear_messages()
        self.symbol_input.clear()
        self.query_input.clear()
        self._clear_attachments()
        self.symbol_label.setText("Nhập mã cổ phiếu để phân tích")
        
        # Clear Decision Layer Dashboard
        self.decision_layer_widget.clear()
        self._toggle_dashboard(False)
    
    def _on_session_selected(self, session_id: int):
        """Khi chọn một phiên từ lịch sử"""
        logger.info(f"[MainWindow] Chọn session: {session_id}")
        self.current_session_id = session_id
        session = self.db_manager.get_session(session_id)
        
        if session:
            self.symbol_label.setText(f"📈 {session['symbol']}")
            self.symbol_input.setText(session['symbol'])
            
            # Load messages
            messages = self.db_manager.get_session_messages(session_id)
            self.chat_list.load_messages(messages)
            
            # Load Decision Layer cho session
            decision_layer = self.db_manager.get_latest_decision_layer(session_id)
            if decision_layer:
                self.decision_layer_widget.update_data(
                    decision_layer.get('method_states', []),
                    decision_layer.get('confluence'),
                    trading_scenarios=decision_layer.get('trading_scenarios', []),
                    visual_analysis=decision_layer.get('visual_analysis'),
                    current_price=decision_layer.get('current_price', 0),
                    key_insights=decision_layer.get('key_insights', []),
                    risk_factors=decision_layer.get('risk_factors', [])
                )
                self._toggle_dashboard(True)
            else:
                self.decision_layer_widget.clear()
                self._toggle_dashboard(False)
    
    def _on_stock_selected_from_screener(self, symbol: str):
        """Khi chọn mã từ tab screener"""
        logger.info(f"[MainWindow] Chọn mã từ screener: {symbol}")
        self.tab_widget.setCurrentIndex(0)  # Chuyển sang tab phân tích
        self.symbol_input.setText(symbol)
        self.query_input.setText(f"Phân tích chi tiết mã {symbol}, có nên mua không?")
        self.query_input.setFocus()
    
    def _on_attach_file(self):
        """Đính kèm file"""
        logger.debug("[MainWindow] Mở dialog chọn file đính kèm")
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn file đính kèm",
            "",
            "Tất cả (*.png *.jpg *.jpeg *.webp *.json);;Ảnh (*.png *.jpg *.jpeg *.webp);;JSON (*.json)"
        )
        
        if files:
            logger.info(f"[MainWindow] Đính kèm {len(files)} file(s)")
            for file_path in files:
                ext = Path(file_path).suffix.lower()
                if ext in ['.png', '.jpg', '.jpeg', '.webp', '.gif']:
                    self.attachments.append(file_path)
                    self.attachment_types.append('image')
                    logger.debug(f"[MainWindow] Thêm ảnh: {Path(file_path).name}")
                elif ext == '.json':
                    self.attachments.append(file_path)
                    self.attachment_types.append('json')
                    logger.debug(f"[MainWindow] Thêm JSON: {Path(file_path).name}")
            
            self._update_attachments_display()
    
    def _update_attachments_display(self):
        """Cập nhật hiển thị file đính kèm"""
        if self.attachments:
            names = [Path(f).name for f in self.attachments]
            self.attachments_label.setText(f"📎 Đính kèm: {', '.join(names)}")
            self.attachments_label.setVisible(True)
        else:
            self.attachments_label.setVisible(False)
    
    def _clear_attachments(self):
        """Xóa file đính kèm"""
        self.attachments.clear()
        self.attachment_types.clear()
        self.attachments_label.setVisible(False)
    
    def _on_analyze(self):
        """Bắt đầu phân tích"""
        symbol = self.symbol_input.text().strip().upper()
        query = self.query_input.text().strip()
        
        logger.info(f"[MainWindow] Yêu cầu phân tích: {symbol}")
        logger.debug(f"[MainWindow] Query: {query}")
        logger.debug(f"[MainWindow] Số file đính kèm: {len(self.attachments)}")
        
        if not symbol:
            logger.warning("[MainWindow] Thiếu mã cổ phiếu")
            QMessageBox.warning(self, "Thiếu thông tin", "Vui lòng nhập mã cổ phiếu")
            return
        
        if not query:
            query = f"Phân tích kỹ thuật mã {symbol}, đánh giá xu hướng và khuyến nghị giao dịch"
        
        # Disable input
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setText("Đang phân tích...")
        
        # Tạo hoặc sử dụng session
        if not self.current_session_id:
            self.current_session_id = self.db_manager.create_session(symbol)
            self.history_panel.refresh()
        
        # Thêm tin nhắn user
        self.chat_list.add_message(query, 'user')
        self.db_manager.add_message(
            self.current_session_id, 'user', query, self.attachments.copy()
        )
        
        # Update header
        self.symbol_label.setText(f"📈 {symbol} - Đang phân tích...")
        
        # Lấy style đã chọn
        selected_style = self.style_combo.currentData()
        logger.info(f"[MainWindow] Style đã chọn: {selected_style}")
        
        # Disconnect và dừng worker cũ nếu còn tồn tại (tránh signal bị gọi nhiều lần)
        if self.worker is not None:
            try:
                self.worker.finished.disconnect(self._on_analysis_finished)
                self.worker.error.disconnect(self._on_analysis_error)
            except RuntimeError:
                pass  # Already disconnected
            if self.worker.isRunning():
                logger.warning("[MainWindow] Worker cũ vẫn đang chạy, đang dừng...")
                self.worker.quit()
                self.worker.wait(1000)  # Wait max 1 second
        
        # Chạy worker mới
        self.worker = AnalysisWorker(
            symbol, query, 
            self.attachments.copy(), 
            self.attachment_types.copy(),
            style=selected_style
        )
        self.worker.finished.connect(self._on_analysis_finished)
        self.worker.error.connect(self._on_analysis_error)
        self.worker.start()
        
        # Clear input
        self.query_input.clear()
        self._clear_attachments()
    
    @Slot(dict)
    def _on_analysis_finished(self, result: dict):
        """Xử lý khi phân tích hoàn tất"""
        logger.info(f"[MainWindow] Nhận kết quả phân tích: success={result.get('success')}")
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("Phân tích")
        
        if result.get('success'):
            symbol = result.get('symbol', '')
            logger.info(f"[MainWindow] Phân tích thành công: {symbol}")
            analysis = result.get('analysis', 'Không có kết quả')
            
            # Lấy Decision Layer data từ result
            method_states = result.get('method_states', [])
            confluence = result.get('confluence', None)
            trading_scenarios = result.get('trading_scenarios', [])
            visual_analysis = result.get('visual_analysis', None)
            
            # Thêm tin nhắn AI - lưu kèm Decision Layer
            decision_layer_data = None
            price = result.get('current_price', 0)
            if method_states or confluence:
                decision_layer_data = {
                    'method_states': method_states,
                    'confluence': confluence,
                    'trading_scenarios': trading_scenarios,
                    'visual_analysis': visual_analysis,
                    'current_price': price,  # Lưu thêm giá để history hiển thị đúng %
                    'key_insights': result.get('key_insights', []),
                    'risk_factors': result.get('risk_factors', [])
                }
            
            self.chat_list.add_message(analysis, 'ai')
            self.db_manager.add_message(
                self.current_session_id, 'ai', analysis,
                decision_layer_data=decision_layer_data
            )
            
            # Update header
            price = result.get('current_price', 0)
            change_pct = result.get('price_change_pct', 0)
            sign = "+" if change_pct >= 0 else ""
            self.symbol_label.setText(f"📈 {symbol} | {price:,.0f} ({sign}{change_pct:.2f}%)")
            
            # Update Decision Layer widget
            
            if method_states or confluence:
                # Lấy thêm key_insights và risk_factors
                key_insights = result.get('key_insights', [])
                risk_factors = result.get('risk_factors', [])
                
                logger.info(f"[MainWindow] Cập nhật Decision Layer: {len(method_states)} methods")
                self.decision_layer_widget.update_data(
                    method_states, 
                    confluence,
                    trading_scenarios=trading_scenarios,
                    visual_analysis=visual_analysis,
                    current_price=price,
                    key_insights=key_insights,
                    risk_factors=risk_factors
                )
                # Tự động hiện Dashboard khi có kết quả mới
                self._toggle_dashboard(True)
            else:
                logger.debug("[MainWindow] Không có dữ liệu Decision Layer")
                # Không ẩn dashboard hiện có nếu kết quả mới không có data (giữ trạng thái cũ hoặc ẩn tùy ý)
                # Ở đây ta chọn ẩn nếu kết quả mới "trống" hoàn toàn cho session này
                self.decision_layer_widget.setVisible(False)
                self.dashboard_btn.setChecked(False)
        else:
            error_msg = result.get('error', 'Lỗi không xác định')
            logger.error(f"[MainWindow] Phân tích thất bại: {error_msg}")
            self.chat_list.add_message(f"❌ Lỗi: {error_msg}", 'ai')
            self.symbol_label.setText("Lỗi phân tích")
            self.decision_layer_widget.setVisible(False)
    
    @Slot(str)
    def _on_analysis_error(self, error: str):
        """Xử lý lỗi"""
        logger.error(f"[MainWindow] Lỗi từ worker: {error}")
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("Phân tích")
        self.chat_list.add_message(f"❌ Lỗi: {error}", 'ai')
        self.symbol_label.setText("Lỗi phân tích")
    
    def closeEvent(self, event):
        """Xử lý khi đóng cửa sổ"""
        logger.info("[MainWindow] Đóng ứng dụng...")
        # Dừng worker nếu đang chạy
        if self.worker and self.worker.isRunning():
            logger.debug("[MainWindow] Dừng worker thread")
            self.worker.quit()
            self.worker.wait()
        
        event.accept()
