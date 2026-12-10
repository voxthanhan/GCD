#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
History Panel Component - Sidebar quản lý lịch sử phân tích
Hỗ trợ multi-select và xóa nhiều phiên cùng lúc
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QPushButton, QLabel, QFrame, QMessageBox, QAbstractItemView
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QIcon
from typing import Optional, List, Dict

from database.db_manager import get_db_manager


class HistoryItem(QListWidgetItem):
    """Item trong danh sách lịch sử"""
    
    def __init__(self, session_data: Dict):
        super().__init__()
        self.session_id = session_data['id']
        self.symbol = session_data['symbol']
        self.title = session_data.get('title', f"{self.symbol}")
        self.created_at = session_data.get('created_at', '')
        
        # Hiển thị
        self.setText(f"{self.symbol}\n{self.title[:30]}...")
        self.setToolTip(f"ID: {self.session_id}\n{self.created_at}")


class HistoryPanel(QWidget):
    """Panel lịch sử phân tích bên trái - hỗ trợ multi-select"""
    
    # Signals
    session_selected = Signal(int)  # Khi chọn một phiên
    new_chat_requested = Signal()   # Khi bấm New Chat
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = get_db_manager()
        self._setup_ui()
        self._load_sessions()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        
        # Header
        header = QFrame()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(10, 10, 10, 10)
        
        title_label = QLabel("Lịch sử")
        title_label.setObjectName("titleLabel")
        title_label.setFont(QFont("Segoe UI", 14, QFont.Bold))
        header_layout.addWidget(title_label)
        header_layout.addStretch()
        
        layout.addWidget(header)
        
        # New Chat button
        self.new_chat_btn = QPushButton("+ Phân tích mới")
        self.new_chat_btn.setObjectName("primaryButton")
        self.new_chat_btn.clicked.connect(self._on_new_chat)
        layout.addWidget(self.new_chat_btn)
        
        # Session list với multi-selection
        self.session_list = QListWidget()
        self.session_list.setSpacing(4)
        self.session_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.session_list.itemClicked.connect(self._on_session_clicked)
        self.session_list.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.session_list)
        
        # Selection toolbar
        toolbar = QFrame()
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(5, 5, 5, 5)
        toolbar_layout.setSpacing(5)
        
        # Select All button
        self.select_all_btn = QPushButton("Chọn tất cả")
        self.select_all_btn.setFixedHeight(28)
        self.select_all_btn.clicked.connect(self._on_select_all)
        toolbar_layout.addWidget(self.select_all_btn)
        
        # Deselect All button  
        self.deselect_btn = QPushButton("Bỏ chọn")
        self.deselect_btn.setFixedHeight(28)
        self.deselect_btn.clicked.connect(self._on_deselect_all)
        toolbar_layout.addWidget(self.deselect_btn)
        
        layout.addWidget(toolbar)
        
        # Selection counter
        self.selection_label = QLabel("Đã chọn: 0 phiên")
        self.selection_label.setStyleSheet("color: #888; font-size: 12px; padding: 0 10px;")
        layout.addWidget(self.selection_label)
        
        # Delete button
        self.delete_btn = QPushButton("🗑️ Xóa phiên đã chọn")
        self.delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #dc3545;
                color: white;
                border: none;
                padding: 8px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #c82333;
            }
            QPushButton:disabled {
                background-color: #6c757d;
            }
        """)
        self.delete_btn.clicked.connect(self._on_delete_sessions)
        self.delete_btn.setEnabled(False)
        layout.addWidget(self.delete_btn)
    
    def _load_sessions(self):
        """Tải danh sách phiên từ database"""
        self.session_list.clear()
        
        sessions = self.db_manager.list_sessions(limit=50)
        
        for session in sessions:
            item = HistoryItem(session)
            self.session_list.addItem(item)
        
        self._update_selection_ui()
    
    def _on_new_chat(self):
        """Xử lý khi bấm New Chat"""
        self.session_list.clearSelection()
        self._update_selection_ui()
        self.new_chat_requested.emit()
    
    def _on_session_clicked(self, item: HistoryItem):
        """Xử lý khi click một phiên - emit signal để load session"""
        if isinstance(item, HistoryItem):
            self.session_selected.emit(item.session_id)
    
    def _on_selection_changed(self):
        """Cập nhật UI khi selection thay đổi"""
        self._update_selection_ui()
    
    def _update_selection_ui(self):
        """Cập nhật counter và trạng thái nút"""
        selected_count = len(self.session_list.selectedItems())
        total_count = self.session_list.count()
        
        self.selection_label.setText(f"Đã chọn: {selected_count}/{total_count} phiên")
        self.delete_btn.setEnabled(selected_count > 0)
        self.delete_btn.setText(
            f"🗑️ Xóa {selected_count} phiên" if selected_count > 0 
            else "🗑️ Xóa phiên đã chọn"
        )
    
    def _on_select_all(self):
        """Chọn tất cả phiên"""
        self.session_list.selectAll()
    
    def _on_deselect_all(self):
        """Bỏ chọn tất cả"""
        self.session_list.clearSelection()
    
    def _on_delete_sessions(self):
        """Xử lý xóa các phiên đã chọn"""
        selected_items = self.session_list.selectedItems()
        if not selected_items:
            return
        
        count = len(selected_items)
        
        # Xác nhận xóa
        if count == 1:
            msg = f"Bạn có chắc muốn xóa phiên phân tích {selected_items[0].symbol}?"
        else:
            symbols = ", ".join([item.symbol for item in selected_items[:5]])
            if count > 5:
                symbols += f" và {count - 5} phiên khác"
            msg = f"Bạn có chắc muốn xóa {count} phiên phân tích?\n\n{symbols}"
        
        reply = QMessageBox.question(
            self, 
            "Xác nhận xóa",
            msg,
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # Thu thập IDs và xóa batch
            session_ids = [item.session_id for item in selected_items]
            deleted = self.db_manager.delete_sessions_batch(session_ids)
            
            # Reload và thông báo
            self._load_sessions()
            self.new_chat_requested.emit()
            
            QMessageBox.information(
                self,
                "Hoàn tất",
                f"Đã xóa thành công {deleted} phiên phân tích."
            )
    
    def refresh(self):
        """Làm mới danh sách phiên"""
        self._load_sessions()
    
    def select_session(self, session_id: int):
        """Chọn một phiên theo ID"""
        for i in range(self.session_list.count()):
            item = self.session_list.item(i)
            if isinstance(item, HistoryItem) and item.session_id == session_id:
                self.session_list.setCurrentItem(item)
                self._update_selection_ui()
                break
