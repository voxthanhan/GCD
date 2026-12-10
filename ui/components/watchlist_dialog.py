#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Watchlist Dialog - Dialog quản lý danh sách cổ phiếu (v2 - 2-Panel Layout)
Panel trái: QTreeWidget phân nhóm theo sector_classification
Panel phải: QTableWidget 3 cột (Mã | Ngành | Thuộc DS khác)
"""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTreeWidget, QTreeWidgetItem,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QPushButton, QLabel, QLineEdit, QMessageBox, QFrame,
    QInputDialog, QSplitter, QWidget
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QColor, QIcon

from database.db_manager import get_db_manager

# Tên nhóm sector_classification → tên hiển thị
SECTOR_GROUP_LABELS = {
    'cyclical': '📁 Chu kỳ (Cyclical)',
    'defensive': '📁 Phòng thủ (Defensive)',
    'growth': '📁 Tăng trưởng (Growth)',
}
GROUP_OTHER = '📁 Ngành khác'
GROUP_CUSTOM = '📋 DS Tùy chỉnh'


class WatchlistDialog(QDialog):
    """Dialog quản lý danh sách cổ phiếu - 2-panel layout"""
    
    watchlist_changed = Signal()  # Signal khi có thay đổi
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = get_db_manager()
        self.current_watchlist_id = None
        self.current_watchlist_name = None
        
        # Cache: sector_classification từ YAML
        self._sector_classification = {}
        # Cache: tất cả watchlist data cho cross-reference
        self._all_watchlists = []
        # Cache: mapping symbol → list of watchlist names (cho cột "Thuộc DS")
        self._symbol_to_watchlists = {}
        
        self._setup_ui()
        self._connect_signals()
        self._load_tree()
    
    def _setup_ui(self):
        """Thiết lập giao diện 2-panel"""
        self.setWindowTitle("Quản lý danh sách & Ngành")
        self.setMinimumSize(850, 600)
        self.setModal(True)
        
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(8)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # ===== SPLITTER: LEFT + RIGHT =====
        self.splitter = QSplitter(Qt.Horizontal)
        
        # ── LEFT PANEL: Tree + Search + Buttons ──
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 5, 0)
        left_layout.setSpacing(6)
        
        # Search watchlist
        self.search_watchlist = QLineEdit()
        self.search_watchlist.setPlaceholderText("🔍 Tìm danh sách...")
        self.search_watchlist.setClearButtonEnabled(True)
        left_layout.addWidget(self.search_watchlist)
        
        # TreeWidget
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setAnimated(True)
        self.tree.setIndentation(18)
        self.tree.setAlternatingRowColors(True)
        self.tree.setStyleSheet("""
            QTreeWidget {
                font-size: 11px;
            }
            QTreeWidget::item {
                padding: 3px 0;
            }
            QTreeWidget::item:selected {
                background: #45475a;
            }
        """)
        left_layout.addWidget(self.tree, 1)
        
        # Buttons tạo/đổi tên/xóa danh sách
        tree_btn_frame = QFrame()
        tree_btn_layout = QHBoxLayout(tree_btn_frame)
        tree_btn_layout.setContentsMargins(0, 0, 0, 0)
        tree_btn_layout.setSpacing(4)
        
        self.add_list_btn = QPushButton("+ Tạo mới")
        self.add_list_btn.setToolTip("Tạo danh sách mới")
        tree_btn_layout.addWidget(self.add_list_btn)
        
        self.rename_list_btn = QPushButton("✏ Đổi tên")
        self.rename_list_btn.setToolTip("Đổi tên danh sách đang chọn")
        tree_btn_layout.addWidget(self.rename_list_btn)
        
        self.del_list_btn = QPushButton("− Xóa")
        self.del_list_btn.setToolTip("Xóa danh sách đang chọn")
        tree_btn_layout.addWidget(self.del_list_btn)
        
        left_layout.addWidget(tree_btn_frame)
        
        self.splitter.addWidget(left_widget)
        
        # ── RIGHT PANEL: Header + Filter + Table + Add ──
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(5, 0, 0, 0)
        right_layout.setSpacing(6)
        
        # Header: tên watchlist + thông tin
        self.right_header = QLabel("Chọn danh sách bên trái")
        self.right_header.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.right_header.setStyleSheet("color: #cdd6f4; padding: 2px 0;")
        right_layout.addWidget(self.right_header)
        
        # Filter + Add row
        filter_frame = QFrame()
        filter_layout = QHBoxLayout(filter_frame)
        filter_layout.setContentsMargins(0, 0, 0, 0)
        filter_layout.setSpacing(6)
        
        self.filter_stocks = QLineEdit()
        self.filter_stocks.setPlaceholderText("🔍 Lọc mã...")
        self.filter_stocks.setClearButtonEnabled(True)
        self.filter_stocks.setMaximumWidth(160)
        filter_layout.addWidget(self.filter_stocks)
        
        filter_layout.addStretch()
        
        self.symbol_input = QLineEdit()
        self.symbol_input.setPlaceholderText("Nhập mã (VD: FPT, VCB, MBB)")
        self.symbol_input.setMinimumWidth(180)
        filter_layout.addWidget(self.symbol_input)
        
        self.add_stock_btn = QPushButton("Thêm")
        self.add_stock_btn.setObjectName("primaryButton")
        self.add_stock_btn.setMinimumWidth(60)
        filter_layout.addWidget(self.add_stock_btn)
        
        self.remove_stock_btn = QPushButton("Xóa chọn")
        self.remove_stock_btn.setMinimumWidth(70)
        filter_layout.addWidget(self.remove_stock_btn)
        
        right_layout.addWidget(filter_frame)
        
        # TableWidget 3 cột
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Mã", "Ngành", "Thuộc DS khác"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.setStyleSheet("""
            QTableWidget {
                font-size: 11px;
            }
            QHeaderView::section {
                background: #313244;
                color: #cdd6f4;
                padding: 4px;
                border: 1px solid #45475a;
                font-weight: bold;
            }
        """)
        
        # Column widths
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 70)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        self.table.setColumnWidth(1, 120)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        
        right_layout.addWidget(self.table, 1)
        
        self.splitter.addWidget(right_widget)
        
        # Splitter proportions: 30% left, 70% right
        self.splitter.setSizes([260, 590])
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        
        main_layout.addWidget(self.splitter, 1)
        
        # ===== FOOTER =====
        footer = QFrame()
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 6, 0, 0)
        
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #a6adc8;")
        footer_layout.addWidget(self.status_label)
        footer_layout.addStretch()
        
        self.close_btn = QPushButton("Đóng")
        self.close_btn.clicked.connect(self.accept)
        self.close_btn.setMinimumWidth(80)
        footer_layout.addWidget(self.close_btn)
        
        main_layout.addWidget(footer)
    
    def _connect_signals(self):
        """Kết nối signals"""
        self.tree.currentItemChanged.connect(self._on_tree_item_selected)
        self.add_list_btn.clicked.connect(self._on_add_watchlist)
        self.rename_list_btn.clicked.connect(self._on_rename_watchlist)
        self.del_list_btn.clicked.connect(self._on_delete_watchlist)
        self.add_stock_btn.clicked.connect(self._on_add_stock)
        self.remove_stock_btn.clicked.connect(self._on_remove_stocks)
        self.symbol_input.returnPressed.connect(self._on_add_stock)
        self.search_watchlist.textChanged.connect(self._on_search_watchlist)
        self.filter_stocks.textChanged.connect(self._on_filter_stocks)
    
    # ==================== TREE (LEFT PANEL) ====================
    
    def _build_symbol_cross_ref(self):
        """Xây dựng mapping symbol → list of watchlist names (cho cột Thuộc DS)"""
        self._symbol_to_watchlists = {}
        for wl in self._all_watchlists:
            stocks = self.db_manager.get_watchlist_stocks(wl['id'])
            for symbol in stocks:
                if symbol not in self._symbol_to_watchlists:
                    self._symbol_to_watchlists[symbol] = []
                self._symbol_to_watchlists[symbol].append(wl['name'])
    
    def _load_tree(self, select_id: int = None):
        """Load TreeWidget với phân nhóm sector_classification
        
        Args:
            select_id: ID watchlist cần chọn sau khi load
        """
        self.tree.blockSignals(True)
        self.tree.clear()
        
        # Load data
        config = self.db_manager._load_watchlist_config()
        self._sector_classification = config.get('sector_classification', {})
        self._all_watchlists = self.db_manager.list_watchlists()
        self._build_symbol_cross_ref()
        
        # Build set of sector names đã phân loại
        classified_sectors = set()
        for group_key, sectors in self._sector_classification.items():
            for sector_name in sectors:
                classified_sectors.add(sector_name)
        
        # Phân loại watchlists
        grouped = {}  # group_key → list of watchlist dicts
        other_sectors = []  # ngành chưa phân loại
        custom_lists = []  # danh sách tùy chỉnh (is_system=0 hoặc VN30 etc.)
        
        # Danh sách tên ngành trong YAML watchlists
        yaml_watchlist_names = set(config.get('watchlists', {}).keys())
        
        for wl in self._all_watchlists:
            name = wl['name']
            is_system = wl.get('is_system', 0)
            
            if name in classified_sectors:
                # Tìm nhóm chứa sector này
                for group_key, sectors in self._sector_classification.items():
                    if name in sectors:
                        if group_key not in grouped:
                            grouped[group_key] = []
                        grouped[group_key].append(wl)
                        break
            elif is_system and name in yaml_watchlist_names and name != 'VN30':
                # System watchlist có trong YAML nhưng không nằm trong sector_classification
                other_sectors.append(wl)
            else:
                # Custom watchlist hoặc VN30
                custom_lists.append(wl)
        
        # Item cần select sau khi build xong
        item_to_select = None
        
        # ── Render grouped sectors ──
        for group_key in ['cyclical', 'defensive', 'growth']:
            if group_key not in grouped:
                continue
            
            label = SECTOR_GROUP_LABELS.get(group_key, group_key)
            group_item = QTreeWidgetItem(self.tree, [label])
            group_item.setFlags(group_item.flags() & ~Qt.ItemIsSelectable)
            font = QFont("Segoe UI", 10, QFont.Bold)
            group_item.setFont(0, font)
            group_item.setForeground(0, QColor("#cdd6f4"))
            group_item.setExpanded(True)
            
            for wl in sorted(grouped[group_key], key=lambda x: x['name']):
                child = QTreeWidgetItem(group_item, [f"  {wl['name']}  ({wl['stock_count']})"])
                child.setData(0, Qt.UserRole, wl['id'])
                child.setData(0, Qt.UserRole + 1, wl['name'])
                child.setFont(0, QFont("Segoe UI", 10))
                if select_id and wl['id'] == select_id:
                    item_to_select = child
        
        # ── Render ungrouped sectors ──
        if other_sectors:
            other_item = QTreeWidgetItem(self.tree, [GROUP_OTHER])
            other_item.setFlags(other_item.flags() & ~Qt.ItemIsSelectable)
            font = QFont("Segoe UI", 10, QFont.Bold)
            other_item.setFont(0, font)
            other_item.setForeground(0, QColor("#cdd6f4"))
            other_item.setExpanded(True)
            
            for wl in sorted(other_sectors, key=lambda x: x['name']):
                child = QTreeWidgetItem(other_item, [f"  {wl['name']}  ({wl['stock_count']})"])
                child.setData(0, Qt.UserRole, wl['id'])
                child.setData(0, Qt.UserRole + 1, wl['name'])
                child.setFont(0, QFont("Segoe UI", 10))
                if select_id and wl['id'] == select_id:
                    item_to_select = child
        
        # ── Render custom lists ──
        if custom_lists:
            custom_item = QTreeWidgetItem(self.tree, [GROUP_CUSTOM])
            custom_item.setFlags(custom_item.flags() & ~Qt.ItemIsSelectable)
            font = QFont("Segoe UI", 10, QFont.Bold)
            custom_item.setFont(0, font)
            custom_item.setForeground(0, QColor("#89b4fa"))
            custom_item.setExpanded(True)
            
            for wl in sorted(custom_lists, key=lambda x: x['name']):
                child = QTreeWidgetItem(custom_item, [f"  📋 {wl['name']}  ({wl['stock_count']})"])
                child.setData(0, Qt.UserRole, wl['id'])
                child.setData(0, Qt.UserRole + 1, wl['name'])
                child.setFont(0, QFont("Segoe UI", 10))
                if select_id and wl['id'] == select_id:
                    item_to_select = child
        
        self.tree.blockSignals(False)
        
        # Select item
        if item_to_select:
            self.tree.setCurrentItem(item_to_select)
        elif not select_id:
            # Select first selectable child
            self._select_first_watchlist()
    
    def _select_first_watchlist(self):
        """Chọn watchlist đầu tiên trong tree"""
        for i in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(i)
            if group.childCount() > 0:
                self.tree.setCurrentItem(group.child(0))
                return
    
    def _on_tree_item_selected(self, current, previous):
        """Khi chọn một item trong tree"""
        if not current:
            return
        
        wl_id = current.data(0, Qt.UserRole)
        if wl_id is None:
            # Group header, không phải watchlist
            return
        
        self.current_watchlist_id = wl_id
        self.current_watchlist_name = current.data(0, Qt.UserRole + 1)
        self._load_stocks_table()
    
    def _on_search_watchlist(self, text: str):
        """Lọc watchlist trong tree theo từ khóa"""
        search = text.strip().lower()
        
        for i in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(i)
            any_visible = False
            
            for j in range(group.childCount()):
                child = group.child(j)
                name = (child.data(0, Qt.UserRole + 1) or "").lower()
                visible = not search or search in name
                child.setHidden(not visible)
                if visible:
                    any_visible = True
            
            group.setHidden(not any_visible)
    
    # ==================== TABLE (RIGHT PANEL) ====================
    
    def _load_stocks_table(self):
        """Load bảng mã CP cho watchlist đang chọn"""
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.filter_stocks.clear()
        
        if not self.current_watchlist_id:
            self.right_header.setText("Chọn danh sách bên trái")
            self.status_label.setText("")
            return
        
        # Header
        name = self.current_watchlist_name or ""
        symbols = self.db_manager.get_watchlist_stocks(self.current_watchlist_id)
        self.right_header.setText(f"📋 {name}  ({len(symbols)} mã)")
        
        self.table.setRowCount(len(symbols))
        
        for row, symbol in enumerate(symbols):
            # Cột 0: Mã
            sym_item = QTableWidgetItem(symbol)
            sym_item.setFont(QFont("Consolas", 11, QFont.Bold))
            sym_item.setForeground(QColor("#f9e2af"))
            self.table.setItem(row, 0, sym_item)
            
            # Cột 1: Ngành
            sector = self.db_manager.get_sector_for_symbol(symbol) or ""
            sector_item = QTableWidgetItem(sector)
            sector_item.setFont(QFont("Segoe UI", 10))
            if sector:
                sector_item.setForeground(QColor("#94e2d5"))
            else:
                sector_item.setForeground(QColor("#6c7086"))
                sector_item.setText("—")
            self.table.setItem(row, 1, sector_item)
            
            # Cột 2: Thuộc DS khác
            other_lists = [
                wl_name for wl_name in self._symbol_to_watchlists.get(symbol, [])
                if wl_name != name
            ]
            other_text = ", ".join(other_lists) if other_lists else ""
            other_item = QTableWidgetItem(other_text)
            other_item.setFont(QFont("Segoe UI", 9))
            other_item.setForeground(QColor("#a6adc8"))
            self.table.setItem(row, 2, other_item)
        
        self.table.setSortingEnabled(True)
        self.status_label.setText(f"Có {len(symbols)} mã")
    
    def _on_filter_stocks(self, text: str):
        """Lọc mã trong bảng"""
        search = text.strip().upper()
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item:
                visible = not search or search in item.text()
                self.table.setRowHidden(row, not visible)
    
    # ==================== WATCHLIST CRUD ====================
    
    def _sync_current_watchlist_to_yaml(self):
        """Đồng bộ watchlist hiện tại từ DB lên YAML"""
        if not self.current_watchlist_id:
            return
        name = self.db_manager.get_watchlist_name_by_id(self.current_watchlist_id)
        if name:
            symbols = self.db_manager.get_watchlist_stocks(self.current_watchlist_id)
            self.db_manager.save_watchlist_to_yaml(name, symbols)
    
    def _on_add_watchlist(self):
        """Tạo watchlist mới"""
        name, ok = QInputDialog.getText(
            self, "Tạo danh sách mới", "Tên danh sách:"
        )
        
        if ok and name.strip():
            result = self.db_manager.create_watchlist(name.strip())
            if result:
                self.db_manager.save_watchlist_to_yaml(name.strip(), [])
                self._load_tree(select_id=result)
                self.watchlist_changed.emit()
                self.status_label.setText(f"Đã tạo: {name.strip()}")
            else:
                QMessageBox.warning(self, "Lỗi", "Không thể tạo danh sách. Tên có thể đã tồn tại.")
    
    def _on_rename_watchlist(self):
        """Đổi tên watchlist hiện tại"""
        if not self.current_watchlist_id:
            QMessageBox.information(self, "Thông báo", "Vui lòng chọn danh sách cần đổi tên.")
            return
        
        old_name = self.db_manager.get_watchlist_name_by_id(self.current_watchlist_id)
        if not old_name:
            return
        
        new_name, ok = QInputDialog.getText(
            self, "Đổi tên danh sách",
            "Tên mới:", text=old_name
        )
        
        if not ok or not new_name.strip():
            return
        
        new_name = new_name.strip()
        if new_name == old_name:
            return
        
        # Kiểm tra trùng tên
        existing = self.db_manager.list_watchlists()
        for wl in existing:
            if wl['name'] == new_name:
                QMessageBox.warning(self, "Lỗi", f"Tên '{new_name}' đã tồn tại.")
                return
        
        if self.db_manager.rename_watchlist(self.current_watchlist_id, new_name):
            self.db_manager.rename_watchlist_in_yaml(old_name, new_name)
            self._load_tree(select_id=self.current_watchlist_id)
            self.watchlist_changed.emit()
            self.status_label.setText(f"Đã đổi tên: {old_name} → {new_name}")
        else:
            QMessageBox.warning(self, "Lỗi", "Không thể đổi tên danh sách.")
    
    def _on_delete_watchlist(self):
        """Xóa watchlist hiện tại"""
        if not self.current_watchlist_id:
            QMessageBox.information(self, "Thông báo", "Vui lòng chọn danh sách cần xóa.")
            return
        
        name = self.db_manager.get_watchlist_name_by_id(self.current_watchlist_id)
        reply = QMessageBox.question(
            self, "Xác nhận xóa",
            f"Bạn có chắc muốn xóa danh sách '{name}'?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            if self.db_manager.delete_watchlist(self.current_watchlist_id):
                if name:
                    self.db_manager.delete_watchlist_from_yaml(name)
                self.current_watchlist_id = None
                self.current_watchlist_name = None
                self._load_tree()
                self.watchlist_changed.emit()
                self.status_label.setText(f"Đã xóa: {name}")
            else:
                QMessageBox.warning(self, "Lỗi", "Không thể xóa danh sách.")
    
    def _on_add_stock(self):
        """Thêm mã vào danh sách - hỗ trợ nhiều mã (phân cách , hoặc space)"""
        raw = self.symbol_input.text().strip().upper()
        if not raw:
            return
        
        if not self.current_watchlist_id:
            QMessageBox.warning(self, "Lỗi", "Vui lòng chọn danh sách trước.")
            return
        
        # Parse nhiều mã
        symbols = [s.strip() for s in raw.replace(',', ' ').split() if s.strip()]
        
        added = []
        failed = []
        for symbol in symbols:
            if self.db_manager.add_stock_to_watchlist(self.current_watchlist_id, symbol):
                added.append(symbol)
            else:
                failed.append(symbol)
        
        if added:
            self._sync_current_watchlist_to_yaml()
            self._build_symbol_cross_ref()
            self._load_stocks_table()
            self._update_tree_count()
            self.symbol_input.clear()
            self.watchlist_changed.emit()
            
            if len(added) == 1:
                self.status_label.setText(f"Đã thêm: {added[0]}")
            else:
                self.status_label.setText(f"Đã thêm {len(added)} mã: {', '.join(added)}")
        
        if failed:
            QMessageBox.warning(self, "Lỗi", f"Không thể thêm: {', '.join(failed)}")
    
    def _on_remove_stocks(self):
        """Xóa các mã đã chọn"""
        selected_rows = set()
        for item in self.table.selectedItems():
            selected_rows.add(item.row())
        
        if not selected_rows:
            QMessageBox.information(self, "Thông báo", "Vui lòng chọn mã để xóa.")
            return
        
        symbols_to_remove = []
        for row in selected_rows:
            item = self.table.item(row, 0)
            if item:
                symbols_to_remove.append(item.text())
        
        for symbol in symbols_to_remove:
            self.db_manager.remove_stock_from_watchlist(
                self.current_watchlist_id, symbol
            )
        
        self._sync_current_watchlist_to_yaml()
        self._build_symbol_cross_ref()
        self._load_stocks_table()
        self._update_tree_count()
        self.watchlist_changed.emit()
        self.status_label.setText(f"Đã xóa {len(symbols_to_remove)} mã")
    
    def _update_tree_count(self):
        """Cập nhật tree sau khi thêm/xóa mã (reload nhẹ)"""
        self._load_tree(select_id=self.current_watchlist_id)
