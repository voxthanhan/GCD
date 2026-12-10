#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export Tab Component - Tab xuất dữ liệu JSON cho LLM
"""

import json
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QPushButton, QTextEdit, QGroupBox, QCheckBox, QFrame,
    QFileDialog, QMessageBox, QApplication
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from typing import Dict, List, Optional

from database.db_manager import get_db_manager


class ExportTab(QWidget):
    """Tab xuất dữ liệu cổ phiếu sang JSON cho LLM"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = get_db_manager()
        self._setup_ui()
        self._load_filters()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        
        # ===== HEADER =====
        header = QFrame()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 10)
        
        title = QLabel("Xuất dữ liệu cho LLM")
        title.setObjectName("titleLabel")
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        header_layout.addWidget(title)
        
        header_layout.addStretch()
        layout.addWidget(header)
        
        # ===== FILTERS =====
        filter_frame = QFrame()
        filter_layout = QHBoxLayout(filter_frame)
        filter_layout.setContentsMargins(0, 0, 0, 0)
        
        # Ngành
        filter_layout.addWidget(QLabel("Ngành:"))
        self.sector_combo = QComboBox()
        self.sector_combo.setMinimumWidth(150)
        filter_layout.addWidget(self.sector_combo)
        
        # Ngày quét
        filter_layout.addWidget(QLabel("Ngày quét:"))
        self.date_combo = QComboBox()
        self.date_combo.setMinimumWidth(120)
        filter_layout.addWidget(self.date_combo)
        
        filter_layout.addStretch()
        layout.addWidget(filter_frame)
        
        # ===== DATA SELECTION =====
        data_group = QGroupBox("Chọn dữ liệu xuất")
        data_layout = QHBoxLayout(data_group)
        
        self.chk_scores = QCheckBox("Xếp hạng & Sức mạnh (Scores, RS IBD, Mansfield)")
        self.chk_scores.setChecked(True)
        data_layout.addWidget(self.chk_scores)
        
        self.chk_indicators = QCheckBox("Chỉ báo kỹ thuật (RSI, MFI, ADX...)")
        self.chk_indicators.setChecked(True)
        data_layout.addWidget(self.chk_indicators)
        
        self.chk_structure = QCheckBox("Cấu trúc thị trường (POC, Zones, MSB...)")
        self.chk_structure.setChecked(True)
        data_layout.addWidget(self.chk_structure)
        
        self.chk_flow = QCheckBox("Dòng tiền ngành")
        self.chk_flow.setChecked(False)
        data_layout.addWidget(self.chk_flow)
        
        layout.addWidget(data_group)
        
        # ===== BUTTONS =====
        btn_frame = QFrame()
        btn_layout = QHBoxLayout(btn_frame)
        btn_layout.setContentsMargins(0, 0, 0, 0)
        
        self.preview_btn = QPushButton("🔍 Tạo Preview")
        self.preview_btn.setObjectName("primaryButton")
        self.preview_btn.clicked.connect(self._on_generate_preview)
        btn_layout.addWidget(self.preview_btn)
        
        self.copy_btn = QPushButton("📋 Sao chép")
        self.copy_btn.clicked.connect(self._on_copy)
        btn_layout.addWidget(self.copy_btn)
        
        self.save_btn = QPushButton("💾 Lưu file")
        self.save_btn.clicked.connect(self._on_save_file)
        btn_layout.addWidget(self.save_btn)
        
        btn_layout.addStretch()
        layout.addWidget(btn_frame)
        
        # ===== PREVIEW =====
        self.preview_text = QTextEdit()
        self.preview_text.setReadOnly(True)
        self.preview_text.setFont(QFont("Consolas", 10))
        self.preview_text.setPlaceholderText("Nhấn 'Tạo Preview' để xem trước dữ liệu JSON...")
        layout.addWidget(self.preview_text, 1)
        
        # ===== FOOTER STATUS =====
        self.status_label = QLabel("Chọn bộ lọc và nhấn 'Tạo Preview'")
        layout.addWidget(self.status_label)
    
    def _load_filters(self):
        """Load dữ liệu cho các combo box"""
        # Sectors
        self.sector_combo.clear()
        self.sector_combo.addItem("🌐 Tất cả ngành", None)
        sectors = self.db_manager.get_all_sector_watchlists()
        for sector_name in sorted(sectors.keys()):
            count = len(sectors[sector_name])
            self.sector_combo.addItem(f"📁 {sector_name} ({count})", sector_name)
        
        # Scan dates
        self.date_combo.clear()
        dates = self.db_manager.get_available_scan_dates(limit=10)
        if dates:
            for date in dates:
                self.date_combo.addItem(date, date)
        else:
            self.date_combo.addItem("Chưa có dữ liệu", None)
    
    def _on_generate_preview(self):
        """Tạo preview JSON"""
        sector = self.sector_combo.currentData()
        scan_date = self.date_combo.currentData()
        
        if scan_date is None:
            QMessageBox.warning(self, "Lỗi", "Chưa có dữ liệu quét. Vui lòng quét trong tab Xếp hạng trước.")
            return
        
        # Lấy dữ liệu
        data, actual_date = self.db_manager.get_full_export_data(sector, scan_date)
        
        if not data:
            QMessageBox.warning(self, "Lỗi", "Không có dữ liệu cho bộ lọc đã chọn.")
            return
        
        # Lọc dữ liệu theo checkboxes
        filtered_data = self._filter_data(data)
        
        # Thêm industry flow nếu được chọn
        if self.chk_flow.isChecked():
            flow_data, _ = self.db_manager.get_latest_industry_flow()
            if flow_data:
                filtered_data = {
                    "scan_date": actual_date,
                    "sector_filter": sector or "Tất cả",
                    "stocks": filtered_data,
                    "industry_flow": flow_data
                }
            else:
                filtered_data = {
                    "scan_date": actual_date,
                    "sector_filter": sector or "Tất cả",
                    "stocks": filtered_data
                }
        else:
            filtered_data = {
                "scan_date": actual_date,
                "sector_filter": sector or "Tất cả",
                "stocks": filtered_data
            }
        
        # Format JSON
        json_str = json.dumps(filtered_data, ensure_ascii=False, indent=2)
        self.preview_text.setPlainText(json_str)
        
        stock_count = len(filtered_data.get("stocks", []))
        self.status_label.setText(f"Đã tạo preview: {stock_count} cổ phiếu, {len(json_str)} ký tự")
    
    def _filter_data(self, data: List[Dict]) -> List[Dict]:
        """Lọc dữ liệu theo các checkbox đã chọn"""
        result = []
        
        for item in data:
            filtered_item = {"symbol": item.get("symbol")}
            
            if self.chk_scores.isChecked():
                filtered_item.update({
                    "total_score": item.get("total_score"),
                    "trend_score": item.get("trend_score"),
                    "momentum_score": item.get("momentum_score"),
                    "volume_score": item.get("volume_score"),
                    "volatility_score": item.get("volatility_score"),
                    "rs_ibd": item.get("rs_ibd"),
                    "mansfield_rs": item.get("mansfield_rs"),
                    "signal": item.get("signal")
                })
            
            if self.chk_indicators.isChecked():
                filtered_item.update({
                    "close": item.get("close"),
                    "rsi": item.get("rsi"),
                    "mfi": item.get("mfi"),
                    "adx": item.get("adx"),
                    "atr_pct": item.get("atr_pct"),
                    "volume_ratio": item.get("volume_ratio"),
                    "clv": item.get("clv"),
                    "macd_histogram": item.get("macd_histogram"),
                    "relative_strength": item.get("relative_strength"),
                    "market_regime": item.get("market_regime")
                })
            
            if self.chk_structure.isChecked():
                filtered_item.update({
                    "poc": item.get("poc"),
                    "poc_slope": item.get("poc_slope"),
                    "vah": item.get("vah"),
                    "val": item.get("val"),
                    "z_score_poc": item.get("z_score_poc"),
                    "extension_direction": item.get("extension_direction"),
                    "msb_type": item.get("msb_type"),
                    "structure_bias": item.get("structure_bias"),
                    "current_zone": item.get("current_zone"),
                    "zone_test_score": item.get("zone_test_score"),
                    "sweep_type": item.get("sweep_type")
                })
            
            result.append(filtered_item)
        
        return result
    
    def _on_copy(self):
        """Sao chép JSON vào clipboard"""
        text = self.preview_text.toPlainText()
        if not text:
            QMessageBox.warning(self, "Lỗi", "Chưa có dữ liệu để sao chép. Hãy tạo Preview trước.")
            return
        
        clipboard = QApplication.clipboard()
        clipboard.setText(text)
        self.status_label.setText("✅ Đã sao chép vào clipboard!")
    
    def _on_save_file(self):
        """Lưu JSON ra file"""
        text = self.preview_text.toPlainText()
        if not text:
            QMessageBox.warning(self, "Lỗi", "Chưa có dữ liệu để lưu. Hãy tạo Preview trước.")
            return
        
        # Mở dialog chọn file
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu file JSON",
            f"stock_data_{self.date_combo.currentData() or 'export'}.json",
            "JSON Files (*.json)"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                self.status_label.setText(f"✅ Đã lưu: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Lỗi", f"Không thể lưu file: {e}")
