#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stock AI Application - Entry Point
Ứng dụng phân tích chứng khoán Việt Nam với AI
"""

import sys
import os
from pathlib import Path

# Thêm thư mục gốc vào path
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

# Load environment variables
from dotenv import load_dotenv
load_dotenv(ROOT_DIR / '.env')

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from ui.main_window import MainWindow
from utils.logger import setup_logger

def main():
    """Điểm khởi chạy ứng dụng"""
    # Thiết lập logger
    logger = setup_logger()
    logger.info("Khởi động Stock AI Application...")
    
    # Thiết lập High DPI
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    # Tạo ứng dụng
    app = QApplication(sys.argv)
    app.setApplicationName("Stock AI")
    app.setOrganizationName("StockAI")
    
    # Tạo và hiển thị cửa sổ chính
    window = MainWindow()
    window.show()
    
    logger.info("Ứng dụng đã khởi động thành công")
    
    # Chạy event loop
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
