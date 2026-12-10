#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paths Module - Quản lý đường dẫn hệ thống
"""

from pathlib import Path
import os

# Thư mục gốc của ứng dụng
ROOT_DIR = Path(__file__).parent.parent.resolve()

# Thư mục dữ liệu
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Thư mục cache
CACHE_DIR = ROOT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# Thư mục logs
LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Thư mục temp (cho file đính kèm tạm)
TEMP_DIR = ROOT_DIR / "temp"
TEMP_DIR.mkdir(exist_ok=True)

# Thư mục database
DB_DIR = ROOT_DIR / "database"
DB_DIR.mkdir(exist_ok=True)

# Đường dẫn file database
DB_PATH = DB_DIR / os.getenv("DB_PATH", "stock_ai.db")

# Thư mục styles
STYLES_DIR = ROOT_DIR / "ui" / "styles"


def get_attachment_path(filename: str) -> Path:
    """
    Lấy đường dẫn để lưu file đính kèm
    
    Args:
        filename: Tên file
        
    Returns:
        Đường dẫn đầy đủ
    """
    return TEMP_DIR / filename


def get_cache_path(key: str) -> Path:
    """
    Lấy đường dẫn cache cho một key
    
    Args:
        key: Cache key
        
    Returns:
        Đường dẫn file cache
    """
    return CACHE_DIR / f"{key}.cache"


def clean_temp_files():
    """Xóa các file tạm"""
    for file in TEMP_DIR.iterdir():
        try:
            file.unlink()
        except Exception:
            pass
