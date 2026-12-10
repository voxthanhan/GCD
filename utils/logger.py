#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Logger Module - Ghi nhật ký hoạt động
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from functools import wraps
import time

# Thư mục logs
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

def setup_logger(name: str = "stock_ai", level: int = logging.INFO) -> logging.Logger:
    """
    Thiết lập logger với output ra console và file
    
    Cấu hình ROOT logger để tất cả module con đều kế thừa.
    
    Args:
        name: Tên logger chính (dùng cho file log)
        level: Mức độ log
        
    Returns:
        Logger đã được cấu hình
    """
    # Cấu hình ROOT logger để tất cả child logger kế thừa
    root_logger = logging.getLogger()
    
    # Tránh duplicate handlers
    if root_logger.handlers:
        return logging.getLogger(name)
    
    root_logger.setLevel(level)
    
    # Format
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    log_file = LOG_DIR / f"{name}_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    
    return logging.getLogger(name)


class LoggerMixin:
    """Mixin class để thêm logger vào bất kỳ class nào"""
    
    @property
    def logger(self) -> logging.Logger:
        if not hasattr(self, '_logger'):
            self._logger = logging.getLogger(self.__class__.__name__)
        return self._logger


def log_performance(func):
    """Decorator để log thời gian thực thi của function"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        start_time = time.time()
        
        try:
            result = func(*args, **kwargs)
            elapsed = time.time() - start_time
            logger.debug(f"{func.__name__} hoàn thành trong {elapsed:.2f}s")
            return result
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"{func.__name__} thất bại sau {elapsed:.2f}s: {str(e)}")
            raise
    
    return wrapper
