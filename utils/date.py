#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Date Module - Quản lý thời gian và ngày lễ Việt Nam
"""

from datetime import datetime, timedelta, date
from typing import List, Optional
import pytz

# Timezone Việt Nam
VN_TIMEZONE = pytz.timezone('Asia/Ho_Chi_Minh')

# Ngày lễ cố định hàng năm (tháng, ngày)
FIXED_HOLIDAYS = [
    (1, 1),   # Tết Dương lịch
    (4, 30),  # Giải phóng miền Nam
    (5, 1),   # Quốc tế Lao động
    (9, 2),   # Quốc khánh
]

# Ngày nghỉ Tết Âm lịch 2024-2025 (cần cập nhật mỗi năm)
TET_HOLIDAYS_2024 = [
    date(2024, 2, 8), date(2024, 2, 9), date(2024, 2, 10),
    date(2024, 2, 11), date(2024, 2, 12), date(2024, 2, 13), date(2024, 2, 14)
]

TET_HOLIDAYS_2025 = [
    date(2025, 1, 28), date(2025, 1, 29), date(2025, 1, 30),
    date(2025, 1, 31), date(2025, 2, 1), date(2025, 2, 2), date(2025, 2, 3)
]


def get_vn_now() -> datetime:
    """Lấy thời gian hiện tại theo timezone Việt Nam"""
    return datetime.now(VN_TIMEZONE)


def get_vn_today() -> date:
    """Lấy ngày hiện tại theo timezone Việt Nam"""
    return get_vn_now().date()


def format_vn_datetime(dt: datetime, fmt: str = "%d/%m/%Y %H:%M:%S") -> str:
    """
    Format datetime theo định dạng Việt Nam
    
    Args:
        dt: Datetime object
        fmt: Format string
        
    Returns:
        Chuỗi đã format
    """
    if dt.tzinfo is None:
        dt = VN_TIMEZONE.localize(dt)
    return dt.astimezone(VN_TIMEZONE).strftime(fmt)


def is_holiday(check_date: date) -> bool:
    """
    Kiểm tra ngày có phải ngày lễ không
    
    Args:
        check_date: Ngày cần kiểm tra
        
    Returns:
        True nếu là ngày lễ
    """
    # Kiểm tra ngày lễ cố định
    for month, day in FIXED_HOLIDAYS:
        if check_date.month == month and check_date.day == day:
            return True
    
    # Kiểm tra Tết (theo năm)
    if check_date.year == 2024 and check_date in TET_HOLIDAYS_2024:
        return True
    if check_date.year == 2025 and check_date in TET_HOLIDAYS_2025:
        return True
    
    return False


def is_trading_day(check_date: date) -> bool:
    """
    Kiểm tra ngày có phải ngày giao dịch không
    
    Args:
        check_date: Ngày cần kiểm tra
        
    Returns:
        True nếu là ngày giao dịch
    """
    # Cuối tuần
    if check_date.weekday() >= 5:  # Thứ 7 hoặc Chủ nhật
        return False
    
    # Ngày lễ
    if is_holiday(check_date):
        return False
    
    return True


def get_last_trading_day(from_date: Optional[date] = None) -> date:
    """
    Lấy ngày giao dịch gần nhất
    
    Args:
        from_date: Ngày bắt đầu tìm (mặc định là hôm nay)
        
    Returns:
        Ngày giao dịch gần nhất
    """
    if from_date is None:
        from_date = get_vn_today()
    
    check_date = from_date
    while not is_trading_day(check_date):
        check_date -= timedelta(days=1)
    
    return check_date


def get_trading_days_back(days: int, from_date: Optional[date] = None) -> List[date]:
    """
    Lấy danh sách n ngày giao dịch trước đó
    
    Args:
        days: Số ngày cần lấy
        from_date: Ngày bắt đầu (mặc định là hôm nay)
        
    Returns:
        Danh sách các ngày giao dịch
    """
    if from_date is None:
        from_date = get_vn_today()
    
    trading_days = []
    check_date = from_date
    
    while len(trading_days) < days:
        if is_trading_day(check_date):
            trading_days.append(check_date)
        check_date -= timedelta(days=1)
    
    return trading_days
