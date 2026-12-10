#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Theme Module - Design tokens tập trung cho toàn bộ UI

Tất cả colors, fonts, styles được define một lần duy nhất ở đây.
Widgets import và sử dụng thay vì hardcode.
"""


class Theme:
    """Catppuccin Mocha color palette + semantic tokens"""

    # ========== Base Colors ==========
    BASE = '#1e1e2e'
    MANTLE = '#181825'
    SURFACE0 = '#313244'
    SURFACE1 = '#45475a'
    SURFACE2 = '#585b70'

    # ========== Text Colors ==========
    TEXT = '#cdd6f4'
    SUBTEXT = '#a6adc8'
    OVERLAY = '#6c7086'

    # ========== Semantic Colors ==========
    BULLISH = '#a6e3a1'       # Green - tích cực
    BULLISH_ALT = '#94e2d5'   # Teal - tích cực nhẹ
    BEARISH = '#f38ba8'       # Red - tiêu cực
    WARNING = '#f9e2af'       # Yellow - cảnh báo
    WARNING_ALT = '#fab387'   # Orange - cảnh báo mạnh
    INFO = '#89dceb'          # Cyan - thông tin
    ACCENT = '#cba6f7'        # Purple - nhấn mạnh
    BLUE = '#89b4fa'          # Blue - links/hover

    # ========== Font ==========
    FONT = 'Segoe UI'

    # ========== Layout Tokens ==========
    SPACING_XS = 4
    SPACING_SM = 8
    SPACING_MD = 12
    SPACING_LG = 20
    SPACING_XL = 28
    BORDER_RADIUS = 10
    BORDER_RADIUS_LG = 14

    # ========== Gradient Backgrounds ==========
    HERO_GRADIENT = (
        'qlineargradient(x1:0, y1:0, x2:1, y2:0, '
        'stop:0 #1e1e2e, stop:0.5 #222236, stop:1 #181825)'
    )
    ZONE_BG = '#1a1a2e'  # Slightly darker than BASE for zone cards

    # ========== State → Color Mappings ==========
    MARKET_STATE_COLORS = {
        'STRONG_BULLISH': '#a6e3a1',
        'BULLISH': '#94e2d5',
        'NEUTRAL': '#f9e2af',
        'BEARISH': '#fab387',
        'STRONG_BEARISH': '#f38ba8',
        'NO_DATA': '#6c7086',
    }

    MARKET_STATE_LABELS = {
        'STRONG_BULLISH': '🟢 RẤT TÍCH CỰC',
        'BULLISH': '🟢 TÍCH CỰC',
        'NEUTRAL': '⚪ TRUNG LẬP',
        'BEARISH': '🔴 TIÊU CỰC',
        'STRONG_BEARISH': '🔴 RẤT TIÊU CỰC',
        'NO_DATA': '⚪ CHƯA CÓ DỮ LIỆU',
    }

    VELOCITY_COLORS = {
        'ACCELERATING': '#a6e3a1',
        'DECELERATING': '#f38ba8',
        'REVERSING': '#f9e2af',
        'STABLE': '#6c7086',
    }

    VELOCITY_LABELS = {
        'ACCELERATING': '📈 Tăng tốc',
        'DECELERATING': '📉 Giảm tốc',
        'REVERSING': '🔄 Đảo chiều',
        'STABLE': '➡️ Ổn định',
    }

    TRAFFIC_LIGHT_ICONS = {
        'GO': '🟢',
        'CAUTION': '🟡',
        'STOP': '🔴',
    }

    ACTION_MAP = {
        'AGGRESSIVE_BUY': ('MUA MẠNH', '#a6e3a1'),
        'BUY': ('MUA VÀO', '#94e2d5'),
        'HOLD': ('GIỮ', '#89dceb'),
        'WAIT': ('CHỜ ĐỢI', '#f9e2af'),
        'REDUCE': ('GIẢM VỊ THẾ', '#fab387'),
        'SELL': ('BÁN RA', '#f38ba8'),
    }

    POSITION_LABELS = {
        'FULL': '100% vốn',
        'HALF': '50% vốn',
        'QUARTER': '25% vốn',
        'NONE': 'Không mở mới',
    }

    RISK_LEVEL_MAP = {
        'LOW': ('THẤP', '#a6e3a1'),
        'MEDIUM': ('TRUNG BÌNH', '#f9e2af'),
        'HIGH': ('CAO', '#fab387'),
        'VERY_HIGH': ('RẤT CAO', '#f38ba8'),
    }

    TREND_DIRECTION_MAP = {
        'IMPROVING': ('📈', 'CẢI THIỆN', '#a6e3a1'),
        'DETERIORATING': ('📉', 'XẤU ĐI', '#f38ba8'),
        'STABLE': ('↔️', 'ỔN ĐỊNH', '#6c7086'),
        'REVERSAL_UP': ('🚀', 'ĐẢO CHIỀU TĂNG', '#a6e3a1'),
        'REVERSAL_DOWN': ('⚠️', 'ĐẢO CHIỀU GIẢM', '#f38ba8'),
    }

    FORECAST_DIRECTION_MAP = {
        'UP': ('📈 UP', '#a6e3a1'),
        'DOWN': ('📉 DOWN', '#f38ba8'),
        'SIDEWAYS': ('➡️ SIDEWAYS', '#f9e2af'),
    }

    ROTATION_PHASE_MAP = {
        'EARLY_RECOVERY': ('🌱 EARLY RECOVERY', '#a6e3a1', '#1e3a2a'),
        'MID_CYCLE': ('📈 MID-CYCLE', '#89dceb', '#1e2d3a'),
        'LATE_CYCLE': ('⚠️ LATE CYCLE', '#f9e2af', '#3a351e'),
        'RECESSION': ('🔴 RECESSION', '#f38ba8', '#3a1e24'),
        'UNKNOWN': ('❓ UNKNOWN', '#6c7086', '#313244'),
    }

    INTERPRETATION_MAP = {
        'BULLISH': ('🟢 BULLISH', '#a6e3a1', '#1e3a2a'),
        'BEARISH': ('🔴 BEARISH', '#f38ba8', '#3a1e24'),
        'NEUTRAL': ('🟡 NEUTRAL', '#f9e2af', '#3a351e'),
    }

    # ========== Style Helpers ==========
    @staticmethod
    def card_style(bg=None, border=None, radius=8):
        """CSS cho card frame chuẩn"""
        bg = bg or Theme.BASE
        border = border or Theme.SURFACE0
        return f"""
            background: {bg};
            border: 1px solid {border};
            border-radius: {radius}px;
        """

    @staticmethod
    def progress_bar_style(color, bg=None, radius=4):
        """CSS cho QProgressBar"""
        bg = bg or Theme.SURFACE0
        return f"""
            QProgressBar {{
                background: {bg};
                border-radius: {radius}px;
            }}
            QProgressBar::chunk {{
                background: {color};
                border-radius: {radius}px;
            }}
        """

    @staticmethod
    def badge_style(fg_color, bg_color, radius=6):
        """CSS cho badge label"""
        return f"""
            color: {fg_color};
            background: {bg_color};
            border-radius: {radius}px;
            padding: 6px 12px;
        """

    @staticmethod
    def colored_text(color, bold=False):
        """Inline style cho colored text"""
        weight = " font-weight: bold;" if bold else ""
        return f"color: {color};{weight}"

    @staticmethod
    def colored_text_with_size(color, size_px, bold=False):
        """Inline style cho colored text với font-size"""
        weight = " font-weight: bold;" if bold else ""
        return f"color: {color}; font-size: {size_px}px;{weight}"

    @staticmethod
    def no_border_text(color, size_px=None, bold=False):
        """Inline style cho label bên trong card (tránh border inheritance)"""
        weight = " font-weight: bold;" if bold else ""
        size = f" font-size: {size_px}px;" if size_px else ""
        return f"color: {color};{size}{weight} border: none;"

    @staticmethod
    def section_header_style(color=None):
        """CSS cho section header (zone title)"""
        color = color or Theme.SUBTEXT
        return f"""
            color: {color};
            font-size: 11px;
            font-weight: bold;
            letter-spacing: 1px;
            padding: 0 4px;
            border: none;
            background: transparent;
        """

    @staticmethod
    def hero_card_style():
        """CSS cho hero banner frame"""
        return f"""
            background: {Theme.HERO_GRADIENT};
            border: 1px solid {Theme.SURFACE0};
            border-radius: {Theme.BORDER_RADIUS_LG}px;
        """

    @staticmethod
    def card_style_qss(widget_name, bg=None, border=None, radius=None):
        """CSS cho QFrame dùng selector tên class — tránh cascading"""
        bg = bg or Theme.BASE
        border = border or Theme.SURFACE0
        radius = radius or Theme.BORDER_RADIUS
        return f"""
            {widget_name} {{
                background: {bg};
                border: 1px solid {border};
                border-radius: {radius}px;
            }}
        """

    @staticmethod
    def vseparator_style():
        """Style cho vertical separator line"""
        return f"background: {Theme.SURFACE0}; border: none;"

