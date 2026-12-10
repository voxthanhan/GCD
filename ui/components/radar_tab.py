#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Radar Tab Component - Dashboard tổng quan thị trường

Hiển thị aggregated insights để user nhìn 3-5 giây là biết thị trường như thế nào.
KHÔNG trùng lặp với:
- Screener Tab: Chi tiết từng mã
- Sector Tab: Chi tiết từng ngành 20 phiên
"""

import logging
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame,
    QPushButton, QProgressBar, QGridLayout, QSizePolicy,
    QScrollArea
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QColor, QPainter, QPen, QBrush
from typing import Dict, List, Optional
from datetime import datetime, timedelta

from database.db_manager import get_db_manager
from core.market_radar import (
    MarketRadarCalculator, 
    MarketBreadthStats, 
    MarketTrendAssessment,
    SectorRotation,
    TechnicalHealthStats,
    MarketStructureStats,
    ActionRecommendation,
    RiskAssessment,
    TrendChangeSignal,
    MarketVelocity,
    MarketDivergence,
    MarketForecast,
    RotationPhase,
    LeadingIndicators,
    SmartInsightReport,
)
from ui.theme import Theme


class MarketGaugeWidget(QFrame):
    """Widget hiển thị Market Score dạng gauge đơn giản"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.score = 50
        self.state = 'NEUTRAL'
        self.setMinimumSize(200, 120)
        self.setStyleSheet("background: transparent;")
    
    def set_data(self, score: float, state: str):
        self.score = score
        self.state = state
        self.update()
    
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        width = self.width()
        height = self.height()
        center_x = width // 2
        center_y = height - 20
        radius = min(width, height) - 40
        
        # Vẽ arc background
        arc_rect = (center_x - radius//2, center_y - radius//2, radius, radius)
        
        # Màu theo state
        color = QColor(Theme.MARKET_STATE_COLORS.get(self.state, Theme.OVERLAY))
        
        # Draw score value at center
        painter.setPen(color)
        font = QFont(Theme.FONT, 28, QFont.Bold)
        painter.setFont(font)
        painter.drawText(
            0, 10, width, height - 30,
            Qt.AlignHCenter | Qt.AlignVCenter,
            f"{self.score:.0f}"
        )
        
        # Draw state label
        label = Theme.MARKET_STATE_LABELS.get(self.state, 'N/A')
        font = QFont(Theme.FONT, 11, QFont.Bold)
        painter.setFont(font)
        painter.drawText(
            0, height - 35, width, 30,
            Qt.AlignHCenter | Qt.AlignVCenter,
            label
        )


class VelocityWidget(QFrame):
    """
    Widget hiển thị Market Velocity dạng speedometer
    Hiển thị tốc độ thay đổi thị trường: -100 (decelerating) đến +100 (accelerating)
    """
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.velocity = 0
        self.interpretation = 'STABLE'
        self.setMinimumSize(180, 100)
        self.setStyleSheet(f"VelocityWidget {{{Theme.card_style()}}}")
    
    def set_data(self, velocity: MarketVelocity):
        self.velocity = velocity.combined_velocity
        self.interpretation = velocity.interpretation
        self.update()
    
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        width = self.width()
        height = self.height()
        
        # Title
        painter.setPen(QColor(Theme.INFO))
        font = QFont(Theme.FONT, 9, QFont.Bold)
        painter.setFont(font)
        painter.drawText(10, 5, width - 20, 20, Qt.AlignLeft, "⚡ Market Velocity")
        
        # Velocity value
        color = QColor(Theme.VELOCITY_COLORS.get(self.interpretation, Theme.OVERLAY))
        painter.setPen(color)
        
        font = QFont(Theme.FONT, 22, QFont.Bold)
        painter.setFont(font)
        sign = "+" if self.velocity > 0 else ""
        painter.drawText(10, 20, width - 20, 45, Qt.AlignCenter, f"{sign}{self.velocity:.1f}%")
        
        # Interpretation label
        font = QFont(Theme.FONT, 10, QFont.Bold)
        painter.setFont(font)
        painter.drawText(10, height - 25, width - 20, 20, Qt.AlignCenter, 
                        Theme.VELOCITY_LABELS.get(self.interpretation, ''))


class DivergenceAlertWidget(QFrame):
    """
    Widget highlight divergence signals với visual alert
    Hiển thị warning khi có phân kỳ price-breadth
    """
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.divergence_type = 'NONE'
        self.strength = 0
        self.description = ''
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet(f"DivergenceAlertWidget {{{Theme.card_style()}}}")
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)
        
        # Title
        self.title_label = QLabel("🔍 Divergence Alert")
        self.title_label.setFont(QFont(Theme.FONT, 10, QFont.Bold))
        self.title_label.setStyleSheet(Theme.colored_text(Theme.ACCENT))
        layout.addWidget(self.title_label)
        
        # Status
        self.status_label = QLabel("Không có phân kỳ")
        self.status_label.setFont(QFont(Theme.FONT, 12, QFont.Bold))
        self.status_label.setStyleSheet(Theme.colored_text(Theme.OVERLAY))
        layout.addWidget(self.status_label)
        
        # Strength bar
        self.strength_bar = QProgressBar()
        self.strength_bar.setMinimum(0)
        self.strength_bar.setMaximum(100)
        self.strength_bar.setValue(0)
        self.strength_bar.setTextVisible(False)
        self.strength_bar.setFixedHeight(6)
        self.strength_bar.setStyleSheet(Theme.progress_bar_style(Theme.OVERLAY, radius=3))
        layout.addWidget(self.strength_bar)
        
        # Description
        self.desc_label = QLabel("")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet(Theme.colored_text_with_size(Theme.SUBTEXT, 10))
        layout.addWidget(self.desc_label)
    
    def set_data(self, divergence: MarketDivergence):
        self.divergence_type = divergence.divergence_type
        self.strength = divergence.strength
        self.description = divergence.description
        
        if self.divergence_type == 'BEARISH':
            self.status_label.setText("⚠️ BEARISH DIVERGENCE")
            self.status_label.setStyleSheet(Theme.colored_text(Theme.BEARISH, bold=True))
            self.strength_bar.setValue(self.strength)
            self.strength_bar.setStyleSheet(Theme.progress_bar_style(Theme.BEARISH, radius=3))
            self.setStyleSheet(f"DivergenceAlertWidget {{{Theme.card_style(bg='rgba(243, 139, 168, 0.1)', border=Theme.BEARISH)}}}")
        elif self.divergence_type == 'BULLISH':
            self.status_label.setText("💡 BULLISH DIVERGENCE")
            self.status_label.setStyleSheet(Theme.colored_text(Theme.BULLISH, bold=True))
            self.strength_bar.setValue(self.strength)
            self.strength_bar.setStyleSheet(Theme.progress_bar_style(Theme.BULLISH, radius=3))
            self.setStyleSheet(f"DivergenceAlertWidget {{{Theme.card_style(bg='rgba(166, 227, 161, 0.1)', border=Theme.BULLISH)}}}")
        else:
            self.status_label.setText("✅ Không có phân kỳ")
            self.status_label.setStyleSheet(Theme.colored_text(Theme.OVERLAY))
            self.strength_bar.setValue(0)
            self.setStyleSheet(f"DivergenceAlertWidget {{{Theme.card_style()}}}")
        
        self.desc_label.setText(self.description if self.divergence_type != 'NONE' else '')


class ProbabilityBarWidget(QFrame):
    """
    Widget hiển thị xác suất Bullish/Bearish/Sideways dạng 3 bars
    Tổng = 100%
    """
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.bullish_prob = 0.33
        self.bearish_prob = 0.33
        self.sideways_prob = 0.34
        self.expected_direction = 'SIDEWAYS'
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet(Theme.card_style_qss('ProbabilityBarWidget'))
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Theme.SPACING_MD, Theme.SPACING_SM, Theme.SPACING_MD, Theme.SPACING_SM)
        layout.setSpacing(5)
        
        # Title
        title = QLabel("🎯 Market Forecast")
        title.setFont(QFont(Theme.FONT, 10, QFont.Bold))
        title.setStyleSheet(Theme.colored_text(Theme.WARNING))
        layout.addWidget(title)
        
        # Expected direction
        self.direction_label = QLabel("Expected: SIDEWAYS")
        self.direction_label.setFont(QFont(Theme.FONT, 12, QFont.Bold))
        self.direction_label.setStyleSheet(Theme.colored_text(Theme.WARNING))
        layout.addWidget(self.direction_label)
        
        # Probability bars
        bars_layout = QGridLayout()
        bars_layout.setSpacing(3)
        
        # Bullish
        self.bullish_label = QLabel("🟢 Bullish: 33%")
        self.bullish_label.setStyleSheet(Theme.colored_text(Theme.BULLISH))
        bars_layout.addWidget(self.bullish_label, 0, 0)
        
        self.bullish_bar = QProgressBar()
        self.bullish_bar.setMinimum(0)
        self.bullish_bar.setMaximum(100)
        self.bullish_bar.setValue(33)
        self.bullish_bar.setTextVisible(False)
        self.bullish_bar.setFixedHeight(8)
        self.bullish_bar.setStyleSheet(Theme.progress_bar_style(Theme.BULLISH))
        bars_layout.addWidget(self.bullish_bar, 0, 1)
        
        # Bearish
        self.bearish_label = QLabel("🔴 Bearish: 33%")
        self.bearish_label.setStyleSheet(Theme.colored_text(Theme.BEARISH))
        bars_layout.addWidget(self.bearish_label, 1, 0)
        
        self.bearish_bar = QProgressBar()
        self.bearish_bar.setMinimum(0)
        self.bearish_bar.setMaximum(100)
        self.bearish_bar.setValue(33)
        self.bearish_bar.setTextVisible(False)
        self.bearish_bar.setFixedHeight(8)
        self.bearish_bar.setStyleSheet(Theme.progress_bar_style(Theme.BEARISH))
        bars_layout.addWidget(self.bearish_bar, 1, 1)
        
        # Sideways
        self.sideways_label = QLabel("⚪ Sideways: 34%")
        self.sideways_label.setStyleSheet(Theme.colored_text(Theme.WARNING))
        bars_layout.addWidget(self.sideways_label, 2, 0)
        
        self.sideways_bar = QProgressBar()
        self.sideways_bar.setMinimum(0)
        self.sideways_bar.setMaximum(100)
        self.sideways_bar.setValue(34)
        self.sideways_bar.setTextVisible(False)
        self.sideways_bar.setFixedHeight(8)
        self.sideways_bar.setStyleSheet(Theme.progress_bar_style(Theme.WARNING))
        bars_layout.addWidget(self.sideways_bar, 2, 1)
        
        layout.addLayout(bars_layout)
    
    def set_data(self, forecast: MarketForecast):
        self.bullish_prob = forecast.bullish_probability
        self.bearish_prob = forecast.bearish_probability
        self.sideways_prob = forecast.sideways_probability
        self.expected_direction = forecast.expected_direction
        
        # Update direction label
        text, color = Theme.FORECAST_DIRECTION_MAP.get(
            self.expected_direction, ('UNKNOWN', Theme.OVERLAY)
        )
        self.direction_label.setText(f"Expected: {text}")
        self.direction_label.setStyleSheet(Theme.colored_text(color, bold=True))
        
        # Update bars
        bullish_pct = int(self.bullish_prob * 100)
        bearish_pct = int(self.bearish_prob * 100)
        sideways_pct = int(self.sideways_prob * 100)
        
        self.bullish_label.setText(f"🟢 Bullish: {bullish_pct}%")
        self.bullish_bar.setValue(bullish_pct)
        
        self.bearish_label.setText(f"🔴 Bearish: {bearish_pct}%")
        self.bearish_bar.setValue(bearish_pct)
        
        self.sideways_label.setText(f"⚪ Sideways: {sideways_pct}%")
        self.sideways_bar.setValue(sideways_pct)


class TrendBarWidget(QFrame):
    """Widget hiển thị Bullish/Bearish/Neutral bar"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.bullish_pct = 33
        self.bearish_pct = 33

        self.neutral_pct = 34
        self.setMinimumHeight(60)
        self.setStyleSheet("background: transparent;")
    
    def set_data(self, bullish: float, bearish: float, neutral: float):
        self.bullish_pct = bullish
        self.bearish_pct = bearish
        self.neutral_pct = neutral
        self.update()
    
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        width = self.width() - 20
        height = 20
        x = 10
        y = 10
        
        # Draw bar background
        painter.setBrush(QBrush(QColor(Theme.SURFACE0)))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(x, y, width, height, 5, 5)
        
        # Draw bullish portion
        bullish_width = int(width * self.bullish_pct / 100)
        if bullish_width > 0:
            painter.setBrush(QBrush(QColor(Theme.BULLISH)))
            painter.drawRoundedRect(x, y, bullish_width, height, 5, 5)
        
        # Draw bearish portion (from right)
        bearish_width = int(width * self.bearish_pct / 100)
        if bearish_width > 0:
            painter.setBrush(QBrush(QColor(Theme.BEARISH)))
            painter.drawRoundedRect(x + width - bearish_width, y, bearish_width, height, 5, 5)
        
        # Draw labels below
        painter.setPen(QColor(Theme.TEXT))
        font = QFont(Theme.FONT, 9)
        painter.setFont(font)
        
        y_text = y + height + 5
        painter.drawText(x, y_text, 100, 20, Qt.AlignLeft, f"🟢 Mua: {self.bullish_pct:.0f}%")
        painter.drawText(x + width//2 - 40, y_text, 100, 20, Qt.AlignCenter, f"⚪ {self.neutral_pct:.0f}%")
        painter.drawText(x + width - 100, y_text, 100, 20, Qt.AlignRight, f"🔴 Bán: {self.bearish_pct:.0f}%")


class SectorRotationWidget(QFrame):
    """Widget hiển thị sector rotation (emerging vs fading)"""
    
    def __init__(self, title: str, is_emerging: bool = True, parent=None):
        super().__init__(parent)
        self.title = title
        self.is_emerging = is_emerging
        self.items: List[SectorRotation] = []
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Theme.SPACING_MD, Theme.SPACING_MD, Theme.SPACING_MD, Theme.SPACING_MD)
        layout.setSpacing(5)
        
        # Title
        icon = "🚀" if self.is_emerging else "📉"
        self.title_label = QLabel(f"{icon} {self.title}")
        self.title_label.setFont(QFont(Theme.FONT, 11, QFont.Bold))
        color = Theme.BULLISH if self.is_emerging else Theme.BEARISH
        self.title_label.setStyleSheet(Theme.colored_text(color))
        layout.addWidget(self.title_label)
        
        # Items container
        self.items_layout = QVBoxLayout()
        self.items_layout.setSpacing(3)
        layout.addLayout(self.items_layout)
        
        layout.addStretch()
        
        self.setStyleSheet(Theme.card_style_qss('SectorRotationWidget'))
    
    def set_data(self, items: List[SectorRotation]):
        self.items = items
        
        # Clear old items
        while self.items_layout.count():
            child = self.items_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        
        if not items:
            no_data = QLabel("Không có dữ liệu")
            no_data.setStyleSheet(f"color: {Theme.OVERLAY}; font-style: italic;")
            self.items_layout.addWidget(no_data)
            return
        
        for item in items[:5]:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            
            name = QLabel(item.sector)
            name.setStyleSheet(Theme.colored_text(Theme.TEXT))
            row_layout.addWidget(name)
            
            row_layout.addStretch()
            
            sign = "+" if item.change > 0 else ""
            change_label = QLabel(f"{sign}{item.change:.1f}")
            color = Theme.BULLISH if item.change > 0 else Theme.BEARISH
            change_label.setStyleSheet(Theme.colored_text(color, bold=True))
            row_layout.addWidget(change_label)
            
            self.items_layout.addWidget(row)


class ScoreHistogramWidget(QFrame):
    """Widget hiển thị histogram phân bố điểm"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.distribution = {}
        self.setMinimumHeight(120)
        self.setStyleSheet("background: transparent;")
    
    def set_data(self, distribution: Dict[str, int]):
        self.distribution = distribution
        self.update()
    
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        if not self.distribution:
            return
        
        width = self.width()
        height = self.height() - 30
        
        labels = ['0-20', '20-40', '40-60', '60-80', '80-100']
        colors = [Theme.BEARISH, Theme.WARNING_ALT, Theme.WARNING, Theme.BULLISH_ALT, Theme.BULLISH]
        
        max_val = max(self.distribution.values()) if self.distribution.values() else 1
        bar_width = (width - 40) // len(labels)
        
        for i, (label, color) in enumerate(zip(labels, colors)):
            count = self.distribution.get(label, 0)
            bar_height = int((count / max_val) * (height - 20)) if max_val > 0 else 0
            
            x = 20 + i * bar_width + 5
            y = height - bar_height
            
            # Draw bar
            painter.setBrush(QBrush(QColor(color)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(x, y, bar_width - 10, bar_height, 3, 3)
            
            # Draw count on top
            painter.setPen(QColor(Theme.TEXT))
            font = QFont(Theme.FONT, 8)
            painter.setFont(font)
            if count > 0:
                painter.drawText(x, y - 15, bar_width - 10, 15, Qt.AlignCenter, str(count))
            
            # Draw label below
            painter.drawText(x, height + 2, bar_width - 10, 20, Qt.AlignCenter, label)


class TechnicalHealthWidget(QFrame):
    """Widget hiển thị sức khỏe kỹ thuật thị trường (RSI, MFI, ADX, Volume)"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet(Theme.card_style_qss('TechnicalHealthWidget'))
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Theme.SPACING_MD, Theme.SPACING_SM, Theme.SPACING_MD, Theme.SPACING_SM)
        layout.setSpacing(5)
        
        # Title
        title = QLabel("📊 Sức khỏe Kỹ thuật")
        title.setFont(QFont(Theme.FONT, 10, QFont.Bold))
        title.setStyleSheet(Theme.colored_text(Theme.INFO))
        layout.addWidget(title)
        
        # Grid for 3 main metrics
        grid = QGridLayout()
        grid.setSpacing(10)
        
        # RSI Column
        self.rsi_frame = self._create_metric_frame(
            "🔥 RSI", 
            "rsi_bar", 
            ["overbought_label", "oversold_label", "rsi_status"]
        )
        grid.addWidget(self.rsi_frame, 0, 0)
        
        # MFI Column
        self.mfi_frame = self._create_metric_frame(
            "💰 Money Flow",
            "mfi_bar",
            ["mfi_label", "mfi_status"]
        )
        grid.addWidget(self.mfi_frame, 0, 1)
        
        # ADX Column
        self.adx_frame = self._create_metric_frame(
            "📈 Trend Strength",
            "adx_bar",
            ["adx_label", "adx_status"]
        )
        grid.addWidget(self.adx_frame, 0, 2)
        
        layout.addLayout(grid)
        
        # Footer row: Volume + CLV
        footer = QHBoxLayout()
        self.volume_label = QLabel("🔊 Volume Đột biến: -")
        self.volume_label.setStyleSheet(Theme.colored_text(Theme.TEXT))
        footer.addWidget(self.volume_label)
        
        footer.addStretch()
        
        self.clv_label = QLabel("CLV TB: -")
        self.clv_label.setStyleSheet(Theme.colored_text(Theme.TEXT))
        footer.addWidget(self.clv_label)
        
        layout.addLayout(footer)
    
    def _create_metric_frame(self, title: str, bar_name: str, labels: List[str]) -> QFrame:
        """Helper tạo frame cho mỗi metric"""
        frame = QFrame()
        frame.setStyleSheet("background: transparent; border: none;")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        
        # Title
        title_label = QLabel(title)
        title_label.setFont(QFont(Theme.FONT, 9, QFont.Bold))
        title_label.setStyleSheet(Theme.colored_text(Theme.SUBTEXT))
        layout.addWidget(title_label)
        
        # Progress bar
        bar = QProgressBar()
        bar.setObjectName(bar_name)
        bar.setMinimum(0)
        bar.setMaximum(100)
        bar.setValue(50)
        bar.setTextVisible(False)
        bar.setFixedHeight(8)
        bar.setStyleSheet(Theme.progress_bar_style(Theme.INFO))
        setattr(self, bar_name, bar)
        layout.addWidget(bar)
        
        # Labels
        for label_name in labels:
            lbl = QLabel("-")
            lbl.setStyleSheet(Theme.colored_text_with_size(Theme.TEXT, 10))
            setattr(self, label_name, lbl)
            layout.addWidget(lbl)
        
        return frame
    
    def set_data(self, stats: TechnicalHealthStats):
        """Cập nhật dữ liệu"""
        if not stats or stats.total_stocks == 0:
            return
        
        total = stats.total_stocks
        
        # RSI
        overbought_pct = (stats.overbought_count / total * 100) if total > 0 else 0
        self.rsi_bar.setValue(int(100 - overbought_pct))  # Inverse for visual
        self.overbought_label.setText(f"Overbought: {stats.overbought_count} ({overbought_pct:.0f}%)")
        self.oversold_label.setText(f"Oversold: {stats.oversold_count}")
        
        if stats.overbought_count > stats.oversold_count * 2:
            self.rsi_status.setText("⚠️ Quá mua")
            self.rsi_status.setStyleSheet("color: #f38ba8; font-weight: bold;")
        elif stats.oversold_count > stats.overbought_count * 2:
            self.rsi_status.setText("💡 Quá bán")
            self.rsi_status.setStyleSheet("color: #a6e3a1; font-weight: bold;")
        else:
            self.rsi_status.setText("⚪ Trung lập")
            self.rsi_status.setStyleSheet("color: #6c7086;")
        
        # MFI
        self.mfi_bar.setValue(int(stats.mfi_positive_pct))
        self.mfi_label.setText(f"MFI+: {stats.mfi_positive_pct:.0f}%")
        
        if stats.mfi_positive_pct > 60:
            self.mfi_status.setText("🟢 Tích cực")
            self.mfi_status.setStyleSheet("color: #a6e3a1; font-weight: bold;")
            self.mfi_bar.setStyleSheet(self._get_bar_style("#a6e3a1"))
        elif stats.mfi_positive_pct < 40:
            self.mfi_status.setText("🔴 Tiêu cực")
            self.mfi_status.setStyleSheet("color: #f38ba8; font-weight: bold;")
            self.mfi_bar.setStyleSheet(self._get_bar_style("#f38ba8"))
        else:
            self.mfi_status.setText("⚪ Trung lập")
            self.mfi_status.setStyleSheet("color: #6c7086;")
            self.mfi_bar.setStyleSheet(self._get_bar_style("#f9e2af"))
        
        # ADX
        self.adx_bar.setValue(int(stats.trending_pct))
        self.adx_label.setText(f"Trending: {stats.trending_pct:.0f}%")
        
        if stats.trending_pct > 60:
            self.adx_status.setText("📈 Xu hướng mạnh")
            self.adx_status.setStyleSheet("color: #a6e3a1; font-weight: bold;")
            self.adx_bar.setStyleSheet(self._get_bar_style("#a6e3a1"))
        elif stats.trending_pct < 30:
            self.adx_status.setText("📊 Sideway")
            self.adx_status.setStyleSheet("color: #f9e2af;")
            self.adx_bar.setStyleSheet(self._get_bar_style("#f9e2af"))
        else:
            self.adx_status.setText("⚪ Trung bình")
            self.adx_status.setStyleSheet("color: #6c7086;")
            self.adx_bar.setStyleSheet(self._get_bar_style("#89dceb"))
        
        # Volume
        self.volume_label.setText(
            f"🔊 Volume Đột biến: {stats.volume_surge_count} mã ({stats.volume_surge_pct:.0f}%)"
        )
        if stats.volume_surge_count > 10:
            self.volume_label.setStyleSheet("color: #a6e3a1; font-weight: bold;")
        else:
            self.volume_label.setStyleSheet("color: #cdd6f4;")
        
        # CLV
        clv_text = "Tích lũy" if stats.avg_clv > 0.1 else ("Phân phối" if stats.avg_clv < -0.1 else "Trung lập")
        self.clv_label.setText(f"CLV TB: {stats.avg_clv:+.2f} ({clv_text})")
        if stats.avg_clv > 0.1:
            self.clv_label.setStyleSheet("color: #a6e3a1;")
        elif stats.avg_clv < -0.1:
            self.clv_label.setStyleSheet("color: #f38ba8;")
        else:
            self.clv_label.setStyleSheet("color: #cdd6f4;")
    
    def _get_bar_style(self, color: str) -> str:
        return f"""
            QProgressBar {{
                background: #313244;
                border-radius: 4px;
            }}
            QProgressBar::chunk {{
                background: {color};
                border-radius: 4px;
            }}
        """


class MarketStructureWidget(QFrame):
    """Widget hiển thị Market Structure (Bias, Zones, MSB, Z-Score)"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet(Theme.card_style_qss('MarketStructureWidget'))
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Theme.SPACING_MD, Theme.SPACING_SM, Theme.SPACING_MD, Theme.SPACING_SM)
        layout.setSpacing(5)
        
        # Title
        title = QLabel("🏗️ Cấu trúc Thị trường")
        title.setFont(QFont(Theme.FONT, 10, QFont.Bold))
        title.setStyleSheet(Theme.colored_text(Theme.ACCENT))
        layout.addWidget(title)
        
        # Grid 2x2
        grid = QGridLayout()
        grid.setSpacing(8)
        
        # Structure Bias (top-left)
        bias_frame = QFrame()
        bias_frame.setStyleSheet("background: transparent; border: none;")
        bias_layout = QVBoxLayout(bias_frame)
        bias_layout.setContentsMargins(0, 0, 0, 0)
        bias_layout.setSpacing(3)
        
        bias_title = QLabel("📈 Structure Bias")
        bias_title.setFont(QFont(Theme.FONT, 9, QFont.Bold))
        bias_title.setStyleSheet(Theme.colored_text(Theme.SUBTEXT))
        bias_layout.addWidget(bias_title)
        
        self.bullish_bias_label = QLabel("🟢 BULLISH: -")
        self.bullish_bias_label.setStyleSheet(Theme.colored_text(Theme.BULLISH))
        bias_layout.addWidget(self.bullish_bias_label)
        
        self.bearish_bias_label = QLabel("🔴 BEARISH: -")
        self.bearish_bias_label.setStyleSheet(Theme.colored_text(Theme.BEARISH))
        bias_layout.addWidget(self.bearish_bias_label)
        
        self.neutral_bias_label = QLabel("⚪ NEUTRAL: -")
        self.neutral_bias_label.setStyleSheet(Theme.colored_text(Theme.OVERLAY))
        bias_layout.addWidget(self.neutral_bias_label)
        
        grid.addWidget(bias_frame, 0, 0)
        
        # Supply/Demand Zones (top-right)
        zone_frame = QFrame()
        zone_frame.setStyleSheet("background: transparent; border: none;")
        zone_layout = QVBoxLayout(zone_frame)
        zone_layout.setContentsMargins(0, 0, 0, 0)
        zone_layout.setSpacing(3)
        
        zone_title = QLabel("🎯 Vùng Cung/Cầu")
        zone_title.setFont(QFont(Theme.FONT, 9, QFont.Bold))
        zone_title.setStyleSheet(Theme.colored_text(Theme.SUBTEXT))
        zone_layout.addWidget(zone_title)
        
        self.demand_label = QLabel("DEMAND: -")
        self.demand_label.setStyleSheet(Theme.colored_text(Theme.BULLISH))
        zone_layout.addWidget(self.demand_label)
        
        self.supply_label = QLabel("SUPPLY: -")
        self.supply_label.setStyleSheet(Theme.colored_text(Theme.BEARISH))
        zone_layout.addWidget(self.supply_label)
        
        self.neutral_zone_label = QLabel("NEUTRAL: -")
        self.neutral_zone_label.setStyleSheet(Theme.colored_text(Theme.OVERLAY))
        zone_layout.addWidget(self.neutral_zone_label)
        
        grid.addWidget(zone_frame, 0, 1)
        
        # MSB Signals (bottom-left)
        msb_frame = QFrame()
        msb_frame.setStyleSheet("background: transparent; border: none;")
        msb_layout = QVBoxLayout(msb_frame)
        msb_layout.setContentsMargins(0, 0, 0, 0)
        msb_layout.setSpacing(3)
        
        msb_title = QLabel("⚡ MSB Signals")
        msb_title.setFont(QFont(Theme.FONT, 9, QFont.Bold))
        msb_title.setStyleSheet(Theme.colored_text(Theme.SUBTEXT))
        msb_layout.addWidget(msb_title)
        
        self.bullish_msb_label = QLabel("🟢 Bullish: -")
        self.bullish_msb_label.setStyleSheet(Theme.colored_text(Theme.BULLISH))
        msb_layout.addWidget(self.bullish_msb_label)
        
        self.bearish_msb_label = QLabel("🔴 Bearish: -")
        self.bearish_msb_label.setStyleSheet(Theme.colored_text(Theme.BEARISH))
        msb_layout.addWidget(self.bearish_msb_label)
        
        grid.addWidget(msb_frame, 1, 0)
        
        # Z-Score Extension (bottom-right)
        ext_frame = QFrame()
        ext_frame.setStyleSheet("background: transparent; border: none;")
        ext_layout = QVBoxLayout(ext_frame)
        ext_layout.setContentsMargins(0, 0, 0, 0)
        ext_layout.setSpacing(3)
        
        ext_title = QLabel("📊 Price Extension")
        ext_title.setFont(QFont(Theme.FONT, 9, QFont.Bold))
        ext_title.setStyleSheet(Theme.colored_text(Theme.SUBTEXT))
        ext_layout.addWidget(ext_title)
        
        self.extended_up_label = QLabel("⬆️ Quá mua (Z>2): -")
        self.extended_up_label.setStyleSheet(Theme.colored_text(Theme.WARNING_ALT))
        ext_layout.addWidget(self.extended_up_label)
        
        self.extended_down_label = QLabel("⬇️ Quá bán (Z<-2): -")
        self.extended_down_label.setStyleSheet(Theme.colored_text(Theme.BULLISH_ALT))
        ext_layout.addWidget(self.extended_down_label)
        
        grid.addWidget(ext_frame, 1, 1)
        
        layout.addLayout(grid)
    
    def set_data(self, stats: MarketStructureStats):
        """Cập nhật dữ liệu"""
        if not stats or stats.total_stocks == 0:
            return
        
        total = stats.total_stocks
        
        # Structure Bias
        self.bullish_bias_label.setText(
            f"🟢 BULLISH: {stats.bullish_bias_count} ({stats.bullish_bias_pct:.0f}%)"
        )
        self.bearish_bias_label.setText(
            f"🔴 BEARISH: {stats.bearish_bias_count} ({stats.bearish_bias_pct:.0f}%)"
        )
        neutral_pct = 100 - stats.bullish_bias_pct - stats.bearish_bias_pct
        self.neutral_bias_label.setText(
            f"⚪ NEUTRAL: {stats.neutral_bias_count} ({neutral_pct:.0f}%)"
        )
        
        # Supply/Demand Zones
        demand_pct = (stats.demand_zone_count / total * 100) if total > 0 else 0
        supply_pct = (stats.supply_zone_count / total * 100) if total > 0 else 0
        neutral_zone_pct = 100 - demand_pct - supply_pct
        
        self.demand_label.setText(f"DEMAND: {stats.demand_zone_count} ({demand_pct:.0f}%)")
        self.supply_label.setText(f"SUPPLY: {stats.supply_zone_count} ({supply_pct:.0f}%)")
        self.neutral_zone_label.setText(f"NEUTRAL: {stats.neutral_zone_count} ({neutral_zone_pct:.0f}%)")
        
        # MSB
        self.bullish_msb_label.setText(f"🟢 Bullish: {stats.bullish_msb_count}")
        self.bearish_msb_label.setText(f"🔴 Bearish: {stats.bearish_msb_count}")
        
        # Highlight dominant MSB
        if stats.bullish_msb_count > stats.bearish_msb_count:
            self.bullish_msb_label.setStyleSheet("color: #a6e3a1; font-weight: bold;")
        elif stats.bearish_msb_count > stats.bullish_msb_count:
            self.bearish_msb_label.setStyleSheet("color: #f38ba8; font-weight: bold;")
        
        # Z-Score Extension
        self.extended_up_label.setText(f"⬆️ Quá mua (Z>2): {stats.extended_up_count} mã")
        self.extended_down_label.setText(f"⬇️ Quá bán (Z<-2): {stats.extended_down_count} mã")
        
        if stats.extended_up_count > 5:
            self.extended_up_label.setStyleSheet("color: #f38ba8; font-weight: bold;")
        if stats.extended_down_count > 10:
            self.extended_down_label.setStyleSheet("color: #a6e3a1; font-weight: bold;")


class ActionRecommendationWidget(QFrame):
    """Widget hiển thị Traffic Light System + Action Recommendation"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet(Theme.card_style_qss(
            'ActionRecommendationWidget', radius=Theme.BORDER_RADIUS_LG
        ))
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, Theme.SPACING_MD, 15, Theme.SPACING_MD)
        layout.setSpacing(Theme.SPACING_SM)
        
        # Traffic Light Icon + Action
        top_row = QHBoxLayout()
        
        self.traffic_light_label = QLabel("🟡")
        self.traffic_light_label.setFont(QFont(Theme.FONT, 32))
        top_row.addWidget(self.traffic_light_label)
        
        action_container = QVBoxLayout()
        action_container.setSpacing(2)
        
        self.action_label = QLabel("CHỜ ĐỢI")
        self.action_label.setFont(QFont('Segoe UI', 16, QFont.Bold))
        self.action_label.setStyleSheet(Theme.colored_text(Theme.WARNING))
        action_container.addWidget(self.action_label)
        
        self.position_label = QLabel("Position: NONE")
        self.position_label.setStyleSheet(Theme.colored_text_with_size(Theme.SUBTEXT, 11))
        action_container.addWidget(self.position_label)
        
        top_row.addLayout(action_container)
        top_row.addStretch()
        
        self.confidence_label = QLabel("Confidence: --")
        self.confidence_label.setStyleSheet(Theme.colored_text(Theme.OVERLAY))
        top_row.addWidget(self.confidence_label)
        
        layout.addLayout(top_row)
        
        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"background: {Theme.SURFACE0};")
        layout.addWidget(sep)
        
        # Reasons
        self.reasons_label = QLabel("")
        self.reasons_label.setWordWrap(True)
        self.reasons_label.setStyleSheet(Theme.colored_text_with_size(Theme.TEXT, 11))
        layout.addWidget(self.reasons_label)
        
        # Warnings
        self.warnings_label = QLabel("")
        self.warnings_label.setWordWrap(True)
        self.warnings_label.setStyleSheet(Theme.colored_text_with_size(Theme.WARNING_ALT, 11))
        layout.addWidget(self.warnings_label)
    
    def set_data(self, recommendation: ActionRecommendation):
        """Cập nhật dữ liệu"""
        # Traffic Light
        self.traffic_light_label.setText(Theme.TRAFFIC_LIGHT_ICONS.get(recommendation.traffic_light, '🟡'))
        
        # Action
        text, color = Theme.ACTION_MAP.get(recommendation.action, (recommendation.action, Theme.TEXT))
        self.action_label.setText(text)
        self.action_label.setStyleSheet(Theme.colored_text(color))
        
        # Position sizing
        self.position_label.setText(f"Position: {Theme.POSITION_LABELS.get(recommendation.position_sizing, recommendation.position_sizing)}")
        
        # Confidence
        self.confidence_label.setText(f"Confidence: {recommendation.confidence}%")
        
        # Reasons
        if recommendation.reasons:
            reasons_text = "✅ " + " • ".join(recommendation.reasons)
            self.reasons_label.setText(reasons_text)
        else:
            self.reasons_label.setText("")
        
        # Warnings
        if recommendation.warnings:
            warnings_text = "\n".join(recommendation.warnings)
            self.warnings_label.setText(warnings_text)
        else:
            self.warnings_label.setText("")


class RiskMeterWidget(QFrame):
    """Widget hiển thị Risk Score dạng meter 0-100"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.risk_score = 50
        self.risk_level = 'MEDIUM'
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet(Theme.card_style_qss(
            'RiskMeterWidget', radius=Theme.BORDER_RADIUS_LG
        ))
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, Theme.SPACING_MD, 15, Theme.SPACING_MD)
        layout.setSpacing(5)
        
        # Title
        title = QLabel("⚠️ Mức độ Rủi ro")
        title.setFont(QFont(Theme.FONT, 10, QFont.Bold))
        title.setStyleSheet(Theme.colored_text(Theme.WARNING_ALT))
        layout.addWidget(title)
        
        # Score display
        self.score_label = QLabel("50")
        self.score_label.setFont(QFont(Theme.FONT, 28, QFont.Bold))
        self.score_label.setStyleSheet(Theme.colored_text(Theme.WARNING))
        self.score_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.score_label)
        
        # Progress bar
        self.risk_bar = QProgressBar()
        self.risk_bar.setMinimum(0)
        self.risk_bar.setMaximum(100)
        self.risk_bar.setValue(50)
        self.risk_bar.setTextVisible(False)
        self.risk_bar.setFixedHeight(10)
        self.risk_bar.setStyleSheet(Theme.progress_bar_style(Theme.WARNING, radius=5))
        layout.addWidget(self.risk_bar)
        
        # Level label
        self.level_label = QLabel("MEDIUM")
        self.level_label.setFont(QFont(Theme.FONT, 11, QFont.Bold))
        self.level_label.setStyleSheet(Theme.colored_text(Theme.WARNING))
        self.level_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.level_label)
        
        # Warnings
        self.warnings_label = QLabel("")
        self.warnings_label.setWordWrap(True)
        self.warnings_label.setStyleSheet(Theme.colored_text_with_size(Theme.OVERLAY, 10))
        layout.addWidget(self.warnings_label)
    
    def set_data(self, risk: RiskAssessment):
        """Cập nhật dữ liệu"""
        self.risk_score = risk.risk_score
        self.risk_level = risk.risk_level
        
        self.score_label.setText(str(risk.risk_score))
        self.risk_bar.setValue(risk.risk_score)
        
        text, color = Theme.RISK_LEVEL_MAP.get(risk.risk_level, ('UNKNOWN', Theme.WARNING))
        self.level_label.setText(text)
        self.level_label.setStyleSheet(Theme.colored_text(color, bold=True))
        self.score_label.setStyleSheet(Theme.colored_text(color))
        
        # Update bar color
        self.risk_bar.setStyleSheet(Theme.progress_bar_style(color, radius=5))
        
        # Warnings
        if risk.warnings:
            self.warnings_label.setText("\n".join(risk.warnings[:2]))  # Max 2 warnings
        else:
            self.warnings_label.setText("")


class TrendChangeWidget(QFrame):
    """Widget hiển thị xu hướng thay đổi (Improving/Deteriorating/Stable)"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet(Theme.card_style_qss(
            'TrendChangeWidget', radius=Theme.BORDER_RADIUS_LG
        ))
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, Theme.SPACING_MD, 15, Theme.SPACING_MD)
        layout.setSpacing(5)
        
        # Title
        title = QLabel("📈 Xu hướng")
        title.setFont(QFont(Theme.FONT, 10, QFont.Bold))
        title.setStyleSheet(Theme.colored_text(Theme.INFO))
        layout.addWidget(title)
        
        # Direction icon + text
        direction_row = QHBoxLayout()
        
        self.direction_icon = QLabel("↔️")
        self.direction_icon.setFont(QFont(Theme.FONT, 24))
        direction_row.addWidget(self.direction_icon)
        
        self.direction_label = QLabel("ỔN ĐỊNH")
        self.direction_label.setFont(QFont(Theme.FONT, 14, QFont.Bold))
        self.direction_label.setStyleSheet(Theme.colored_text(Theme.OVERLAY))
        direction_row.addWidget(self.direction_label)
        
        direction_row.addStretch()
        layout.addLayout(direction_row)
        
        # Change value
        self.change_label = QLabel("Score: - → -")
        self.change_label.setStyleSheet(Theme.colored_text_with_size(Theme.SUBTEXT, 11))
        layout.addWidget(self.change_label)
        
        # Description
        self.description_label = QLabel("")
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet(Theme.colored_text_with_size(Theme.OVERLAY, 10))
        layout.addWidget(self.description_label)
    
    def set_data(self, trend: TrendChangeSignal):
        """Cập nhật dữ liệu"""
        icon, text, color = Theme.TREND_DIRECTION_MAP.get(
            trend.direction, ('↔️', trend.direction, Theme.OVERLAY)
        )
        
        self.direction_icon.setText(icon)
        self.direction_label.setText(text)
        self.direction_label.setStyleSheet(Theme.colored_text(color, bold=True))
        
        # Change value
        sign = "+" if trend.change > 0 else ""
        self.change_label.setText(
            f"Score: {trend.previous_score:.0f} → {trend.current_score:.0f} ({sign}{trend.change:.0f})"
        )
        
        # Description
        self.description_label.setText(trend.description)

class RotationPhaseWidget(QFrame):
    """Widget hiển thị Rotation Phase theo economic cycle"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet("""
            QFrame {
                background: #1e1e2e;
                border: 1px solid #313244;
                border-radius: 8px;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        
        # Title
        title = QLabel("🔄 Rotation Phase")
        title.setFont(QFont('Segoe UI', 11, QFont.Bold))
        title.setStyleSheet("color: #cdd6f4; border: none;")
        layout.addWidget(title)
        
        # Phase badge
        self.phase_label = QLabel("UNKNOWN")
        self.phase_label.setFont(QFont('Segoe UI', 13, QFont.Bold))
        self.phase_label.setAlignment(Qt.AlignCenter)
        self.phase_label.setStyleSheet("""
            color: #6c7086;
            background: #313244;
            border-radius: 6px;
            padding: 6px 12px;
        """)
        layout.addWidget(self.phase_label)
        
        # Description
        self.desc_label = QLabel("")
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet("color: #a6adc8; font-size: 11px; border: none;")
        layout.addWidget(self.desc_label)
        
        # Leading sectors
        self.leading_label = QLabel("Leading: -")
        self.leading_label.setStyleSheet("color: #a6e3a1; font-size: 11px; border: none;")
        self.leading_label.setWordWrap(True)
        layout.addWidget(self.leading_label)
        
        # Lagging sectors
        self.lagging_label = QLabel("Lagging: -")
        self.lagging_label.setStyleSheet("color: #f38ba8; font-size: 11px; border: none;")
        self.lagging_label.setWordWrap(True)
        layout.addWidget(self.lagging_label)
        
        # Confidence
        self.confidence_bar = QProgressBar()
        self.confidence_bar.setRange(0, 100)
        self.confidence_bar.setValue(0)
        self.confidence_bar.setTextVisible(True)
        self.confidence_bar.setFormat("Confidence: %v%")
        self.confidence_bar.setFixedHeight(16)
        self.confidence_bar.setStyleSheet("""
            QProgressBar {
                background: #313244;
                border: none;
                border-radius: 4px;
                text-align: center;
                color: #cdd6f4;
                font-size: 10px;
            }
            QProgressBar::chunk {
                background: #89b4fa;
                border-radius: 4px;
            }
        """)
        layout.addWidget(self.confidence_bar)
        layout.addStretch()
    
    def set_data(self, rotation: RotationPhase):
        text, color, bg = Theme.ROTATION_PHASE_MAP.get(rotation.phase, Theme.ROTATION_PHASE_MAP['UNKNOWN'])
        
        self.phase_label.setText(text)
        self.phase_label.setStyleSheet(Theme.badge_style(color, bg))
        
        self.desc_label.setText(rotation.description)
        
        if rotation.leading_sectors:
            self.leading_label.setText(f"▲ Leading: {', '.join(rotation.leading_sectors)}")
        else:
            self.leading_label.setText("▲ Leading: -")
        
        if rotation.lagging_sectors:
            self.lagging_label.setText(f"▼ Lagging: {', '.join(rotation.lagging_sectors)}")
        else:
            self.lagging_label.setText("▼ Lagging: -")
        
        self.confidence_bar.setValue(rotation.confidence)


class LeadingIndicatorsWidget(QFrame):
    """Widget hiển thị Leading Indicators (New Highs/Lows, A/D Ratio, Volume)"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        self.setStyleSheet("""
            QFrame {
                background: #1e1e2e;
                border: 1px solid #313244;
                border-radius: 8px;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        
        # Title
        title = QLabel("📡 Leading Indicators")
        title.setFont(QFont('Segoe UI', 11, QFont.Bold))
        title.setStyleSheet("color: #cdd6f4; border: none;")
        layout.addWidget(title)
        
        # Interpretation badge
        self.interp_label = QLabel("NEUTRAL")
        self.interp_label.setFont(QFont('Segoe UI', 12, QFont.Bold))
        self.interp_label.setAlignment(Qt.AlignCenter)
        self.interp_label.setStyleSheet("""
            color: #f9e2af;
            background: #3a351e;
            border-radius: 6px;
            padding: 4px 10px;
        """)
        layout.addWidget(self.interp_label)
        
        # New Highs / New Lows row
        hl_layout = QHBoxLayout()
        hl_layout.setSpacing(10)
        
        self.highs_label = QLabel("📈 New Highs: 0")
        self.highs_label.setStyleSheet("color: #a6e3a1; font-size: 12px; border: none;")
        hl_layout.addWidget(self.highs_label)
        
        self.lows_label = QLabel("📉 New Lows: 0")
        self.lows_label.setStyleSheet("color: #f38ba8; font-size: 12px; border: none;")
        hl_layout.addWidget(self.lows_label)
        
        layout.addLayout(hl_layout)
        
        # Net New Highs
        self.net_label = QLabel("Net: 0")
        self.net_label.setFont(QFont('Segoe UI', 11, QFont.Bold))
        self.net_label.setStyleSheet("color: #cdd6f4; border: none;")
        layout.addWidget(self.net_label)
        
        # A/D Ratio
        self.ad_label = QLabel("A/D Ratio: 1.00")
        self.ad_label.setStyleSheet("color: #cdd6f4; font-size: 12px; border: none;")
        layout.addWidget(self.ad_label)
        
        # Volume Confirmation
        self.vol_label = QLabel("Volume Confirm: ❌")
        self.vol_label.setStyleSheet("color: #6c7086; font-size: 11px; border: none;")
        layout.addWidget(self.vol_label)
        
        layout.addStretch()
    
    def set_data(self, leading: LeadingIndicators):
        # Interpretation badge
        text, color, bg = Theme.INTERPRETATION_MAP.get(leading.interpretation, Theme.INTERPRETATION_MAP['NEUTRAL'])
        self.interp_label.setText(text)
        self.interp_label.setStyleSheet(Theme.badge_style(color, bg))
        
        # New Highs / Lows
        self.highs_label.setText(f"📈 New Highs: {leading.new_highs_count}")
        self.lows_label.setText(f"📉 New Lows: {leading.new_lows_count}")
        
        # Net
        net = leading.net_new_highs
        net_color = Theme.BULLISH if net > 0 else (Theme.BEARISH if net < 0 else Theme.WARNING)
        self.net_label.setText(f"Net New Highs: {net:+d}")
        self.net_label.setStyleSheet(Theme.no_border_text(net_color))
        
        # A/D Ratio
        ad = leading.advance_decline_ratio
        ad_color = Theme.BULLISH if ad > 1.2 else (Theme.BEARISH if ad < 0.8 else Theme.TEXT)
        self.ad_label.setText(f"A/D Ratio: {ad:.2f}")
        self.ad_label.setStyleSheet(Theme.no_border_text(ad_color, size_px=12))
        
        # Volume Confirmation
        if leading.volume_confirmation:
            self.vol_label.setText("Volume Confirm: ✅ Xác nhận")
            self.vol_label.setStyleSheet(Theme.no_border_text(Theme.BULLISH, size_px=11))
        else:
            self.vol_label.setText("Volume Confirm: ❌ Chưa xác nhận")
            self.vol_label.setStyleSheet("color: #6c7086; font-size: 11px; border: none;")


class RadarTab(QWidget):
    """Tab Radar Market - Dashboard tổng quan thị trường"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = get_db_manager()
        self.calculator = MarketRadarCalculator()
        self._first_show = True
        self._setup_ui()
    
    def showEvent(self, event):
        """Auto-load khi hiển thị lần đầu"""
        super().showEvent(event)
        if self._first_show:
            self._first_show = False
            # Delay một chút để UI render xong
            QTimer.singleShot(100, self._load_data)
    
    def _setup_ui(self):
        # Main layout for RadarTab
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # ===== HEADER (stays fixed at top) =====
        header = QFrame()
        header.setStyleSheet(f"background: {Theme.BASE};")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(Theme.SPACING_MD, Theme.SPACING_SM,
                                         Theme.SPACING_MD, Theme.SPACING_SM)
        
        title = QLabel("🎯 Radar Market")
        title.setObjectName("titleLabel")
        title.setFont(QFont(Theme.FONT, 18, QFont.Bold))
        header_layout.addWidget(title)
        
        header_layout.addStretch()
        
        self.date_label = QLabel("")
        self.date_label.setStyleSheet(Theme.colored_text(Theme.SUBTEXT))
        header_layout.addWidget(self.date_label)
        
        self.refresh_btn = QPushButton("🔄 Làm mới")
        self.refresh_btn.setCursor(Qt.PointingHandCursor)
        self.refresh_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {Theme.SURFACE1};
                color: {Theme.TEXT};
                border: 1px solid {Theme.SURFACE2};
                border-radius: 6px;
                padding: 6px 12px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {Theme.SURFACE2};
                border-color: {Theme.BLUE};
            }}
            QPushButton:pressed {{
                background-color: {Theme.SURFACE0};
            }}
        """)
        self.refresh_btn.clicked.connect(self._load_data)
        header_layout.addWidget(self.refresh_btn)
        
        main_layout.addWidget(header)
        
        # ===== SCROLL AREA (scrollable content) =====
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setStyleSheet(f"""
            QScrollArea {{
                border: none;
                background: transparent;
            }}
            QScrollBar:vertical {{
                background: {Theme.BASE};
                width: 10px;
                border-radius: 5px;
            }}
            QScrollBar::handle:vertical {{
                background: {Theme.SURFACE1};
                border-radius: 5px;
                min-height: 20px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: {Theme.SURFACE2};
            }}
        """)
        
        # Content widget inside scroll area
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(Theme.SPACING_MD, Theme.SPACING_MD,
                                          Theme.SPACING_MD, Theme.SPACING_MD)
        content_layout.setSpacing(Theme.SPACING_XL)  # 28px between zones
        
        # ══════════════════════════════════════════════════════════════
        # ZONE 1: DECISION CENTER — Hero Banner
        # Market Score + Action + Risk + Trend in one prominent banner
        # ══════════════════════════════════════════════════════════════
        hero_frame = QFrame()
        hero_frame.setObjectName("heroFrame")
        hero_frame.setStyleSheet(f"""
            #heroFrame {{
                background: {Theme.HERO_GRADIENT};
                border: 1px solid {Theme.SURFACE0};
                border-radius: {Theme.BORDER_RADIUS_LG}px;
            }}
        """)
        hero_layout = QHBoxLayout(hero_frame)
        hero_layout.setContentsMargins(Theme.SPACING_LG, 15, Theme.SPACING_LG, 15)
        hero_layout.setSpacing(Theme.SPACING_LG)
        
        # Market Gauge (left)
        gauge_container = QVBoxLayout()
        gauge_title = QLabel("📊 Market Score")
        gauge_title.setFont(QFont(Theme.FONT, 10))
        gauge_title.setStyleSheet(Theme.colored_text(Theme.SUBTEXT))
        gauge_container.addWidget(gauge_title, alignment=Qt.AlignHCenter)
        
        self.gauge_widget = MarketGaugeWidget()
        gauge_container.addWidget(self.gauge_widget)
        
        hero_layout.addLayout(gauge_container)
        
        # Vertical separator
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet(Theme.vseparator_style())
        hero_layout.addWidget(sep)
        
        # Action Recommendation (center — largest)
        self.action_widget = ActionRecommendationWidget()
        self.action_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        hero_layout.addWidget(self.action_widget, 3)
        
        # Vertical separator
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.VLine)
        sep2.setStyleSheet(Theme.vseparator_style())
        hero_layout.addWidget(sep2)
        
        # Risk + Trend (right side, stacked vertically compact)
        right_panel = QVBoxLayout()
        right_panel.setSpacing(Theme.SPACING_SM)
        
        self.risk_widget = RiskMeterWidget()
        self.risk_widget.setMinimumWidth(170)
        right_panel.addWidget(self.risk_widget)
        
        self.trend_widget = TrendChangeWidget()
        self.trend_widget.setMinimumWidth(170)
        right_panel.addWidget(self.trend_widget)
        
        hero_layout.addLayout(right_panel, 2)
        
        content_layout.addWidget(hero_frame)
        
        # ══════════════════════════════════════════════════════════════
        # ZONE 2: QUICK PULSE — Predictive Signals
        # ══════════════════════════════════════════════════════════════
        zone2_header = QLabel("⚡  PREDICTIVE SIGNALS")
        zone2_header.setStyleSheet(Theme.section_header_style())
        content_layout.addWidget(zone2_header)
        
        row_pred = QHBoxLayout()
        row_pred.setSpacing(Theme.SPACING_MD)
        
        self.velocity_widget = VelocityWidget()
        self.velocity_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        row_pred.addWidget(self.velocity_widget, 1)
        
        self.divergence_widget = DivergenceAlertWidget()
        self.divergence_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        row_pred.addWidget(self.divergence_widget, 1)
        
        self.probability_widget = ProbabilityBarWidget()
        self.probability_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        row_pred.addWidget(self.probability_widget, 1)
        
        content_layout.addLayout(row_pred)
        
        # ══════════════════════════════════════════════════════════════
        # ZONE 3: MARKET ANALYTICS — 2×2 Grid
        # Tech Health | Market Structure
        # Breadth + Metrics | Score Distribution
        # ══════════════════════════════════════════════════════════════
        zone3_header = QLabel("📊  MARKET ANALYTICS")
        zone3_header.setStyleSheet(Theme.section_header_style())
        content_layout.addWidget(zone3_header)
        
        analytics_grid = QGridLayout()
        analytics_grid.setSpacing(Theme.SPACING_MD)
        
        # Top-left: Technical Health
        self.tech_health_widget = TechnicalHealthWidget()
        self.tech_health_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        analytics_grid.addWidget(self.tech_health_widget, 0, 0)
        
        # Top-right: Market Structure
        self.market_struct_widget = MarketStructureWidget()
        self.market_struct_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        analytics_grid.addWidget(self.market_struct_widget, 0, 1)
        
        # Bottom-left: Breadth + Key Metrics (merged from old Pulse frame)
        breadth_frame = QFrame()
        breadth_frame.setObjectName("breadthFrame")
        breadth_frame.setStyleSheet(f"""
            #breadthFrame {{
                background: {Theme.BASE};
                border: 1px solid {Theme.SURFACE0};
                border-radius: {Theme.BORDER_RADIUS}px;
            }}
        """)
        breadth_layout = QVBoxLayout(breadth_frame)
        breadth_layout.setContentsMargins(Theme.SPACING_MD, Theme.SPACING_SM,
                                          Theme.SPACING_MD, Theme.SPACING_SM)
        breadth_layout.setSpacing(Theme.SPACING_SM)
        
        breadth_title = QLabel("📈 Phân bố tín hiệu & Chỉ số")
        breadth_title.setFont(QFont(Theme.FONT, 10, QFont.Bold))
        breadth_title.setStyleSheet(Theme.colored_text(Theme.INFO))
        breadth_layout.addWidget(breadth_title)
        
        self.trend_bar = TrendBarWidget()
        breadth_layout.addWidget(self.trend_bar)
        
        self.metrics_grid = QGridLayout()
        self.metrics_grid.setSpacing(Theme.SPACING_SM)
        
        self.rs_leaders_label = QLabel("RS≥80: -")
        self.rs_laggards_label = QLabel("RS≤20: -")
        self.momentum_label = QLabel("Momentum+: -")
        self.avg_score_label = QLabel("Điểm TB: -")
        
        for label in [self.rs_leaders_label, self.rs_laggards_label,
                      self.momentum_label, self.avg_score_label]:
            label.setStyleSheet(Theme.colored_text(Theme.TEXT))
        
        self.metrics_grid.addWidget(self.rs_leaders_label, 0, 0)
        self.metrics_grid.addWidget(self.rs_laggards_label, 0, 1)
        self.metrics_grid.addWidget(self.momentum_label, 1, 0)
        self.metrics_grid.addWidget(self.avg_score_label, 1, 1)
        
        breadth_layout.addLayout(self.metrics_grid)
        
        analytics_grid.addWidget(breadth_frame, 1, 0)
        
        # Bottom-right: Score Distribution Histogram
        histogram_frame = QFrame()
        histogram_frame.setObjectName("histFrame")
        histogram_frame.setStyleSheet(f"""
            #histFrame {{
                background: {Theme.BASE};
                border: 1px solid {Theme.SURFACE0};
                border-radius: {Theme.BORDER_RADIUS}px;
            }}
        """)
        histogram_layout = QVBoxLayout(histogram_frame)
        histogram_layout.setContentsMargins(Theme.SPACING_MD, Theme.SPACING_SM,
                                            Theme.SPACING_MD, Theme.SPACING_SM)
        
        hist_title = QLabel("📊 Phân bố điểm")
        hist_title.setFont(QFont(Theme.FONT, 10, QFont.Bold))
        hist_title.setStyleSheet(Theme.colored_text(Theme.TEXT))
        histogram_layout.addWidget(hist_title)
        
        self.histogram_widget = ScoreHistogramWidget()
        histogram_layout.addWidget(self.histogram_widget)
        
        analytics_grid.addWidget(histogram_frame, 1, 1)
        
        content_layout.addLayout(analytics_grid)
        
        # ══════════════════════════════════════════════════════════════
        # ZONE 4: SECTOR & CYCLE
        # Sector Rotation | Rotation Phase + Leading Indicators
        # ══════════════════════════════════════════════════════════════
        zone4_header = QLabel("🔄  SECTOR & CYCLE")
        zone4_header.setStyleSheet(Theme.section_header_style())
        content_layout.addWidget(zone4_header)
        
        zone4_layout = QHBoxLayout()
        zone4_layout.setSpacing(Theme.SPACING_MD)
        
        # Left: Sector Rotation (Emerging + Fading stacked)
        sector_col = QVBoxLayout()
        sector_col.setSpacing(Theme.SPACING_SM)
        
        self.emerging_widget = SectorRotationWidget("Ngành nổi lên", is_emerging=True)
        self.emerging_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        sector_col.addWidget(self.emerging_widget)
        
        self.fading_widget = SectorRotationWidget("Ngành suy yếu", is_emerging=False)
        self.fading_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        sector_col.addWidget(self.fading_widget)
        
        zone4_layout.addLayout(sector_col, 1)
        
        # Right: Rotation Phase + Leading Indicators stacked
        cycle_col = QVBoxLayout()
        cycle_col.setSpacing(Theme.SPACING_SM)
        
        self.rotation_widget = RotationPhaseWidget()
        self.rotation_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        cycle_col.addWidget(self.rotation_widget)
        
        self.leading_widget = LeadingIndicatorsWidget()
        self.leading_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        cycle_col.addWidget(self.leading_widget)
        
        zone4_layout.addLayout(cycle_col, 1)
        
        content_layout.addLayout(zone4_layout)
        
        # ══════════════════════════════════════════════════════════════
        # ZONE 5: INSIGHTS + FOOTER
        # ══════════════════════════════════════════════════════════════
        insights_frame = QFrame()
        insights_frame.setObjectName("insightsFrame")
        insights_frame.setStyleSheet(f"""
            #insightsFrame {{
                background: {Theme.BASE};
                border: 1px solid {Theme.SURFACE0};
                border-radius: {Theme.BORDER_RADIUS}px;
            }}
        """)
        insights_layout = QVBoxLayout(insights_frame)
        insights_layout.setContentsMargins(15, Theme.SPACING_MD, 15, Theme.SPACING_MD)
        
        insights_title = QLabel("💡 Nhận định thị trường")
        insights_title.setFont(QFont(Theme.FONT, 11, QFont.Bold))
        insights_title.setStyleSheet(Theme.colored_text(Theme.WARNING))
        insights_layout.addWidget(insights_title)
        
        self.insights_label = QLabel("Đang tải dữ liệu...")
        self.insights_label.setWordWrap(True)
        self.insights_label.setStyleSheet(f"color: {Theme.TEXT}; line-height: 1.5;")
        insights_layout.addWidget(self.insights_label)
        
        content_layout.addWidget(insights_frame)
        
        # ===== FOOTER =====
        footer_layout = QHBoxLayout()
        self.status_label = QLabel("Chạy Screener để cập nhật dữ liệu mới nhất")
        self.status_label.setStyleSheet(Theme.colored_text(Theme.OVERLAY))
        footer_layout.addWidget(self.status_label)
        
        self.refresh_time_label = QLabel("")
        self.refresh_time_label.setStyleSheet(Theme.colored_text_with_size(Theme.SURFACE2, 11))
        self.refresh_time_label.setAlignment(Qt.AlignRight)
        footer_layout.addWidget(self.refresh_time_label)
        
        content_layout.addLayout(footer_layout)
        
        # Stretch at end to prevent over-expansion
        content_layout.addStretch()
        
        # Set content widget to scroll area
        scroll_area.setWidget(content_widget)
        main_layout.addWidget(scroll_area)
    
    def _load_data(self):
        """Load và tính toán dữ liệu từ database"""
        self.status_label.setText("Đang tải...")
        
        try:
            self._load_data_internal()
        except Exception as e:
            self.status_label.setText(f"❌ Lỗi tải dữ liệu: {e}")
            self.insights_label.setText(
                f"Đã xảy ra lỗi khi tải dữ liệu thị trường:\n{e}\n\nHãy thử Làm mới lại."
            )
    
    def _load_data_internal(self):
        """Logic tải dữ liệu thực tế (tách ra để try/except gọn)"""
        
        # 1. Lấy full export data (bao gồm indicators + market structure)
        full_data, scan_date = self.db_manager.get_full_export_data()
        
        if not full_data:
            self.status_label.setText("⚠️ Chưa có dữ liệu. Hãy chạy Screener trước.")
            self.insights_label.setText("Chưa có dữ liệu thị trường. Vui lòng chạy Screener để cập nhật.")
            self.gauge_widget.set_data(0, 'NO_DATA')
            return
        
        # P2-1: Cảnh báo stale data
        is_stale = False
        if scan_date:
            try:
                scan_dt = datetime.strptime(scan_date, '%Y-%m-%d')
                now = datetime.now()
                # Count business days (Mon-Fri) to avoid false alarm on weekends
                business_days = 0
                current = scan_dt + timedelta(days=1)
                while current <= now:
                    if current.weekday() < 5:  # Mon=0 ... Fri=4
                        business_days += 1
                    current += timedelta(days=1)
                if business_days > 1:
                    is_stale = True
                    self.status_label.setText(
                        f"⚠️ DỮ LIỆU CŨ {business_days} PHIÊN! Chạy Screener để cập nhật."
                    )
                    self.status_label.setStyleSheet("color: #f38ba8; font-weight: bold;")
                else:
                    self.status_label.setStyleSheet("color: #6c7086; font-weight: normal;")
            except ValueError:
                pass
        
        # 2. Lấy sector data
        sector_data, _ = self.db_manager.get_latest_industry_flow()
        sector_history, _ = self.db_manager.get_industry_flow_history(sessions=5)
        radar_history = self.db_manager.get_radar_history(days=10)

        current_index_change = None
        if radar_history:
            current_index_change = radar_history[0].get('index_change_pct')

        market_session = self.calculator.analyze_market_session(
            full_data=full_data,
            sector_data=sector_data,
            sector_history=sector_history,
            radar_history=radar_history,
            scan_date=scan_date or "",
            index_change_pct=current_index_change,
        )

        breadth = market_session['breadth']
        assessment = market_session['assessment']
        emerging = market_session['emerging']
        fading = market_session['fading']
        distribution = market_session['distribution']
        tech_health = market_session['tech_health']
        market_struct = market_session['market_struct']
        action_rec = market_session['action_rec']
        risk_assessment = market_session['risk_assessment']
        trend_change = market_session['trend_change']
        velocity = market_session['velocity']
        divergence = market_session['divergence']
        forecast = market_session['forecast']
        rotation_phase = market_session['rotation_phase']
        leading = market_session['leading']
        insights = market_session['insights']

        if scan_date and market_session.get('radar_snapshot'):
            self.db_manager.save_radar_snapshot(market_session['radar_snapshot'])

        # 9. Cập nhật UI
        self._update_ui(
            breadth, assessment, emerging, fading, distribution, insights, 
            scan_date, tech_health, market_struct, action_rec, risk_assessment, trend_change,
            velocity, divergence, forecast, rotation_phase, leading,
            is_stale=is_stale
        )

    
    def _update_ui(
        self, 
        breadth: MarketBreadthStats,
        assessment: MarketTrendAssessment,
        emerging: List[SectorRotation],
        fading: List[SectorRotation],
        distribution: Dict[str, int],
        insights,
        scan_date: Optional[str],
        tech_health: Optional[TechnicalHealthStats] = None,
        market_struct: Optional[MarketStructureStats] = None,
        action_rec: Optional[ActionRecommendation] = None,
        risk_assessment: Optional[RiskAssessment] = None,
        trend_change: Optional[TrendChangeSignal] = None,
        velocity: Optional[MarketVelocity] = None,
        divergence: Optional[MarketDivergence] = None,
        forecast: Optional[MarketForecast] = None,
        rotation_phase: Optional[RotationPhase] = None,
        leading: Optional[LeadingIndicators] = None,
        is_stale: bool = False
    ):
        """Cập nhật tất cả components với dữ liệu mới"""
        
        # Date
        if scan_date:
            try:
                date_obj = datetime.strptime(scan_date, '%Y-%m-%d')
                formatted = date_obj.strftime('%d/%m/%Y')
                self.date_label.setText(f"📅 Dữ liệu ngày {formatted}")
            except Exception as e:
                logging.warning('RadarTab: date_label update failed: %s', e)
                self.date_label.setText(f"📅 {scan_date}")
        
        # ===== ROW 0: Action Recommendation, Risk, Trend =====
        try:
            if action_rec:
                self.action_widget.set_data(action_rec)
        except Exception as e:
            logging.warning('RadarTab: action_widget update failed: %s', e)
        
        try:
            if risk_assessment:
                self.risk_widget.set_data(risk_assessment)
        except Exception as e:
            logging.warning('RadarTab: risk_widget update failed: %s', e)
        
        try:
            if trend_change:
                self.trend_widget.set_data(trend_change)
        except Exception as e:
            logging.warning('RadarTab: trend_widget update failed: %s', e)
        
        # ===== ROW 1: Predictive Widgets (v2.0) =====
        try:
            if velocity:
                self.velocity_widget.set_data(velocity)
        except Exception as e:
            logging.warning('RadarTab: velocity_widget update failed: %s', e)
        
        try:
            if divergence:
                self.divergence_widget.set_data(divergence)
        except Exception as e:
            logging.warning('RadarTab: divergence_widget update failed: %s', e)
        
        try:
            if forecast:
                self.probability_widget.set_data(forecast)
        except Exception as e:
            logging.warning('RadarTab: probability_widget update failed: %s', e)
        
        # Market Gauge — display composite confidence, not raw avg_score
        self.gauge_widget.set_data(assessment.confidence, assessment.market_state)
        
        # Trend Bar
        self.trend_bar.set_data(breadth.bullish_pct, breadth.bearish_pct, breadth.neutral_pct)
        
        # Key Metrics
        self.rs_leaders_label.setText(f"🟢 RS≥80: {breadth.rs_leaders_count} mã")
        self.rs_laggards_label.setText(f"🔴 RS≤20: {breadth.rs_laggards_count} mã")
        self.momentum_label.setText(f"📈 Momentum+: {breadth.momentum_positive_pct:.0f}%")
        self.avg_score_label.setText(f"📊 Điểm TB: {breadth.avg_score:.1f}")
        
        # Color coding for metrics
        if breadth.rs_leaders_count > breadth.rs_laggards_count:
            self.rs_leaders_label.setStyleSheet("color: #a6e3a1; font-weight: bold;")
        else:
            self.rs_laggards_label.setStyleSheet("color: #f38ba8; font-weight: bold;")
        
        # Technical Health Widget
        try:
            if tech_health:
                self.tech_health_widget.set_data(tech_health)
        except Exception as e:
            logging.warning('RadarTab: tech_health_widget update failed: %s', e)
        
        # Market Structure Widget
        try:
            if market_struct:
                self.market_struct_widget.set_data(market_struct)
        except Exception as e:
            logging.warning('RadarTab: market_struct_widget update failed: %s', e)
        
        # Sector Rotation
        try:
            self.emerging_widget.set_data(emerging)
            self.fading_widget.set_data(fading)
        except Exception as e:
            logging.warning('RadarTab: sector rotation widgets update failed: %s', e)
        
        # ===== v2.1: Rotation Phase + Leading Indicators =====
        try:
            if rotation_phase:
                self.rotation_widget.set_data(rotation_phase)
        except Exception as e:
            logging.warning('RadarTab: rotation_widget update failed: %s', e)
        
        try:
            if leading:
                self.leading_widget.set_data(leading)
        except Exception as e:
            logging.warning('RadarTab: leading_widget update failed: %s', e)
        
        # Histogram
        try:
            self.histogram_widget.set_data(distribution)
        except Exception as e:
            logging.warning('RadarTab: histogram_widget update failed: %s', e)
        
        # Insights — structured SmartInsightReport
        self._render_insight_report(insights)
        
        # Status + Last Refresh Timestamp
        # Preserve stale data warning — don't overwrite with success message
        if not is_stale:
            self.status_label.setText(
                f"✅ {breadth.total_stocks} mã | "
                f"Confidence: {assessment.confidence}% | "
                f"Signal: {assessment.signal_score:+.0f} | RS: {assessment.rs_score:+.0f} | Sector: {assessment.sector_score:+.0f}"
            )
        self.refresh_time_label.setText(f"🕐 {datetime.now().strftime('%H:%M:%S')}")
    
    def _render_insight_report(self, report: 'SmartInsightReport') -> None:
        """Render SmartInsightReport thành multi-section text trong Zone 5."""
        sections = []

        # 1. Headline
        sections.append(f"🎯 {report.headline}")
        sections.append('')

        # 2. Narrative
        sections.append(report.market_narrative)
        sections.append('')

        # 3. Context bullets
        if report.context_bullets:
            sections.append('📊 BỐI CẢNH')
            for bullet in report.context_bullets:
                sections.append(f'  • {bullet}')
            sections.append('')

        # 4. Notable points
        if report.notable_points:
            sections.append('🔍 ĐIỂM ĐÁNG CHÚ Ý')
            for i, point in enumerate(report.notable_points, 1):
                sections.append(f'  {i}. {point}')
            sections.append('')

        # 5. Warnings (if any)
        if report.warnings:
            sections.append('🚨 CẢNH BÁO')
            for warning in report.warnings:
                sections.append(f'  {warning}')
            sections.append('')

        # 6. Advisory
        sections.append(f'💡 TƯ VẤN: {report.advisory}')
        sections.append('')

        # 7. Confidence note (small footer)
        sections.append(f'ℹ️ {report.confidence_note}')

        self.insights_label.setText('\n'.join(sections))

    def refresh(self):
        """Public method để refresh từ bên ngoài"""
        self._load_data()

