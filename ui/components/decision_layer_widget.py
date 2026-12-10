#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Decision Layer Widget - Hiển thị kết quả Decision Layer từ AI
UPGRADED: Bổ sung ActionPanel, SetupChecklist, Collapsible Method Cards
"""

from typing import Dict, List, Optional
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame,
    QGridLayout, QProgressBar, QScrollArea, QGroupBox, QPushButton
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QCursor


class ActionPanel(QFrame):
    """Panel hiển thị hành động gợi ý - Nổi bật nhất trong Dashboard
    
    UPGRADED: Sử dụng confluence.final_status làm nguồn chính thức cho action,
    scenario chỉ cung cấp thông số giao dịch (entry, SL, TP).
    Hiển thị cảnh báo nếu có xung đột giữa scenario và confluence.
    """
    
    def __init__(self, scenario: Dict, current_price: float = 0, 
                 confluence: Optional[Dict] = None, parent=None):
        super().__init__(parent)
        self.setObjectName("actionPanel")
        self.setFrameShape(QFrame.StyledPanel)
        self._setup_ui(scenario, current_price, confluence)
    
    def _determine_action_from_scenario(self, scenario: Dict) -> str:
        """Xác định action từ scenario name/trigger (fallback logic)"""
        name = scenario.get('name', '').lower()
        trigger = scenario.get('trigger', '').lower()
        
        if 'buy' in name or 'mua' in trigger or 'breakout' in name:
            return 'BUY'
        elif 'sell' in name or 'bán' in trigger:
            return 'NO_TRADE'  # Map sell to NO_TRADE for consistency
        else:
            return 'WAIT'
    
    def _setup_ui(self, scenario: Dict, current_price: float, 
                  confluence: Optional[Dict] = None):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        
        # Header: HÀNH ĐỘNG + Status Badge
        header = QHBoxLayout()
        action_label = QLabel("🎯 HÀNH ĐỘNG")
        action_label.setFont(QFont("Segoe UI", 11, QFont.Bold))
        action_label.setStyleSheet("color: #a6e3a1;")
        header.addWidget(action_label)
        header.addStretch()
        
        # === CORE FIX: Xác định action từ confluence.final_status (ưu tiên) ===
        scenario_action = self._determine_action_from_scenario(scenario)
        
        if confluence:
            # Confluence là nguồn chính thức
            final_status = confluence.get('final_status', 'WAIT')
            # Normalize to uppercase
            if isinstance(final_status, str):
                final_status = final_status.upper()
            action_source = final_status
        else:
            # Fallback khi không có confluence
            action_source = scenario_action
        
        # Map status to display text and color
        action_map = {
            'BUY': ('MUA', '#a6e3a1', '#1e3a2f'),
            'WAIT': ('CHỜ', '#f9e2af', '#3a3a1e'),
            'NO_TRADE': ('KHÔNG GD', '#f38ba8', '#3a1e2f')
        }
        action_text, badge_color, gradient_start = action_map.get(
            action_source, ('CHỜ', '#f9e2af', '#3a3a1e')
        )
        
        # Add confidence indicator if high
        if confluence and confluence.get('confidence', 0) >= 0.7:
            action_text = f"{action_text} 💪"
        
        action_badge = QLabel(action_text)
        action_badge.setStyleSheet(f"""
            background-color: {badge_color};
            color: #1e1e2e;
            padding: 4px 16px;
            border-radius: 6px;
            font-weight: bold;
            font-size: 12px;
        """)
        header.addWidget(action_badge)
        layout.addLayout(header)
        
        # === Conflict Warning: Nếu scenario và confluence không khớp ===
        # Chỉ hiển thị cảnh báo nếu KHÔNG phải fallback scenario (có tên thực sự)
        is_fallback = scenario.get('_is_fallback', False)
        scenario_name = scenario.get('name', '')
        
        if not is_fallback and confluence and scenario_action != action_source:
            conflict_label = QLabel(f"⚠️ Kịch bản gợi ý {scenario_action} nhưng Hợp lưu là {action_source}")
            conflict_label.setWordWrap(True)
            conflict_label.setStyleSheet("color: #fab387; font-size: 9px; font-style: italic;")
            layout.addWidget(conflict_label)
        
        # Hiển thị tên kịch bản (nếu có và không phải fallback)
        if scenario_name and not is_fallback:
            scenario_name_label = QLabel(f"📋 {scenario_name}")
            scenario_name_label.setWordWrap(True)
            scenario_name_label.setStyleSheet("color: #74c7ec; font-size: 10px; font-weight: bold;")
            layout.addWidget(scenario_name_label)
        
        # Divider
        divider = QFrame()
        divider.setFrameShape(QFrame.HLine)
        divider.setStyleSheet("background-color: #45475a;")
        divider.setMaximumHeight(1)
        layout.addWidget(divider)
        
        # Entry Zone + R/R
        entry_zone = scenario.get('entry_zone', [])
        risk_reward = scenario.get('risk_reward', 0)
        
        metrics_layout = QHBoxLayout()
        if entry_zone and len(entry_zone) >= 1:
            if len(entry_zone) >= 2:
                entry_text = f"Entry: {entry_zone[0]:,.1f} - {entry_zone[1]:,.1f}"
            else:
                entry_text = f"Entry: {entry_zone[0]:,.1f}"
            entry_label = QLabel(entry_text)
            entry_label.setStyleSheet("color: #89b4fa; font-size: 11px; font-weight: bold;")
            metrics_layout.addWidget(entry_label)
        
        metrics_layout.addStretch()
        
        if risk_reward and risk_reward > 0:
            rr_label = QLabel(f"R/R: 1:{risk_reward:.1f}")
            rr_color = "#a6e3a1" if risk_reward >= 2 else ("#f9e2af" if risk_reward >= 1 else "#f38ba8")
            rr_label.setStyleSheet(f"color: {rr_color}; font-size: 11px; font-weight: bold;")
            metrics_layout.addWidget(rr_label)
        
        if entry_zone or risk_reward:
            layout.addLayout(metrics_layout)
        
        # SL + TP
        stop_loss = scenario.get('stop_loss')
        targets = scenario.get('targets', [])
        
        levels_layout = QHBoxLayout()
        if stop_loss and current_price > 0:
            sl_pct = ((stop_loss - current_price) / current_price * 100)
            sl_label = QLabel(f"🛑 SL: {stop_loss:,.1f} ({sl_pct:+.1f}%)")
            sl_label.setStyleSheet("color: #f38ba8; font-size: 10px;")
            levels_layout.addWidget(sl_label)
        elif stop_loss:
            sl_label = QLabel(f"🛑 SL: {stop_loss:,.1f}")
            sl_label.setStyleSheet("color: #f38ba8; font-size: 10px;")
            levels_layout.addWidget(sl_label)
        
        levels_layout.addStretch()
        
        if targets and len(targets) > 0:
            tp1 = targets[0]
            if current_price > 0:
                tp_pct = ((tp1 - current_price) / current_price * 100)
                tp_label = QLabel(f"🎯 TP1: {tp1:,.1f} ({tp_pct:+.1f}%)")
            else:
                tp_label = QLabel(f"🎯 TP1: {tp1:,.1f}")
            tp_label.setStyleSheet("color: #a6e3a1; font-size: 10px;")
            levels_layout.addWidget(tp_label)
        
        if stop_loss or targets:
            layout.addLayout(levels_layout)
        
        # Additional targets (TP2, TP3)
        if targets and len(targets) > 1:
            more_targets_text = " | ".join([f"TP{i+2}: {t:,.1f}" for i, t in enumerate(targets[1:3])])
            more_targets = QLabel(f"📈 {more_targets_text}")
            more_targets.setStyleSheet("color: #94e2d5; font-size: 9px;")
            layout.addWidget(more_targets)
        
        # Timeframe / Validity
        timeframe = scenario.get('timeframe', 'swing')
        timeframe_map = {
            'intraday': '⚡ Intraday (1-2 phiên)', 
            'swing': '📊 Swing (3-10 phiên)', 
            'position': '📅 Position (2-4 tuần)'
        }
        validity = timeframe_map.get(timeframe, f"⏰ {timeframe}")
        
        validity_label = QLabel(validity)
        validity_label.setStyleSheet("color: #cba6f7; font-size: 10px;")
        layout.addWidget(validity_label)
        
        # Trigger condition
        trigger_text = scenario.get('trigger', '')
        if trigger_text:
            trigger_label = QLabel(f"📍 {trigger_text}")
            trigger_label.setWordWrap(True)
            trigger_label.setStyleSheet("color: #a6adc8; font-size: 10px; font-style: italic;")
            layout.addWidget(trigger_label)
        
        # Panel styling - màu viền động theo action
        self.setStyleSheet(f"""
            #actionPanel {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {gradient_start}, stop:1 #1e1e2e);
                border: 2px solid {badge_color};
                border-radius: 10px;
            }}
        """)


class SetupChecklist(QFrame):
    """Checklist điều kiện vào lệnh dựa trên method states"""
    
    def __init__(self, method_states: List[Dict], confluence: Optional[Dict] = None, parent=None):
        super().__init__(parent)
        self.setObjectName("setupChecklist")
        self._setup_ui(method_states, confluence)
    
    def _setup_ui(self, method_states: List[Dict], confluence: Optional[Dict]):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)
        
        # Count conditions met
        total = len(method_states)
        met = sum(1 for m in method_states if m.get('status') == 'BUY')
        
        # Header with progress
        header = QHBoxLayout()
        header_label = QLabel(f"📋 ĐIỀU KIỆN ENTRY")
        header_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        header_label.setStyleSheet("color: #89b4fa;")
        header.addWidget(header_label)
        
        header.addStretch()
        
        # Progress indicator
        if total > 0:
            progress_color = "#a6e3a1" if met == total else ("#f9e2af" if met >= total / 2 else "#f38ba8")
            progress_label = QLabel(f"{met}/{total} ✓")
            progress_label.setStyleSheet(f"color: {progress_color}; font-weight: bold; font-size: 11px;")
            header.addWidget(progress_label)
        
        layout.addLayout(header)
        
        # Checklist items
        for method in method_states:
            status = method.get('status', 'WAIT')
            name = method.get('method', 'Unknown').upper()
            phase = method.get('phase', '')
            
            # Icon based on status
            if status == 'BUY':
                icon = "✅"
                color = "#a6e3a1"
            elif status == 'WAIT':
                icon = "⬜"
                color = "#f9e2af"
            else:  # NO_TRADE
                icon = "❌"
                color = "#f38ba8"
            
            # Build text
            if phase:
                text = f"{icon} {name}: {phase}"
            else:
                text = f"{icon} {name}"
            
            item_label = QLabel(text)
            item_label.setStyleSheet(f"color: {color}; font-size: 10px; padding-left: 8px;")
            layout.addWidget(item_label)
        
        # Market alignment warning
        if confluence and not confluence.get('market_alignment', True):
            warning = QLabel("⚠️ Ngược xu hướng thị trường chung")
            warning.setStyleSheet("color: #fab387; font-size: 10px; font-weight: bold; margin-top: 4px;")
            layout.addWidget(warning)
        
        self.setStyleSheet("""
            #setupChecklist {
                background-color: #181825;
                border: 1px solid #45475a;
                border-radius: 8px;
            }
        """)


class ConfluencePanelCompact(QFrame):
    """Panel hiển thị kết quả hợp lưu (Confluence) - Version thu gọn"""
    
    def __init__(self, confluence_data: Dict, num_methods: int = 0, parent=None):
        super().__init__(parent)
        self.setObjectName("confluencePanel")
        self.setFrameShape(QFrame.StyledPanel)
        self._setup_ui(confluence_data, num_methods)
    
    def _setup_ui(self, data: Dict, num_methods: int):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        
        # Row 1: Title + Final Status Badge
        header = QHBoxLayout()
        title = QLabel("🎯 HỢP LƯU")
        title.setFont(QFont("Segoe UI", 10, QFont.Bold))
        title.setStyleSheet("color: #cba6f7;")
        header.addWidget(title)
        
        header.addStretch()
        
        # Score display (compact)
        score = data.get('total_score', 0)
        confidence = data.get('confidence', 0.5)
        score_label = QLabel(f"{score:.0f}/100 │ {confidence*100:.0f}%")
        score_color = "#a6e3a1" if score >= 70 else ("#f9e2af" if score >= 40 else "#f38ba8")
        score_label.setStyleSheet(f"color: {score_color}; font-weight: bold; font-size: 11px;")
        header.addWidget(score_label)
        
        # Final status badge
        final_status = data.get('final_status', 'WAIT')
        status_colors = {
            'BUY': '#a6e3a1',
            'WAIT': '#f9e2af',
            'NO_TRADE': '#f38ba8'
        }
        status_label = QLabel(final_status)
        status_label.setStyleSheet(f"""
            background-color: {status_colors.get(final_status, '#6c7086')};
            color: #1e1e2e;
            padding: 2px 10px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 10px;
        """)
        header.addWidget(status_label)
        layout.addLayout(header)
        
        # Row 2: Signal strength + Position size + Consensus
        badges_layout = QHBoxLayout()
        
        # Signal strength badge
        signal_strength = data.get('signal_strength', 'moderate')
        strength_colors = {'strong': '#a6e3a1', 'moderate': '#f9e2af', 'weak': '#f38ba8'}
        strength_icons = {'strong': '💪', 'moderate': '👌', 'weak': '👎'}
        strength_badge = QLabel(f"{strength_icons.get(signal_strength, '❓')} {signal_strength.upper()}")
        strength_badge.setStyleSheet(f"""
            background-color: {strength_colors.get(signal_strength, '#6c7086')};
            color: #1e1e2e;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 9px;
        """)
        badges_layout.addWidget(strength_badge)
        
        # Position size badge
        position_size = data.get('position_size', 'half')
        size_colors = {'full': '#a6e3a1', 'half': '#89b4fa', 'quarter': '#f9e2af', 'none': '#f38ba8'}
        size_badge = QLabel(f"💰 {position_size.upper()}")
        size_badge.setStyleSheet(f"""
            background-color: {size_colors.get(position_size, '#6c7086')};
            color: #1e1e2e;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 9px;
        """)
        badges_layout.addWidget(size_badge)
        
        badges_layout.addStretch()
        
        # Market alignment
        market_alignment = data.get('market_alignment', True)
        align_text = "✓ Thị trường" if market_alignment else "⚠️ Ngược TT"
        align_color = "#94e2d5" if market_alignment else "#fab387"
        align_label = QLabel(align_text)
        align_label.setStyleSheet(f"color: {align_color}; font-size: 9px;")
        badges_layout.addWidget(align_label)
        
        layout.addLayout(badges_layout)
        
        # Conflicts (only if present)
        conflicts = data.get('conflicts', [])
        if conflicts:
            conflict_text = "⚠️ " + " • ".join(conflicts[:2])
            conflict_label = QLabel(conflict_text)
            conflict_label.setWordWrap(True)
            conflict_label.setStyleSheet("color: #fab387; font-size: 9px;")
            layout.addWidget(conflict_label)
        
        # Panel styling
        self.setStyleSheet("""
            #confluencePanel {
                background-color: #181825;
                border: 1px solid #cba6f7;
                border-radius: 8px;
            }
        """)


class CollapsibleMethodCard(QFrame):
    """Card hiển thị trạng thái phương pháp - Có thể expand/collapse"""
    
    def __init__(self, method_data: Dict, expanded: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("methodStateCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.expanded = expanded
        self.method_data = method_data
        self.setCursor(QCursor(Qt.PointingHandCursor))
        self._setup_ui(method_data)
    
    def _setup_ui(self, data: Dict):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(8, 6, 8, 6)
        self.main_layout.setSpacing(4)
        
        # Header (always visible)
        header = QHBoxLayout()
        
        expand_icon = "▼" if self.expanded else "▸"
        method_name = data.get('method', 'Unknown').upper()
        self.method_label = QLabel(f"{expand_icon} {method_name}")
        self.method_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.method_label.setStyleSheet("color: #cdd6f4;")
        header.addWidget(self.method_label)
        
        header.addStretch()
        
        # Confidence
        confidence = data.get('confidence', 0.5)
        conf_label = QLabel(f"{confidence*100:.0f}%")
        conf_color = "#a6e3a1" if confidence >= 0.7 else ("#f9e2af" if confidence >= 0.5 else "#f38ba8")
        conf_label.setStyleSheet(f"color: {conf_color}; font-size: 10px; font-weight: bold;")
        header.addWidget(conf_label)
        
        # Status badge
        status = data.get('status', 'WAIT')
        status_colors = {'BUY': '#a6e3a1', 'WAIT': '#f9e2af', 'NO_TRADE': '#f38ba8'}
        status_label = QLabel(status)
        status_label.setStyleSheet(f"""
            background-color: {status_colors.get(status, '#6c7086')};
            color: #1e1e2e;
            padding: 2px 8px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 9px;
        """)
        header.addWidget(status_label)
        
        self.main_layout.addLayout(header)
        
        # Details container (collapsible)
        self.details_widget = QWidget()
        self.details_widget.setVisible(self.expanded)
        details_layout = QVBoxLayout(self.details_widget)
        details_layout.setContentsMargins(16, 4, 0, 0)
        details_layout.setSpacing(2)
        
        # Bias
        bias = data.get('bias', 'neutral')
        bias_icons = {'bullish': '🟢', 'bearish': '🔴', 'neutral': '🟡', 'correction': '🟠'}
        bias_label = QLabel(f"{bias_icons.get(bias, '⚪')} Xu hướng: {bias.title()}")
        bias_label.setStyleSheet("color: #cdd6f4; font-size: 10px;")

        details_layout.addWidget(bias_label)
        
        # Phase
        phase = data.get('phase')
        if phase:
            phase_label = QLabel(f"📍 Pha: {phase}")
            phase_label.setStyleSheet("color: #89dceb; font-size: 10px;")
            details_layout.addWidget(phase_label)
        
        # Key signals
        signals = data.get('key_signals', [])
        if signals:
            signals_text = "✅ " + " | ".join(signals[:3])
            signals_label = QLabel(signals_text)
            signals_label.setWordWrap(True)
            signals_label.setStyleSheet("color: #94e2d5; font-size: 10px;")
            details_layout.addWidget(signals_label)
        
        # Next event
        next_event = data.get('next_event')
        if next_event:
            next_label = QLabel(f"⏭️ Tiếp: {next_event}")
            next_label.setWordWrap(True)
            next_label.setStyleSheet("color: #cba6f7; font-size: 10px;")
            details_layout.addWidget(next_label)
        
        # Invalidations
        invalidations = data.get('invalidations', [])
        if invalidations:
            inv_text = "⚠️ " + " | ".join(invalidations[:2])
            inv_label = QLabel(inv_text)
            inv_label.setWordWrap(True)
            inv_label.setStyleSheet("color: #fab387; font-size: 10px;")
            details_layout.addWidget(inv_label)
        
        self.main_layout.addWidget(self.details_widget)
        
        # Card styling
        self.setStyleSheet("""
            #methodStateCard {
                background-color: #1e1e2e;
                border: 1px solid #45475a;
                border-radius: 6px;
            }
            #methodStateCard:hover {
                border-color: #89b4fa;
            }
        """)
    
    def mousePressEvent(self, event):
        """Toggle expand/collapse on click"""
        self.expanded = not self.expanded
        self.details_widget.setVisible(self.expanded)
        
        # Update icon
        expand_icon = "▼" if self.expanded else "▸"
        method_name = self.method_data.get('method', 'Unknown').upper()
        self.method_label.setText(f"{expand_icon} {method_name}")
        
        super().mousePressEvent(event)


# Keep backward compatibility with old MethodStateCard and ConfluencePanel
class MethodStateCard(CollapsibleMethodCard):
    """Alias for backward compatibility"""
    pass


class ConfluencePanel(ConfluencePanelCompact):
    """Alias for backward compatibility"""
    pass


class InsightsPanel(QFrame):
    """Panel hiển thị Key Insights và Risk Factors - Collapsible"""
    
    def __init__(self, key_insights: List[str] = None, risk_factors: List[str] = None, parent=None):
        super().__init__(parent)
        self.setObjectName("insightsPanel")
        self.expanded = True
        self.key_insights = key_insights or []
        self.risk_factors = risk_factors or []
        self.setCursor(QCursor(Qt.PointingHandCursor))
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)
        
        # Header (clickable to toggle)
        header = QHBoxLayout()
        self.header_label = QLabel("▼ 💡 INSIGHTS & RISKS")
        self.header_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.header_label.setStyleSheet("color: #89dceb;")
        header.addWidget(self.header_label)
        header.addStretch()
        
        # Count badges
        if self.key_insights:
            insight_badge = QLabel(f"💡{len(self.key_insights)}")
            insight_badge.setStyleSheet("color: #a6e3a1; font-size: 10px;")
            header.addWidget(insight_badge)
        if self.risk_factors:
            risk_badge = QLabel(f"⚠️{len(self.risk_factors)}")
            risk_badge.setStyleSheet("color: #fab387; font-size: 10px;")
            header.addWidget(risk_badge)
        
        layout.addLayout(header)
        
        # Content container (collapsible)
        self.content_widget = QWidget()
        content_layout = QVBoxLayout(self.content_widget)
        content_layout.setContentsMargins(8, 4, 0, 0)
        content_layout.setSpacing(2)
        
        # Key insights
        for insight in self.key_insights[:4]:
            label = QLabel(f"💡 {insight}")
            label.setWordWrap(True)
            label.setStyleSheet("color: #a6e3a1; font-size: 10px;")
            content_layout.addWidget(label)
        
        # Risk factors
        for risk in self.risk_factors[:3]:
            label = QLabel(f"⚠️ {risk}")
            label.setWordWrap(True)
            label.setStyleSheet("color: #fab387; font-size: 10px;")
            content_layout.addWidget(label)
        
        layout.addWidget(self.content_widget)
        
        self.setStyleSheet("""
            #insightsPanel {
                background-color: #181825;
                border: 1px solid #45475a;
                border-radius: 8px;
            }
        """)
    
    def mousePressEvent(self, event):
        """Toggle expand/collapse"""
        self.expanded = not self.expanded
        self.content_widget.setVisible(self.expanded)
        icon = "▼" if self.expanded else "▸"
        self.header_label.setText(f"{icon} 💡 INSIGHTS & RISKS")
        super().mousePressEvent(event)


class VisualAnalysisPanel(QFrame):
    """Panel hiển thị Visual Analysis - Chart Patterns, Volume Profile, Key Levels"""
    
    def __init__(self, visual_analysis: Dict, parent=None):
        super().__init__(parent)
        self.setObjectName("visualAnalysisPanel")
        self._setup_ui(visual_analysis)
    
    def _setup_ui(self, data: Dict):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)
        
        # Header
        header = QLabel("📊 VISUAL ANALYSIS")
        header.setFont(QFont("Segoe UI", 10, QFont.Bold))
        header.setStyleSheet("color: #cba6f7;")
        layout.addWidget(header)
        
        # Chart Patterns
        patterns = data.get('chart_patterns', [])
        if patterns:
            patterns_text = " • ".join(patterns[:3])
            patterns_label = QLabel(f"📈 Patterns: {patterns_text}")
            patterns_label.setWordWrap(True)
            patterns_label.setStyleSheet("color: #89b4fa; font-size: 10px;")
            layout.addWidget(patterns_label)
        
        # Volume Profile
        vp = data.get('volume_profile', {})
        if vp:
            zone = vp.get('current_zone', 'unknown')
            poc = vp.get('poc', 0)
            zone_colors = {
                'above_poc': '#a6e3a1',
                'at_poc': '#f9e2af',
                'below_poc': '#f38ba8',
                'in_value_area': '#89b4fa',
                'outside_value_area': '#fab387'
            }
            zone_text = zone.replace('_', ' ').title()
            if poc:
                vp_label = QLabel(f"📊 Volume Profile: {zone_text} (POC: {poc:,.1f})")
            else:
                vp_label = QLabel(f"📊 Volume Profile: {zone_text}")
            vp_label.setStyleSheet(f"color: {zone_colors.get(zone, '#cdd6f4')}; font-size: 10px;")
            layout.addWidget(vp_label)
        
        # Ichimoku (if present)
        ichimoku = data.get('ichimoku_levels', {})
        if ichimoku:
            price_vs_kumo = ichimoku.get('price_vs_kumo', 'unknown')
            kumo_color = ichimoku.get('kumo_color', 'neutral')
            kumo_twist = ichimoku.get('kumo_twist_ahead', False)
            
            ichi_parts = [f"Price: {price_vs_kumo.title()} Kumo"]
            if kumo_color:
                ichi_parts.append(f"Kumo: {kumo_color.title()}")
            if kumo_twist:
                ichi_parts.append("⚡ Twist ahead")
            
            ichi_color = '#a6e3a1' if price_vs_kumo == 'above' else ('#f38ba8' if price_vs_kumo == 'below' else '#f9e2af')
            ichi_label = QLabel(f"☁️ Ichimoku: {' | '.join(ichi_parts)}")
            ichi_label.setStyleSheet(f"color: {ichi_color}; font-size: 10px;")
            layout.addWidget(ichi_label)
        
        # Key Price Levels (compact badges)
        levels = data.get('key_price_levels', [])
        if levels:
            levels_layout = QHBoxLayout()
            levels_layout.setSpacing(4)
            
            for lvl in levels[:4]:
                level_val = lvl.get('level', 0)
                level_type = lvl.get('type', 'unknown')
                strength = lvl.get('strength', 'moderate')
                
                type_colors = {
                    'support': '#a6e3a1',
                    'resistance': '#f38ba8',
                    'poc': '#cba6f7',
                    'vah': '#89b4fa',
                    'val': '#94e2d5'
                }
                type_icons = {
                    'support': '🟢',
                    'resistance': '🔴',
                    'poc': '🎯',
                    'vah': '🔵',
                    'val': '🟣'
                }
                
                badge = QLabel(f"{type_icons.get(level_type, '⚪')}{level_val:,.0f}")
                badge.setStyleSheet(f"""
                    background-color: {type_colors.get(level_type, '#6c7086')};
                    color: #1e1e2e;
                    padding: 1px 4px;
                    border-radius: 3px;
                    font-size: 9px;
                    font-weight: bold;
                """)
                badge.setToolTip(f"{level_type.title()} ({strength})")
                levels_layout.addWidget(badge)
            
            levels_layout.addStretch()
            layout.addLayout(levels_layout)
        
        self.setStyleSheet("""
            #visualAnalysisPanel {
                background-color: #181825;
                border: 1px solid #cba6f7;
                border-radius: 8px;
            }
        """)


class DecisionLayerWidget(QWidget):
    """Widget chính hiển thị toàn bộ Decision Layer (Sidebar version)
    
    UPGRADED: Thêm ActionPanel, SetupChecklist, Collapsible Method Cards
    """
    
    close_requested = Signal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("decisionLayerWidget")
        self._setup_ui()
    
    def _setup_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(6, 6, 6, 6)
        self.main_layout.setSpacing(8)
        
        # Header với nút đóng
        header = QHBoxLayout()
        title = QLabel("📊 DASHBOARD")
        title.setFont(QFont("Segoe UI", 12, QFont.Bold))
        title.setStyleSheet("color: #89b4fa;")
        header.addWidget(title)
        
        header.addStretch()
        
        self.close_btn = QPushButton("×")
        self.close_btn.setFixedSize(24, 24)
        self.close_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                color: #f38ba8;
                font-size: 20px;
                border: none;
                font-weight: bold;
            }
            QPushButton:hover {
                color: #eba0ac;
            }
        """)
        self.close_btn.clicked.connect(lambda: self.close_requested.emit())
        header.addWidget(self.close_btn)
        
        self.main_layout.addLayout(header)
        
        # Scroll Area cho nội dung
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setStyleSheet("background-color: transparent;")
        
        self.content_container = QWidget()
        self.content_layout = QVBoxLayout(self.content_container)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(8)
        
        self.scroll.setWidget(self.content_container)
        self.main_layout.addWidget(self.scroll)
        
        # Placeholder
        self.placeholder = QLabel("Chưa có dữ liệu phân tích chi tiết")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setStyleSheet("color: #6c7086; font-style: italic;")
        self.content_layout.addWidget(self.placeholder)
    
    def _create_placeholder(self) -> QLabel:
        """Tạo placeholder label mới"""
        placeholder = QLabel("Chưa có dữ liệu phân tích chi tiết")
        placeholder.setAlignment(Qt.AlignCenter)
        placeholder.setStyleSheet("color: #6c7086; font-style: italic;")
        return placeholder
    
    def _clear_content_layout(self):
        """Xóa tất cả widgets trong content_layout một cách an toàn"""
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            if item.widget():
                widget = item.widget()
                widget.setParent(None)
                widget.deleteLater()
    
    def update_data(self, 
                    method_states: List[Dict], 
                    confluence: Optional[Dict],
                    trading_scenarios: List[Dict] = None,
                    visual_analysis: Dict = None,
                    current_price: float = 0,
                    key_insights: List[str] = None,
                    risk_factors: List[str] = None):
        """Cập nhật dữ liệu Decision Layer
        
        Args:
            method_states: Danh sách trạng thái các phương pháp phân tích
            confluence: Kết quả hợp lưu
            trading_scenarios: Kịch bản giao dịch
            visual_analysis: Phân tích visual (chart patterns, volume profile, ichimoku)
            current_price: Giá hiện tại để tính % thay đổi
            key_insights: Các insight quan trọng từ phân tích
            risk_factors: Các yếu tố rủi ro cần lưu ý
        """
        # Default
        if trading_scenarios is None:
            trading_scenarios = []
        if key_insights is None:
            key_insights = []
        if risk_factors is None:
            risk_factors = []
        
        # Clear existing widgets
        self._clear_content_layout()
        
        if not method_states and not confluence and not trading_scenarios:
            self.content_layout.addWidget(self._create_placeholder())
            return
        
        # 1. ACTION PANEL - Luôn truyền confluence để xác định action chính xác
        if trading_scenarios and len(trading_scenarios) > 0:
            primary_scenario = trading_scenarios[0]
            # Truyền confluence để ActionPanel dùng final_status làm nguồn chính thức
            self.content_layout.addWidget(
                ActionPanel(primary_scenario, current_price, confluence=confluence)
            )
        elif confluence and confluence.get('total_score', 0) > 0:
            # Fallback: tạo ActionPanel từ confluence khi không có scenarios
            # Đánh dấu _is_fallback để không hiển thị cảnh báo xung đột giả
            fallback_scenario = {
                'name': '',  # Không có tên kịch bản thực
                '_is_fallback': True,  # Flag để skip conflict warning
                'probability': confluence.get('confidence', 0.5),
                'trigger': f"Hợp lưu Score: {confluence.get('total_score', 0):.0f}/100",
                'timeframe': 'swing'
            }
            self.content_layout.addWidget(
                ActionPanel(fallback_scenario, current_price, confluence=confluence)
            )
        
        # 2. INSIGHTS PANEL (key insights + risk factors)
        if key_insights or risk_factors:
            self.content_layout.addWidget(InsightsPanel(key_insights, risk_factors))
        
        # 3. SETUP CHECKLIST
        if method_states:
            self.content_layout.addWidget(SetupChecklist(method_states, confluence))
        
        # 4. CONFLUENCE PANEL (compact)
        if confluence:
            self.content_layout.addWidget(ConfluencePanelCompact(confluence, len(method_states)))
        
        # 5. VISUAL ANALYSIS PANEL (chart patterns, volume profile, key levels)
        if visual_analysis:
            # Check if visual_analysis has meaningful data
            has_data = (
                visual_analysis.get('chart_patterns') or 
                visual_analysis.get('volume_profile') or
                visual_analysis.get('ichimoku_levels') or
                visual_analysis.get('key_price_levels')
            )
            if has_data:
                self.content_layout.addWidget(VisualAnalysisPanel(visual_analysis))
        
        # 6. COLLAPSIBLE METHOD CARDS
        if method_states:
            methods_label = QLabel("📊 CHI TIẾT PHƯƠNG PHÁP")
            methods_label.setStyleSheet("color: #6c7086; font-size: 9px; margin-top: 4px;")
            self.content_layout.addWidget(methods_label)
            
            for method_data in method_states:
                card = CollapsibleMethodCard(method_data, expanded=False)
                self.content_layout.addWidget(card)
        
        # Add stretch at end
        self.content_layout.addStretch()
    
    def clear(self):
        """Xóa dữ liệu hiển thị"""
        self.update_data([], None)
