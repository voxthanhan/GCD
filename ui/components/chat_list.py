#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chat List Component - Hiển thị hội thoại dạng bong bóng với hỗ trợ Markdown
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QScrollArea, QLabel, QFrame, QHBoxLayout,
    QTextBrowser, QSizePolicy
)
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QFont
import re


class MessageBubble(QFrame):
    """Widget hiển thị một tin nhắn dạng bong bóng"""
    
    # Pre-compiled regex patterns (class-level, compile 1 lần duy nhất)
    _RE_H3 = re.compile(r'^### (.+)$', re.MULTILINE)
    _RE_H2 = re.compile(r'^## (.+)$', re.MULTILINE)
    _RE_H1 = re.compile(r'^# (.+)$', re.MULTILINE)
    _RE_BOLD = re.compile(r'\*\*(.+?)\*\*')
    _RE_ITALIC = re.compile(r'\*(.+?)\*')
    _RE_CODE_BLOCK = re.compile(r'```(\w+)?\n(.*?)```', re.DOTALL)
    _RE_INLINE_CODE = re.compile(r'`([^`]+)`')
    _RE_LIST_ITEM = re.compile(r'^- (.+)$', re.MULTILINE)
    _RE_LIST_WRAP = re.compile(r'(<li>.*</li>\n?)+')
    _RE_NUMBERED = re.compile(r'^\d+\. (.+)$', re.MULTILINE)
    
    def __init__(self, content: str, role: str, parent=None):
        super().__init__(parent)
        self.role = role
        self._setup_ui(content)
    
    def _setup_ui(self, content: str):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(0)
        
        # Sử dụng QTextBrowser thay vì QLabel để word-wrap tốt hơn
        self.content_browser = QTextBrowser()
        self.content_browser.setOpenExternalLinks(True)
        self.content_browser.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.content_browser.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        # Không cho phép mở rộng ngang
        self.content_browser.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.content_browser.document().setDocumentMargin(0)
        
        # Chuyển Markdown sang HTML
        html_content = self._markdown_to_html(content)
        self.content_browser.setHtml(html_content)
        
        # Tính chiều cao phù hợp với nội dung
        self.content_browser.document().setTextWidth(self.content_browser.viewport().width())
        doc_height = self.content_browser.document().size().height()
        self.content_browser.setMinimumHeight(int(doc_height) + 10)
        
        # Style cho text browser
        browser_style = """
            QTextBrowser {
                background-color: transparent;
                border: none;
                color: #cdd6f4;
                font-size: 13px;
                line-height: 1.5;
            }
        """
        self.content_browser.setStyleSheet(browser_style)
        
        layout.addWidget(self.content_browser)
        
        if self.role == 'user':
            # Tin nhắn người dùng
            self.setStyleSheet("""
                MessageBubble {
                    background-color: #45475a;
                    border-radius: 12px;
                }
            """)
        else:
            # Tin nhắn AI
            self.setStyleSheet("""
                MessageBubble {
                    background-color: #313244;
                    border-radius: 12px;
                }
            """)
    
    def _markdown_to_html(self, text: str) -> str:
        """Chuyển đổi Markdown đơn giản sang HTML (sử dụng pre-compiled regex)"""
        if not text:
            return ""
        
        # Escape HTML
        text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        
        # Headers - sử dụng pre-compiled patterns
        text = self._RE_H3.sub(r'<h4 style="color: #89b4fa; margin: 8px 0;">\1</h4>', text)
        text = self._RE_H2.sub(r'<h3 style="color: #89b4fa; margin: 10px 0;">\1</h3>', text)
        text = self._RE_H1.sub(r'<h2 style="color: #89b4fa; margin: 12px 0;">\1</h2>', text)
        
        # Bold và Italic
        text = self._RE_BOLD.sub(r'<b>\1</b>', text)
        text = self._RE_ITALIC.sub(r'<i>\1</i>', text)
        
        # Code blocks - sử dụng word-wrap
        text = self._RE_CODE_BLOCK.sub(
            r'<pre style="background: #1e1e2e; padding: 10px; border-radius: 4px; white-space: pre-wrap; word-wrap: break-word;">\2</pre>',
            text
        )
        
        # Inline code
        text = self._RE_INLINE_CODE.sub(r'<code style="background: #45475a; padding: 2px 6px; border-radius: 3px;">\1</code>', text)
        
        # Lists
        text = self._RE_LIST_ITEM.sub(r'<li>\1</li>', text)
        text = self._RE_LIST_WRAP.sub(r'<ul style="margin: 4px 0; padding-left: 20px;">\g<0></ul>', text)
        
        # Numbered lists
        text = self._RE_NUMBERED.sub(r'<li>\1</li>', text)
        
        # Line breaks
        text = text.replace('\n\n', '<br><br>')
        text = text.replace('\n', '<br>')
        
        return f'<div style="color: #cdd6f4;">{text}</div>'


class ChatListWidget(QWidget):
    """Widget danh sách chat với scrolling"""
    
    message_clicked = Signal(int)  # Signal khi click vào tin nhắn
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Scroll area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet("QScrollArea { border: none; }")
        
        # Container cho messages
        self.messages_container = QWidget()
        self.messages_layout = QVBoxLayout(self.messages_container)
        self.messages_layout.setSpacing(10)
        self.messages_layout.setContentsMargins(10, 10, 10, 10)
        self.messages_layout.addStretch()  # Đẩy tin nhắn lên trên
        
        self.scroll_area.setWidget(self.messages_container)
        layout.addWidget(self.scroll_area)
        
        self.messages = []
    
    def add_message(self, content: str, role: str):
        """
        Thêm tin nhắn mới
        
        Args:
            content: Nội dung tin nhắn
            role: 'user' hoặc 'ai'
        """
        # Xóa stretch cuối cùng
        stretch_item = self.messages_layout.takeAt(self.messages_layout.count() - 1)
        
        # Thêm bubble mới
        bubble = MessageBubble(content, role)
        self.messages_layout.addWidget(bubble)
        self.messages.append(bubble)
        
        # Thêm lại stretch
        self.messages_layout.addStretch()
        
        # Scroll xuống cuối
        self.scroll_to_bottom()
    
    def scroll_to_bottom(self):
        """Scroll xuống tin nhắn cuối cùng sau khi layout update"""
        # Đợi event loop xử lý layout mới rồi mới scroll
        QTimer.singleShot(0, self._do_scroll_to_bottom)
    
    def _do_scroll_to_bottom(self):
        """Thực hiện scroll sau khi layout đã update"""
        scrollbar = self.scroll_area.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def clear_messages(self):
        """Xóa tất cả tin nhắn"""
        for bubble in self.messages:
            bubble.setParent(None)  # Ngắt parent trước
            bubble.deleteLater()
        self.messages.clear()
    
    def load_messages(self, messages: list):
        """
        Tải danh sách tin nhắn
        
        Args:
            messages: List of {'role': str, 'content': str}
        """
        self.clear_messages()
        for msg in messages:
            self.add_message(msg['content'], msg['role'])
