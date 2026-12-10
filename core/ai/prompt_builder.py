#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prompt Builder Module - Quản lý các mẫu prompt cho AI
Sử dụng Jinja2 templating engine với hỗ trợ đa phong cách phân tích
"""

from typing import Dict, Optional, List
from pathlib import Path
import json

from jinja2 import Environment, FileSystemLoader, TemplateNotFound

import yaml

from utils.logger import LoggerMixin

# Thư mục chứa templates
TEMPLATES_DIR = Path(__file__).parent / "templates"


def _load_market_indices() -> set:
    """Load danh sách chỉ số thị trường từ config/watchlists.yaml"""
    config_path = Path(__file__).parent.parent.parent / "config" / "watchlists.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f) or {}
        import logging
        logging.getLogger(__name__).info(f"Loaded YAML config from: {config_path}")
    return set(config.get('market_indices', []))


# Danh sách các chỉ số thị trường (tự động dùng market_index template)
MARKET_INDICES = _load_market_indices()

# Mapping style name -> template file
STYLE_TEMPLATES = {
    'standard': 'standard.j2',
    'smc': 'smc.j2',
    'wyckoff': 'wyckoff.j2',
    'elliott': 'elliott.j2',
    'ichimoku': 'ichimoku.j2',
    'market_index': 'market_index.j2',
    'quick': 'quick.j2',
}


class PromptBuilder(LoggerMixin):
    """
    Xây dựng prompt cho Gemini AI sử dụng Jinja2 templating
    
    Features:
    - Hỗ trợ nhiều phong cách phân tích (SMC, Wyckoff, Elliott, Ichimoku, ...)
    - Tự động phát hiện chỉ số thị trường và chọn template phù hợp
    - Template inheritance cho việc bảo trì dễ dàng
    """
    
    def __init__(self):
        # Khởi tạo Jinja2 Environment
        self.env = Environment(
            loader=FileSystemLoader(str(TEMPLATES_DIR)),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self.logger.info(f"PromptBuilder đã khởi tạo với templates từ: {TEMPLATES_DIR}")
    
    def _prepare_market_context(self, market_context: Optional[Dict]) -> str:
        """
        Chuẩn bị phần market context cho template
        
        Args:
            market_context: Dictionary chứa thông tin thị trường
            
        Returns:
            String đã format cho prompt
        """
        if not market_context:
            return ""
        
        market_lines = ["=== THỊ TRƯỜNG CHUNG ==="]
        
        # VNIndex
        vnindex_current = market_context.get('vnindex_current')
        if vnindex_current:
            market_lines.append(f"- VN-Index: {vnindex_current:,.2f}")
            vnindex_change = market_context.get('vnindex_change_pct', 0)
            market_lines.append(f"- Thay đổi VNI: {vnindex_change:+.2f}%")
        
        # HNX Index
        hnx_current = market_context.get('hnxindex_current')
        if hnx_current:
            market_lines.append(f"- HNX-Index: {hnx_current:,.2f}")
            hnx_change = market_context.get('hnxindex_change_pct', 0)
            market_lines.append(f"- Thay đổi HNX: {hnx_change:+.2f}%")
        
        # VN30
        vn30_current = market_context.get('vn30_current')
        if vn30_current:
            market_lines.append(f"- VN30: {vn30_current:,.2f}")
            vn30_change = market_context.get('vn30_change_pct', 0)
            market_lines.append(f"- Thay đổi VN30: {vn30_change:+.2f}%")
        
        # Volume
        volume = market_context.get('volume')
        if volume:
            market_lines.append(f"- Khối lượng: {volume:,.0f}")
        
        # Liquidity
        liquidity = market_context.get('liquidity')
        if liquidity:
            total_value = liquidity.get('total_value_vnd_billion')
            if total_value:
                market_lines.append(f"- Thanh khoản: {total_value:,.2f} tỷ VND")
            comparison = liquidity.get('comparison_text', '')
            if comparison:
                market_lines.append(f"- Nhận xét TK: {comparison}")
        
        # Fund flow
        fund_flow = market_context.get('fund_flow')
        if fund_flow:
            foreign_net = fund_flow.get('foreign_net_value_vnd_billion')
            if foreign_net is not None:
                market_lines.append(f"- Khối ngoại: {foreign_net:+,.2f} tỷ VND")
                action = fund_flow.get('foreign_action', '')
                if action:
                    action_map = {
                        'strong_sell': 'Bán ròng mạnh',
                        'sell': 'Bán ròng',
                        'neutral': 'Trung lập',
                        'buy': 'Mua ròng',
                        'strong_buy': 'Mua ròng mạnh'
                    }
                    market_lines.append(f"- Hành động KN: {action_map.get(action, action)}")
            
            top_sell = fund_flow.get('top_sell', [])
            if top_sell:
                market_lines.append(f"- KN bán mạnh: {', '.join(top_sell[:5])}")
            top_buy = fund_flow.get('top_buy', [])
            if top_buy:
                market_lines.append(f"- KN mua mạnh: {', '.join(top_buy[:5])}")
        
        # Allocation (Market breadth)
        allocation = market_context.get('allocation')
        if allocation:
            stocks_up = allocation.get('stocks_increase_count', 0)
            stocks_down = allocation.get('stocks_decrease_count', 0)
            if stocks_up or stocks_down:
                market_lines.append(f"- Độ rộng: {stocks_up} tăng / {stocks_down} giảm")
            dominant = allocation.get('dominant_side', '')
            if dominant:
                side_map = {'buy': 'Bên mua', 'sell': 'Bên bán', 'neutral': 'Cân bằng'}
                market_lines.append(f"- Bên chiếm ưu thế: {side_map.get(dominant, dominant)}")
        
        # Valuation
        valuation = market_context.get('valuation')
        if valuation:
            pe = valuation.get('pe')
            pb = valuation.get('pb')
            if pe:
                market_lines.append(f"- P/E thị trường: {pe}")
            if pb:
                market_lines.append(f"- P/B thị trường: {pb}")
        
        # Sector ranking
        sector_ranking = market_context.get('sector_ranking')
        if sector_ranking:
            top_5 = sector_ranking.get('top_5_strongest', [])
            if top_5:
                market_lines.append("- Top 5 ngành mạnh: " + ", ".join(top_5[:5]))
            bottom_5 = sector_ranking.get('top_5_weakest', [])
            if bottom_5:
                market_lines.append("- Top 5 ngành yếu: " + ", ".join(bottom_5[:5]))
        
        # Market health
        market_health = market_context.get('market_health')
        if market_health:
            conclusion = market_health.get('conclusion')
            if conclusion:
                health_map = {'bullish': 'Tích cực', 'neutral': 'Trung lập', 'bearish': 'Tiêu cực'}
                market_lines.append(f"- Sức khỏe TT: {health_map.get(conclusion, conclusion)}")
        
        return "\n".join(market_lines)
    
    def _prepare_attachment_context(self, has_attachments: bool) -> str:
        """
        Chuẩn bị phần hướng dẫn xử lý file đính kèm
        
        Args:
            has_attachments: Có file đính kèm không
            
        Returns:
            String hướng dẫn xử lý đính kèm
        """
        if not has_attachments:
            return ""
        
        return """
=== TÀI LIỆU ĐÍNH KÈM ===
Người dùng đã đính kèm file. Hãy phân tích kết hợp với dữ liệu số:

**1. Nếu là ảnh Chart:**
- Xác định Bối cảnh & Chu kỳ (Wyckoff Context)
- Phân tích Vùng giá trị (Volume Profile): POC, VAH, VAL
- Soi chi tiết VSA (Effort vs Result)
- Xác định mẫu hình & Fibonacci
→ Cross-check với dữ liệu JSON

**2. Nếu là file JSON (Data_Daily.json):**
- rs_data: Relative Strength ngành/cổ phiếu
- roc_data: % thay đổi + độ lan tỏa
- other_data: Liquidity, fund_flow, allocation, valuation
- market_analysis: Ranking, money_flow, health, recommendations
→ Sử dụng để xác định ngành dẫn dắt, dòng tiền, rủi ro định giá
"""
    
    def _get_template_name(self, symbol: str, style: str) -> str:
        """
        Xác định template phù hợp dựa trên symbol và style
        
        Args:
            symbol: Mã cổ phiếu
            style: Phong cách phân tích yêu cầu
            
        Returns:
            Tên file template
        """
        # Tự động chọn market_index cho các chỉ số
        if symbol.upper() in MARKET_INDICES:
            self.logger.info(f"Phát hiện chỉ số {symbol}, sử dụng template market_index")
            return STYLE_TEMPLATES['market_index']
        
        # Sử dụng style được chọn
        template_name = STYLE_TEMPLATES.get(style, STYLE_TEMPLATES['standard'])
        return template_name
    
    def build_analysis_prompt(self,
                             symbol: str,
                             user_query: str,
                             ohlcv_data: str,
                             indicators_data: str,
                             market_context: Optional[Dict] = None,
                             has_attachments: bool = False,
                             style: str = 'standard') -> str:
        """
        Xây dựng prompt phân tích kỹ thuật sử dụng Jinja2 template
        
        Args:
            symbol: Mã cổ phiếu
            user_query: Câu hỏi của người dùng
            ohlcv_data: JSON string dữ liệu OHLCV
            indicators_data: JSON string chỉ báo kỹ thuật
            market_context: Thông tin thị trường chung
            has_attachments: Có file đính kèm không
            style: Phong cách phân tích ('standard', 'smc', 'wyckoff', 'elliott', 'ichimoku', 'quick')
            
        Returns:
            Prompt hoàn chỉnh
        """
        # Xác định template
        template_name = self._get_template_name(symbol, style)
        
        try:
            template = self.env.get_template(template_name)
        except TemplateNotFound:
            self.logger.warning(f"Template {template_name} không tồn tại, fallback về standard.j2")
            template = self.env.get_template('standard.j2')
        
        # Chuẩn bị context data
        context = {
            'symbol': symbol.upper(),
            'user_query': user_query,
            'ohlcv_data': ohlcv_data,
            'indicators_data': indicators_data,
            'market_section': self._prepare_market_context(market_context),
            'attachment_section': self._prepare_attachment_context(has_attachments),
        }
        
        # Render template
        prompt = template.render(**context)
        
        self.logger.info(f"Đã tạo prompt với style={style}, template={template_name}, length={len(prompt)}")
        return prompt
    
    def build_quick_analysis_prompt(self, symbol: str, indicators_data: str) -> str:
        """Prompt phân tích nhanh (sử dụng quick template)"""
        return self.build_analysis_prompt(
            symbol=symbol,
            user_query=f"Phân tích nhanh mã {symbol}",
            ohlcv_data="",
            indicators_data=indicators_data,
            style='quick'
        )
    
    def build_chat_context(self, messages: List[Dict], max_messages: int = 10) -> str:
        """
        Xây dựng context từ lịch sử chat
        
        Args:
            messages: Danh sách tin nhắn trước đó
            max_messages: Số tin nhắn tối đa để đưa vào context
            
        Returns:
            Context string
        """
        recent_messages = messages[-max_messages:]
        
        if not recent_messages:
            return ""
        
        context_parts = ["=== LỊCH SỬ HỘI THOẠI ==="]
        
        for msg in recent_messages:
            role = "Người dùng" if msg['role'] == 'user' else "AI"
            content = msg['content'][:500]
            context_parts.append(f"{role}: {content}")
        
        return "\n".join(context_parts)
    
    def get_available_styles(self) -> List[Dict[str, str]]:
        """
        Lấy danh sách các phong cách phân tích có sẵn
        
        Returns:
            List của dict với 'value' và 'display' keys
        """
        return [
            {'value': 'standard', 'display': 'Standard (Mặc định)'},
            {'value': 'smc', 'display': 'Smart Money Concepts'},
            {'value': 'wyckoff', 'display': 'Wyckoff Analysis'},
            {'value': 'elliott', 'display': 'Elliott Wave'},
            {'value': 'ichimoku', 'display': 'Ichimoku Cloud'},
            {'value': 'quick', 'display': 'Phân tích nhanh'},
        ]


# Singleton instance
_prompt_builder: Optional[PromptBuilder] = None

def get_prompt_builder() -> PromptBuilder:
    """Lấy instance singleton của PromptBuilder"""
    global _prompt_builder
    if _prompt_builder is None:
        _prompt_builder = PromptBuilder()
    return _prompt_builder
