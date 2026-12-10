#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis Service Module - Điều phối pipeline phân tích
NHẠC TRƯỞNG (Orchestrator) - Chỉ gọi, không chứa logic chi tiết
"""

import os
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
import json

from utils.logger import LoggerMixin, log_performance
from core.data.data_fetcher import get_data_fetcher
from core.data.indicators import get_indicators
from core.ai.ai_agent import get_gemini_agent
from core.ai.prompt_builder import get_prompt_builder
from core.ai.schema import (
    AnalysisRequest, AnalysisResult, AnalysisType, 
    MethodState, ConfluenceResult, TradingScenario, VisualAnalysis,
    DecisionLayerResponse, parse_decision_layer
)


class AnalysisService(LoggerMixin):
    """
    Service điều phối toàn bộ pipeline phân tích
    
    Workflow:
    1. Nhận yêu cầu từ UI (mã cổ phiếu, câu hỏi, file đính kèm)
    2. Gọi DataFetcher lấy dữ liệu OHLCV
    3. Gọi Indicators tính toán chỉ báo
    4. Xây dựng prompt với PromptBuilder
    5. Gọi GeminiAgent để phân tích
    6. Trả kết quả về UI
    """
    
    def __init__(self):
        self.data_fetcher = get_data_fetcher()
        self.indicators = get_indicators()
        self.gemini_agent = get_gemini_agent()
        self.prompt_builder = get_prompt_builder()
        
        # Cấu hình từ .env
        self.default_days_back = int(os.getenv('DATA_FETCH_DAYS_BACK', 365))
        self.ohlcv_records_to_ai = int(os.getenv('OHLCV_RECORDS_TO_AI', 100))
        
        self.logger.info("AnalysisService đã khởi tạo")
    
    def _parse_decision_layer(self, ai_response: str) -> Dict[str, Any]:
        """
        Trích xuất Decision Layer từ response của AI sử dụng Pydantic
        
        Args:
            ai_response: Response text từ AI (chứa Markdown + JSON)
            
        Returns:
            Dict chứa method_states, confluence, visual_analysis, trading_scenarios
        """
        result = {
            'method_states': [],
            'confluence': None,
            'visual_analysis': None,
            'trading_scenarios': [],
            'structured_data': None
        }
        
        try:
            # Sử dụng extract_json_from_response từ GeminiAgent
            json_data = self.gemini_agent.extract_json_from_response(ai_response)
            
            if not json_data:
                self.logger.warning("Không tìm thấy JSON block trong response")
                return result
            
            result['structured_data'] = json_data
            
            # Parse toàn bộ response với Pydantic - validation tự động
            try:
                decision = parse_decision_layer(json_data)
                
                # Extract parsed components
                result['method_states'] = list(decision.method_states)
                result['confluence'] = decision.confluence
                result['visual_analysis'] = decision.visual_analysis
                result['trading_scenarios'] = list(decision.trading_scenarios)
                
                self.logger.info(
                    f"Parsed Decision Layer (Pydantic): "
                    f"{len(result['method_states'])} methods, "
                    f"{len(result['trading_scenarios'])} scenarios, "
                    f"confluence={'có' if result['confluence'] else 'không'}"
                )
                
            except Exception as e:
                # Fallback: parse từng phần nếu full parse lỗi
                self.logger.warning(f"Full parse failed, trying partial: {e}")
                
                # Parse method_states
                if 'method_states' in json_data and isinstance(json_data['method_states'], list):
                    for ms in json_data['method_states']:
                        try:
                            result['method_states'].append(MethodState.model_validate(ms))
                        except Exception as me:
                            self.logger.warning(f"Lỗi parse MethodState: {me}")
                
                # Parse confluence
                if 'confluence' in json_data and isinstance(json_data['confluence'], dict):
                    try:
                        result['confluence'] = ConfluenceResult.model_validate(json_data['confluence'])
                    except Exception as ce:
                        self.logger.warning(f"Lỗi parse ConfluenceResult: {ce}")
                
                # Parse trading_scenarios
                if 'trading_scenarios' in json_data and isinstance(json_data['trading_scenarios'], list):
                    for ts in json_data['trading_scenarios']:
                        try:
                            result['trading_scenarios'].append(TradingScenario.model_validate(ts))
                        except Exception as te:
                            self.logger.warning(f"Lỗi parse TradingScenario: {te}")
                
                # Parse visual_analysis
                if 'visual_analysis' in json_data and isinstance(json_data['visual_analysis'], dict):
                    try:
                        result['visual_analysis'] = VisualAnalysis.model_validate(json_data['visual_analysis'])
                    except Exception as ve:
                        self.logger.warning(f"Lỗi parse VisualAnalysis: {ve}")
            
        except Exception as e:
            self.logger.error(f"Lỗi parse Decision Layer: {e}")
        
        return result
    
    @log_performance
    def analyze_stock(self, 
                     symbol: str,
                     user_query: str,
                     attachments: Optional[List[str]] = None,
                     attachment_types: Optional[List[str]] = None,
                     days_back: Optional[int] = None,
                     style: str = 'standard') -> Optional[Dict[str, Any]]:
        """
        Phân tích cổ phiếu hoàn chỉnh
        
        Args:
            symbol: Mã cổ phiếu
            user_query: Câu hỏi của người dùng
            attachments: Danh sách file đính kèm
            attachment_types: Loại file ('image', 'json')
            days_back: Số ngày dữ liệu lịch sử (None = dùng từ .env)
            style: Phong cách phân tích ('standard', 'smc', 'wyckoff', 'elliott', 'ichimoku', 'quick')
            
        Returns:
            Dict chứa kết quả phân tích
        """
        try:
            symbol = symbol.upper().strip()
            self.logger.info(f"Bắt đầu phân tích {symbol}")
            
            # Sử dụng giá trị từ .env nếu không được truyền vào
            if days_back is None:
                days_back = self.default_days_back
            
            # ===== BƯỚC 1: Lấy dữ liệu OHLCV =====
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
            
            price_data = self.data_fetcher.get_stock_data(symbol, start_date, end_date)
            
            if price_data is None or price_data.empty:
                return {
                    'success': False,
                    'error': f"Không thể lấy dữ liệu cho mã {symbol}",
                    'symbol': symbol
                }
            
            # ===== BƯỚC 2: Tính toán chỉ báo kỹ thuật =====
            technical_indicators = self.indicators.calculate_all_indicators(price_data)
            
            # ===== BƯỚC 3: Lấy thông tin thị trường =====
            market_context = self.data_fetcher.get_market_overview()
            
            # ===== BƯỚC 4: Chuẩn bị dữ liệu cho AI =====
            # OHLCV data - lấy N phiên gần nhất (từ .env)
            recent_data = price_data.tail(self.ohlcv_records_to_ai)
            ohlcv_df = recent_data.reset_index()
            ohlcv_df['Date'] = ohlcv_df['Date'].dt.strftime('%Y-%m-%d')
            ohlcv_json = ohlcv_df.to_json(orient='records', force_ascii=False)
            
            # Indicators JSON
            indicators_json = self.indicators.indicators_to_json(technical_indicators)
            
            # ===== BƯỚC 5: Xây dựng prompt =====
            self.logger.info(f"Sử dụng style phân tích: {style}")
            prompt = self.prompt_builder.build_analysis_prompt(
                symbol=symbol,
                user_query=user_query,
                ohlcv_data=ohlcv_json,
                indicators_data=indicators_json,
                market_context=market_context,
                has_attachments=bool(attachments),
                style=style
            )
            
            # ===== BƯỚC 6: Gọi Gemini AI =====
            ai_response = self.gemini_agent.analyze(
                prompt=prompt,
                attachments=attachments,
                attachment_types=attachment_types,
                use_search=True,
                use_thinking=True
            )
            
            if not ai_response:
                return {
                    'success': False,
                    'error': "Không nhận được phản hồi từ AI",
                    'symbol': symbol
                }
            
            # ===== BƯỚC 7: Parse Decision Layer =====
            decision_layer = self._parse_decision_layer(ai_response)
            
            # ===== BƯỚC 8: Trả kết quả =====
            current_price = price_data['Close'].iloc[-1]
            price_change = price_data['Close'].iloc[-1] - price_data['Close'].iloc[-2]
            price_change_pct = (price_change / price_data['Close'].iloc[-2]) * 100
            
            return {
                'success': True,
                'symbol': symbol,
                'current_price': float(current_price),
                'price_change': float(price_change),
                'price_change_pct': float(price_change_pct),
                'analysis': ai_response,
                'indicators': technical_indicators,
                'trend': technical_indicators.get('trend', 'N/A'),
                'momentum': technical_indicators.get('momentum', 'N/A'),
                # Decision Layer fields
                'method_states': [m.model_dump() if hasattr(m, 'model_dump') else m.to_dict() if hasattr(m, 'to_dict') else m for m in decision_layer['method_states']],
                'confluence': decision_layer['confluence'].model_dump() if decision_layer['confluence'] and hasattr(decision_layer['confluence'], 'model_dump') else (decision_layer['confluence'].to_dict() if decision_layer['confluence'] and hasattr(decision_layer['confluence'], 'to_dict') else decision_layer['confluence']),
                'structured_data': decision_layer['structured_data'],
                # Trading scenarios & visual analysis (NEW) - convert Pydantic to dict
                'trading_scenarios': [ts.model_dump() if hasattr(ts, 'model_dump') else ts for ts in decision_layer['trading_scenarios']],
                'visual_analysis': decision_layer['visual_analysis'].model_dump() if decision_layer['visual_analysis'] and hasattr(decision_layer['visual_analysis'], 'model_dump') else decision_layer['visual_analysis'],
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Lỗi phân tích {symbol}: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'symbol': symbol
            }
    
    def get_quick_info(self, symbol: str) -> Optional[Dict]:
        """Lấy thông tin nhanh về cổ phiếu"""
        return self.data_fetcher.get_stock_info(symbol)
    
    def get_market_overview(self) -> Optional[Dict]:
        """Lấy tổng quan thị trường"""
        return self.data_fetcher.get_market_overview()


# Singleton instance
_analysis_service: Optional[AnalysisService] = None

def get_analysis_service() -> AnalysisService:
    """Lấy instance singleton của AnalysisService"""
    global _analysis_service
    if _analysis_service is None:
        _analysis_service = AnalysisService()
    return _analysis_service
