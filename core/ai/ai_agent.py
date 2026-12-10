#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemini AI Agent Module - Tích hợp Gemini AI với Google Search, Thinking, Media
Dựa trên google-genai SDK mới nhất
"""

import os
import time
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

from google import genai
from google.genai import types

from utils.logger import LoggerMixin, log_performance


class GeminiAgent(LoggerMixin):
    """
    Agent tích hợp Gemini AI
    
    Features:
    - Google Search tool (tin tức thị trường)
    - Media Resolution HIGH (phân tích ảnh chart)
    - Thinking mode (suy luận sâu)
    - Hỗ trợ file đính kèm: ảnh (PNG, JPG) và JSON
    """
    
    def __init__(self):
        """Khởi tạo Gemini client"""
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY không được cấu hình trong .env")
        
        # Khởi tạo client
        self.client = genai.Client(api_key=api_key)
        
        # Model configuration
        self.model_name = os.getenv('AI_MODEL', 'gemini-2.5-flash')
        self.thinking_budget = int(os.getenv('AI_THINKING_BUDGET', 8192))
        self.request_timeout = int(os.getenv('AI_REQUEST_TIMEOUT', 120))
        self.max_requests_per_minute = int(os.getenv('MAX_AI_REQUESTS_PER_MINUTE', 10))
        
        # Generation parameters từ .env
        self.temperature = float(os.getenv('AI_TEMPERATURE', 0.2))
        self.top_p = float(os.getenv('AI_TOP_P', 0.9))
        self.top_k = int(os.getenv('AI_TOP_K', 40))
        self.max_output_tokens = int(os.getenv('AI_MAX_OUTPUT_TOKENS', 65536))
        self.use_google_search = os.getenv('USE_GOOGLE_SEARCH', 'True').lower() == 'true'
        self.use_thinking_mode = os.getenv('USE_THINKING_MODE', 'True').lower() == 'true'
        
        # Rate limiting
        self.last_request_time = 0
        
        # Tools configuration - Google Search
        self.tools = [
            types.Tool(google_search=types.GoogleSearch()),
        ]
        
        self.logger.info(f"GeminiAgent đã khởi tạo với model: {self.model_name}")
    
    def _rate_limit(self):
        """Áp dụng rate limiting"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        min_interval = 60.0 / self.max_requests_per_minute
        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    @log_performance
    def analyze(self, 
               prompt: str, 
               attachments: Optional[List[str]] = None,
               attachment_types: Optional[List[str]] = None,
               use_search: Optional[bool] = None,
               use_thinking: Optional[bool] = None) -> Optional[str]:
        """
        Gửi request phân tích đến Gemini
        
        Args:
            prompt: Prompt text
            attachments: Danh sách đường dẫn file đính kèm
            attachment_types: Loại file tương ứng ('image', 'json')
            use_search: Sử dụng Google Search tool (None = dùng cài đặt từ .env)
            use_thinking: Sử dụng thinking mode (None = dùng cài đặt từ .env)
            
        Returns:
            Response text từ AI
        """
        try:
            self._rate_limit()
            
            # Sử dụng giá trị từ .env nếu không được truyền vào
            if use_search is None:
                use_search = self.use_google_search
            if use_thinking is None:
                use_thinking = self.use_thinking_mode
            
            # Build content parts
            content_parts = []
            
            # Xử lý attachments
            if attachments:
                for i, file_path in enumerate(attachments):
                    file_type = attachment_types[i] if attachment_types and i < len(attachment_types) else 'image'
                    part = self._process_attachment(file_path, file_type)
                    if part:
                        content_parts.append(part)
            
            # Thêm prompt text
            content_parts.append(types.Part.from_text(text=prompt))
            
            # Build content
            contents = [
                types.Content(
                    role="user",
                    parts=content_parts,
                ),
            ]
            
            # Generate config - sử dụng thông số từ .env
            config_params = {
                'temperature': self.temperature,
                'top_p': self.top_p,
                'top_k': self.top_k,
                'max_output_tokens': self.max_output_tokens,
                'media_resolution': "MEDIA_RESOLUTION_HIGH",
            }
            
            if use_search:
                config_params['tools'] = self.tools
            
            if use_thinking:
                config_params['thinking_config'] = types.ThinkingConfig(
                    thinking_budget=self.thinking_budget
                )
            
            generate_config = types.GenerateContentConfig(**config_params)
            
            # Streaming response
            self.logger.info("Đang gửi request đến Gemini...")
            response_text = ""
            
            for chunk in self.client.models.generate_content_stream(
                model=self.model_name,
                contents=contents,
                config=generate_config,
            ):
                if chunk.text:
                    response_text += chunk.text
            
            if response_text:
                self.logger.info(f"Nhận response: {len(response_text)} ký tự")
                return response_text
            else:
                self.logger.warning("Response rỗng từ Gemini")
                return None
                
        except Exception as e:
            self.logger.error(f"Lỗi Gemini API: {str(e)}")
            return None
    
    def _process_attachment(self, file_path: str, file_type: str) -> Optional[types.Part]:
        """
        Xử lý file đính kèm
        
        Args:
            file_path: Đường dẫn file
            file_type: Loại file ('image' hoặc 'json')
            
        Returns:
            Part object để gửi cho Gemini
        """
        try:
            path = Path(file_path)
            if not path.exists() or not path.is_file():
                self.logger.warning(f"File không tồn tại: {file_path}")
                return None
            
            if file_type == 'image':
                # Đọc ảnh và gửi dạng bytes
                with open(file_path, 'rb') as f:
                    image_data = f.read()
                
                # Xác định MIME type
                suffix = path.suffix.lower()
                mime_types = {
                    '.jpg': 'image/jpeg',
                    '.jpeg': 'image/jpeg',
                    '.png': 'image/png',
                    '.gif': 'image/gif',
                    '.webp': 'image/webp',
                }
                mime_type = mime_types.get(suffix, 'image/jpeg')
                
                self.logger.debug(f"Đính kèm ảnh: {path.name} ({mime_type})")
                return types.Part.from_bytes(data=image_data, mime_type=mime_type)
            
            elif file_type == 'json':
                # Đọc JSON và chuyển thành text
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Thêm context cho JSON
                json_text = f"\n=== DỮ LIỆU JSON ({path.name}) ===\n{content}\n"
                
                self.logger.debug(f"Đính kèm JSON: {path.name} ({len(content)} chars)")
                return types.Part.from_text(text=json_text)
            
            else:
                self.logger.warning(f"Loại file không hỗ trợ: {file_type}")
                return None
                
        except Exception as e:
            self.logger.error(f"Lỗi xử lý file {file_path}: {e}")
            return None
    
    def extract_json_from_response(self, response: str) -> Optional[Dict]:
        """Trích xuất JSON từ response của AI"""
        try:
            # Tìm JSON block trong response
            text = response.strip()
            
            # Xử lý markdown code block
            if '```json' in text:
                start = text.find('```json') + 7
                end = text.find('```', start)
                if end > start:
                    text = text[start:end].strip()
            elif '```' in text:
                start = text.find('```') + 3
                end = text.find('```', start)
                if end > start:
                    text = text[start:end].strip()
            
            # Tìm JSON object
            if '{' in text:
                start = text.find('{')
                depth = 0
                end = start
                
                for i, char in enumerate(text[start:], start):
                    if char == '{':
                        depth += 1
                    elif char == '}':
                        depth -= 1
                        if depth == 0:
                            end = i + 1
                            break
                
                if end > start:
                    return json.loads(text[start:end])
            
            return json.loads(text)
            
        except json.JSONDecodeError:
            return None
        except Exception:
            return None


# Singleton instance
_gemini_agent: Optional[GeminiAgent] = None

def get_gemini_agent() -> GeminiAgent:
    """Lấy instance singleton của GeminiAgent"""
    global _gemini_agent
    if _gemini_agent is None:
        _gemini_agent = GeminiAgent()
    return _gemini_agent
