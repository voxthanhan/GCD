#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Schema Module - Định nghĩa cấu trúc dữ liệu với Pydantic
UPGRADED: Chuyển từ dataclasses sang Pydantic cho validation và serialization tự động
"""

from typing import List, Optional, Dict, Any, Literal
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, field_validator, ConfigDict


# =============================================================================
# ENUMS
# =============================================================================

class AnalysisType(str, Enum):
    """Loại phân tích"""
    TECHNICAL = "technical"
    FUNDAMENTAL = "fundamental"
    COMBINED = "combined"


class Sentiment(str, Enum):
    """Đánh giá xu hướng"""
    STRONG_BUY = "MUA MẠNH"
    BUY = "MUA"
    HOLD = "GIỮ"
    SELL = "BÁN"
    STRONG_SELL = "BÁN MẠNH"


class BiasType(str, Enum):
    """Xu hướng phân tích"""
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    CORRECTION = "correction"  # Điều chỉnh/Hồi quy


class StatusType(str, Enum):
    """Trạng thái giao dịch"""
    BUY = "BUY"
    WAIT = "WAIT"
    NO_TRADE = "NO_TRADE"


class SignalStrength(str, Enum):
    """Độ mạnh tín hiệu"""
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"


class PositionSize(str, Enum):
    """Kích thước vị thế"""
    FULL = "full"
    HALF = "half"
    QUARTER = "quarter"
    NONE = "none"


class Timeframe(str, Enum):
    """Khung thời gian giao dịch"""
    INTRADAY = "intraday"
    SWING = "swing"
    POSITION = "position"


# =============================================================================
# BASE CONFIG
# =============================================================================

class BaseSchema(BaseModel):
    """Base model với cấu hình chung"""
    model_config = ConfigDict(
        use_enum_values=True,  # Serialize enum as string value
        populate_by_name=True,  # Allow population by field name
        extra='ignore'  # Ignore extra fields from AI response
    )


# =============================================================================
# INPUT SCHEMAS (Request)
# =============================================================================

class StockData(BaseSchema):
    """Dữ liệu cổ phiếu để gửi cho AI"""
    symbol: str
    current_price: float
    price_change: float
    price_change_pct: float
    volume: float
    ohlcv_json: str  # JSON string của OHLCV data
    indicators_json: str  # JSON string của technical indicators


class AnalysisRequest(BaseSchema):
    """Yêu cầu phân tích gửi cho AI"""
    symbol: str
    user_query: str
    stock_data: Optional[StockData] = None
    market_context: Optional[Dict[str, Any]] = None
    attachments: List[str] = Field(default_factory=list)
    attachment_types: List[str] = Field(default_factory=list)


# =============================================================================
# AI RESPONSE SCHEMAS (Output from AI)
# =============================================================================

class MethodState(BaseSchema):
    """Trạng thái của một phương pháp phân tích cụ thể"""
    method: str = "unknown"
    bias: BiasType = BiasType.NEUTRAL
    status: StatusType = StatusType.WAIT
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    key_signals: List[str] = Field(default_factory=list)
    invalidations: List[str] = Field(default_factory=list)
    phase: Optional[str] = None
    key_levels: List[float] = Field(default_factory=list)
    next_event: Optional[str] = None
    
    @field_validator('confidence', mode='before')
    @classmethod
    def coerce_confidence(cls, v):
        """Đảm bảo confidence là float trong khoảng 0-1"""
        if v is None:
            return 0.5
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 0.5
    
    @field_validator('bias', mode='before')
    @classmethod
    def coerce_bias(cls, v):
        """Coerce bias to valid enum value"""
        if isinstance(v, BiasType):
            return v
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower in ('bullish', 'bull', 'tăng', 'up'):
                return BiasType.BULLISH
            elif v_lower in ('bearish', 'bear', 'giảm', 'down'):
                return BiasType.BEARISH
            elif v_lower in ('correction', 'correct', 'điều chỉnh', 'hồi quy'):
                return BiasType.CORRECTION
        return BiasType.NEUTRAL
    
    @field_validator('status', mode='before')
    @classmethod
    def coerce_status(cls, v):
        """Coerce status to valid enum value"""
        if isinstance(v, StatusType):
            return v
        if isinstance(v, str):
            v_upper = v.upper()
            if v_upper in ('BUY', 'MUA'):
                return StatusType.BUY
            elif v_upper in ('NO_TRADE', 'NOTRADE', 'NO', 'KHÔNG'):
                return StatusType.NO_TRADE
        return StatusType.WAIT

    def to_dict(self) -> Dict[str, Any]:
        """Backward compatibility với code cũ"""
        return self.model_dump()


class VisualAnalysis(BaseSchema):
    """Phân tích từ chart/hình ảnh (Volume Profile, Ichimoku, Patterns)"""
    chart_patterns: List[str] = Field(default_factory=list)
    volume_profile: Dict[str, Any] = Field(default_factory=dict)
    ichimoku_levels: Dict[str, Any] = Field(default_factory=dict)
    key_price_levels: List[Dict[str, Any]] = Field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class TradingScenario(BaseSchema):
    """Kịch bản giao dịch với xác suất và thông số"""
    name: str
    probability: float = Field(default=0.5, ge=0.0, le=1.0)
    trigger: str = ""
    entry_zone: List[float] = Field(default_factory=list)
    targets: List[float] = Field(default_factory=list)
    stop_loss: Optional[float] = None
    risk_reward: Optional[float] = None
    timeframe: Timeframe = Timeframe.SWING
    
    @field_validator('entry_zone', 'targets', mode='before')
    @classmethod
    def coerce_list_fields(cls, v):
        """Convert None to empty list to handle AI returning null"""
        if v is None:
            return []
        if isinstance(v, list):
            return [float(x) for x in v if x is not None]
        return []
    
    @field_validator('probability', mode='before')
    @classmethod
    def coerce_probability(cls, v):
        if v is None:
            return 0.5
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 0.5
    
    @field_validator('timeframe', mode='before')
    @classmethod
    def coerce_timeframe(cls, v):
        if isinstance(v, Timeframe):
            return v
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower in ('intraday', 'day', 'ngày'):
                return Timeframe.INTRADAY
            elif v_lower in ('position', 'dài hạn', 'long'):
                return Timeframe.POSITION
        return Timeframe.SWING

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class ConfluenceResult(BaseSchema):
    """Kết quả hợp lưu (Decision Layer) - Enhanced"""
    total_score: float = Field(default=0, ge=0, le=100)
    final_status: StatusType = StatusType.WAIT
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rules_triggered: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    dominant_bias: BiasType = BiasType.NEUTRAL
    signal_strength: SignalStrength = SignalStrength.MODERATE
    market_alignment: bool = True
    position_size: PositionSize = PositionSize.HALF
    
    @field_validator('total_score', mode='before')
    @classmethod
    def coerce_score(cls, v):
        if v is None:
            return 0
        try:
            val = float(v)
            return max(0, min(100, val))
        except (ValueError, TypeError):
            return 0
    
    @field_validator('confidence', mode='before')
    @classmethod
    def coerce_confidence(cls, v):
        if v is None:
            return 0.5
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 0.5
    
    @field_validator('final_status', mode='before')
    @classmethod
    def coerce_status(cls, v):
        if isinstance(v, StatusType):
            return v
        if isinstance(v, str):
            v_upper = v.upper()
            if v_upper in ('BUY', 'MUA'):
                return StatusType.BUY
            elif v_upper in ('NO_TRADE', 'NOTRADE'):
                return StatusType.NO_TRADE
        return StatusType.WAIT
    
    @field_validator('signal_strength', mode='before')
    @classmethod
    def coerce_signal_strength(cls, v):
        if isinstance(v, SignalStrength):
            return v
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower in ('strong', 'mạnh', 'cao'):
                return SignalStrength.STRONG
            elif v_lower in ('weak', 'yếu', 'thấp'):
                return SignalStrength.WEAK
        return SignalStrength.MODERATE
    
    @field_validator('position_size', mode='before')
    @classmethod
    def coerce_position_size(cls, v):
        if isinstance(v, PositionSize):
            return v
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower in ('full', 'đầy đủ', '100%'):
                return PositionSize.FULL
            elif v_lower in ('quarter', '25%', 'một phần tư'):
                return PositionSize.QUARTER
            elif v_lower in ('none', 'không', '0%'):
                return PositionSize.NONE
        return PositionSize.HALF

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class DecisionLayerResponse(BaseSchema):
    """Top-level model cho toàn bộ JSON response từ AI
    
    Dùng để parse một lần toàn bộ response thay vì parse từng phần
    """
    symbol: str = ""
    analysis_date: Optional[str] = None
    analysis_type: str = "technical"
    sentiment: Optional[str] = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    recommendation: Optional[str] = None
    
    # Decision Layer components
    method_states: List[MethodState] = Field(default_factory=list)
    trading_scenarios: List[TradingScenario] = Field(default_factory=list)
    confluence: Optional[ConfluenceResult] = None
    visual_analysis: Optional[VisualAnalysis] = None
    
    # Trading params
    entry_price: Optional[float] = None
    target_price: Optional[float] = None
    stop_loss: Optional[float] = None
    
    # Insights
    key_insights: List[str] = Field(default_factory=list)
    risk_factors: List[str] = Field(default_factory=list)


# =============================================================================
# ANALYSIS RESULT (Full result with metadata)
# =============================================================================

class AnalysisResult(BaseSchema):
    """Kết quả phân tích từ AI - Full model"""
    symbol: str
    analysis_type: AnalysisType = AnalysisType.TECHNICAL
    sentiment: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    detailed_analysis: str = ""
    key_insights: List[str] = Field(default_factory=list)
    risk_factors: List[str] = Field(default_factory=list)
    recommendation: str = ""
    entry_price: Optional[float] = None
    target_price: Optional[float] = None
    stop_loss: Optional[float] = None
    method_states: List[MethodState] = Field(default_factory=list)
    confluence: Optional[ConfluenceResult] = None
    trading_scenarios: List[TradingScenario] = Field(default_factory=list)
    visual_analysis: Optional[VisualAnalysis] = None
    timestamp: datetime = Field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi thành dictionary (backward compatibility)"""
        data = self.model_dump()
        # Convert datetime to ISO string
        if self.timestamp:
            data['timestamp'] = self.timestamp.isoformat()
        return data


# =============================================================================
# CHAT SCHEMAS
# =============================================================================

class ChatMessage(BaseSchema):
    """Tin nhắn trong cuộc hội thoại"""
    role: Literal["user", "ai"]
    content: str
    attachments: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.now)


class ChatSession(BaseSchema):
    """Phiên hội thoại"""
    id: int
    symbol: str
    title: str
    messages: List[ChatMessage] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def parse_decision_layer(json_data: Dict[str, Any]) -> DecisionLayerResponse:
    """
    Parse JSON data từ AI response thành DecisionLayerResponse
    
    Args:
        json_data: Dict từ AI response (đã extract JSON block)
        
    Returns:
        DecisionLayerResponse với validation tự động
        
    Example:
        >>> data = {"symbol": "FPT", "method_states": [...], ...}
        >>> result = parse_decision_layer(data)
        >>> result.method_states[0].status  # StatusType.BUY
    """
    return DecisionLayerResponse.model_validate(json_data)


def parse_method_states(method_list: List[Dict]) -> List[MethodState]:
    """Parse danh sách method states từ raw dicts"""
    return [MethodState.model_validate(m) for m in method_list]


def parse_confluence(conf_dict: Dict) -> ConfluenceResult:
    """Parse confluence result từ raw dict"""
    return ConfluenceResult.model_validate(conf_dict)


def parse_trading_scenarios(scenario_list: List[Dict]) -> List[TradingScenario]:
    """Parse danh sách trading scenarios từ raw dicts"""
    return [TradingScenario.model_validate(s) for s in scenario_list]
