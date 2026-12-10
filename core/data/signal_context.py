#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Signal Context & Audit Trail Data Models (v5.5)

Provides shared data classes for the Signal Classifier pipeline:
- AuditEntry: Records each pipeline stage's logit modification
- SignalContext: Carries all state through the pipeline stages

These models enable institutional-grade signal explainability by tracking
exactly which stages modified logits and by how much.

v5.5: Extended with output fields so pipeline stages populate results
directly on the context object (signal, strength, confidence, etc.)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any


@dataclass
class AuditEntry:
    """
    Bản ghi kiểm chứng cho mỗi bước trong pipeline xử lý tín hiệu.
    
    Mỗi stage ghi lại những thay đổi đã áp dụng lên logits,
    lý do, và metadata bổ sung để hỗ trợ debug/compliance.
    
    Attributes:
        stage_name: Tên giai đoạn (e.g. "StageAdjust", "Hysteresis")
        logit_delta: Tuple (Δ_bull, Δ_neut, Δ_bear) — thay đổi logit
        reason: Mô tả ngắn gọn lý do điều chỉnh
        metadata: Dữ liệu bổ sung tùy chọn (e.g. reversal_pressure value)
    """
    stage_name: str
    logit_delta: Tuple[float, float, float]
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SignalContext:
    """
    Ngữ cảnh mang dữ liệu xuyên suốt pipeline xử lý tín hiệu.
    
    Thay thế việc truyền nhiều tham số rời rạc giữa các phương thức.
    Mỗi stage đọc và ghi lên context này.
    
    v5.5: Thêm output fields (signal, strength, confidence, etc.)
    để pipeline stages ghi kết quả trực tiếp lên context.
    
    Attributes:
        scores: Dict điểm số đã sanitize {factor_name: 0-100}
        logit_bull/neut/bear: Logits 3 lớp (biến đổi qua từng stage)
        p_bull/neut/bear: Xác suất sau softmax
        effective_temp: Nhiệt độ hiệu dụng cho softmax
        effective_weights: Trọng số hiệu dụng (None = dùng mặc định)
        stage: Weinstein stage (0-4)
        stage_confirmed: Stage đã xác nhận hay chưa
        indicators: Dict chỉ báo kỹ thuật (RSI, ADX, MSB, etc.)
        trend_score ... volatility_score: Điểm số cụ thể cho context rules
        previous_signal: Tín hiệu trước đó cho hysteresis
        signal_age: Số phiên giữ nguyên tín hiệu
        flip_count_5bar: Số lần đổi chiều trong 5 phiên
        penalty_reward_delta: Thay đổi từ PR Engine
        total_score: Điểm tổng hợp từ screener (0-100) cho Base_Bias (v9.0)
        factor_agreement: Mức đồng thuận yếu tố (0-1)
        stage_adjusted: Đã áp dụng điều chỉnh Stage hay chưa
        signal: Tín hiệu đầu ra (populated by _stage_derive_signal)
        signal_strength: Mức mạnh/yếu (STRONG/MODERATE/WEAK)
        raw_confidence: Prob gap metric gốc
        calibrated_confidence_value: Confidence đa chiều (v5.0)
        top_contributors: Top 3 yếu tố đóng góp
        logit_breakdown: Logit cuối cùng cho explainability
        audit_trail: Danh sách AuditEntry theo thứ tự pipeline
    """
    # Input scores (sanitized)
    scores: Dict[str, float]
    
    # Logits — modified by each stage
    logit_bull: float = 0.0
    logit_neut: float = 0.0
    logit_bear: float = 0.0
    
    # Probabilities (populated after softmax)
    p_bull: float = 0.0
    p_neut: float = 0.0
    p_bear: float = 0.0
    
    # Temperature & weights (may be modified by adaptive stages)
    effective_temp: float = 12.0
    effective_weights: Optional[Dict] = None
    
    # Market context
    stage: int = 0
    stage_confirmed: bool = False
    stage_confirmation_days: int = 0  # v11.0: Days since stage transition (for graduated gravity)
    indicators: Optional[Dict] = None
    
    # Factor scores for context rules
    trend_score: float = 50.0
    momentum_decay_score: float = 50.0
    volume_score: float = 50.0
    candlestick_score: float = 50.0
    volatility_score: float = 50.0
    
    # Hysteresis state
    previous_signal: str = ''
    signal_age: int = 0
    flip_count_5bar: int = 0
    
    # PR delta
    penalty_reward_delta: float = 0.0
    
    # v9.0: Structural Anchor — total_score as Base_Bias input
    total_score: float = 50.0
    
    # Computed intermediates
    factor_agreement: float = 1.0
    stage_adjusted: bool = False
    
    # v5.5: Output fields (populated by pipeline stages)
    signal: str = ''
    signal_strength: str = 'WEAK'
    raw_confidence: float = 0.0
    calibrated_confidence_value: float = 0.0
    top_contributors: List[str] = field(default_factory=list)
    logit_breakdown: Dict[str, float] = field(default_factory=dict)
    
    # Audit trail
    audit_trail: List[AuditEntry] = field(default_factory=list)
    
    def record(
        self,
        stage_name: str,
        delta_bull: float,
        delta_neut: float,
        delta_bear: float,
        reason: str,
        **metadata: Any,
    ) -> None:
        """
        Ghi lại thay đổi logit và thêm AuditEntry vào trail.
        
        Chỉ ghi nếu ít nhất một delta != 0 (tránh noise).
        
        Args:
            stage_name: Tên giai đoạn
            delta_bull/neut/bear: Thay đổi đã áp dụng
            reason: Lý do ngắn gọn
            **metadata: Key-value bổ sung
        """
        if abs(delta_bull) > 1e-9 or abs(delta_neut) > 1e-9 or abs(delta_bear) > 1e-9:
            self.audit_trail.append(AuditEntry(
                stage_name=stage_name,
                logit_delta=(
                    round(delta_bull, 6),
                    round(delta_neut, 6),
                    round(delta_bear, 6),
                ),
                reason=reason,
                metadata=dict(metadata) if metadata else {},
            ))
