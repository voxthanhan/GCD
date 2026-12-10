#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Market Radar Calculator - Tính toán thống kê thị trường cho Radar Tab

Tách biệt logic tính toán khỏi db_manager để:
- Separation of concerns
- Dễ unit test
- db_manager chỉ lo query, file này lo business logic
"""

import math
import yaml
from pathlib import Path
from datetime import datetime
from bisect import bisect_left
from functools import cached_property
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class MarketBreadthStats:
    """Thống kê breadth thị trường"""
    scan_date: str
    total_stocks: int
    signal_distribution: Dict[str, int]
    bullish_pct: float
    bearish_pct: float
    neutral_pct: float
    avg_score: float
    avg_rs_ibd: float
    rs_leaders_count: int   # RS >= 80
    rs_laggards_count: int  # RS <= 20
    avg_mansfield: float
    momentum_positive_pct: float  # % mã có momentum_score > 50


@dataclass
class MarketTrendAssessment:
    """Đánh giá xu hướng thị trường"""
    market_state: str  # STRONG_BULLISH, BULLISH, NEUTRAL, BEARISH, STRONG_BEARISH
    confidence: int    # 0-100
    signal_score: float
    rs_score: float
    sector_score: float
    combined_score: float  # Full-precision combined score — SINGLE SOURCE OF TRUTH
    description: str


@dataclass
class SectorRotation:
    """Thông tin rotation ngành"""
    sector: str
    status: str  # EMERGING, STABLE, FADING
    current_mf: float
    avg_mf_5d: float
    change: float  # current - avg


@dataclass
class TechnicalHealthStats:
    """Thống kê sức khỏe kỹ thuật thị trường"""
    total_stocks: int
    overbought_count: int      # RSI > 70
    oversold_count: int        # RSI < 30
    neutral_rsi_count: int     # 30 <= RSI <= 70
    mfi_positive_count: int    # MFI > 50
    mfi_positive_pct: float    # % mã có MFI > 50
    trending_count: int        # ADX > 25
    trending_pct: float        # % mã có ADX > 25
    sideway_count: int         # ADX <= 25
    volume_surge_count: int    # volume_ratio > 1.5
    volume_surge_pct: float    # % mã có volume đột biến
    avg_clv: float             # CLV trung bình (-1 to +1)


@dataclass
class MarketStructureStats:
    """Thống kê Market Structure"""
    total_stocks: int
    bullish_bias_count: int
    bearish_bias_count: int
    neutral_bias_count: int
    bullish_bias_pct: float
    bearish_bias_pct: float
    demand_zone_count: int     # Mã ở DEMAND zone
    supply_zone_count: int     # Mã ở SUPPLY zone
    neutral_zone_count: int
    bullish_msb_count: int     # MSB BULLISH
    bearish_msb_count: int     # MSB BEARISH
    extended_up_count: int     # z_score > 2
    extended_down_count: int   # z_score < -2


@dataclass
class ActionRecommendation:
    """Khuyến nghị hành động dựa trên phân tích thị trường"""
    action: str           # "AGGRESSIVE_BUY", "BUY", "HOLD", "REDUCE", "SELL", "WAIT"
    traffic_light: str    # "GO", "CAUTION", "STOP"
    position_sizing: str  # "FULL", "HALF", "QUARTER", "NONE"
    confidence: int       # 0-100
    reasons: List[str]    # Danh sách lý do
    warnings: List[str]   # Danh sách cảnh báo


@dataclass
class RiskAssessment:
    """Đánh giá rủi ro thị trường"""
    risk_score: int       # 0-100 (0 = an toàn nhất, 100 = rủi ro cao nhất)
    risk_level: str       # "LOW", "MEDIUM", "HIGH", "VERY_HIGH"
    components: Dict[str, float]  # Chi tiết từng thành phần risk
    warnings: List[str]   # Các cảnh báo cụ thể


@dataclass
class TrendChangeSignal:
    """Tín hiệu thay đổi xu hướng thị trường"""
    direction: str        # "IMPROVING", "DETERIORATING", "STABLE", "REVERSAL_UP", "REVERSAL_DOWN"
    strength: int         # 0-100
    previous_score: float # Score phiên trước
    current_score: float  # Score phiên hiện tại
    change: float         # Mức thay đổi
    description: str


# ============================================================================
# MARKET RADAR v2.0 - Predictive Analytics Dataclasses
# ============================================================================

@dataclass
class MarketVelocity:
    """
    Đo tốc độ và gia tốc thay đổi thị trường
    
    Velocity = Rate of Change (tốc độ thay đổi)
    Acceleration = Change in Velocity (gia tốc - velocity đang tăng hay giảm)
    """
    breadth_velocity: float       # ROC của bullish_pct: (today - 3d_avg) / 3d_avg * 100
    breadth_acceleration: float   # velocity_today - velocity_3d_ago
    momentum_velocity: float      # ROC của momentum_positive_pct
    rs_velocity: float            # ROC của rs_leaders ratio
    combined_velocity: float      # Weighted average của tất cả velocities
    interpretation: str           # 'ACCELERATING', 'DECELERATING', 'STABLE', 'REVERSING'
    description: str


@dataclass
class MarketDivergence:
    """
    Phát hiện phân kỳ price-breadth (leading indicator)
    
    Bearish Divergence: Index tăng nhưng breadth giảm → warning
    Bullish Divergence: Index giảm nhưng breadth tăng → opportunity
    """
    divergence_type: str          # 'BULLISH', 'BEARISH', 'NONE'
    strength: int                 # 0-100
    days_developing: int          # Số phiên phân kỳ đang hình thành
    index_direction: str          # 'UP', 'DOWN', 'FLAT'
    breadth_direction: str        # 'UP', 'DOWN', 'FLAT'
    description: str


@dataclass
class MarketRegime:
    """
    Xác định regime thị trường hiện tại
    
    Regime giúp điều chỉnh strategy:
    - TRENDING_UP: Follow the trend, buy dips
    - TRENDING_DOWN: Stay defensive, avoid longs
    - RANGING: Mean reversion strategies
    - VOLATILE: Reduce position sizes
    """
    regime: str                   # 'TRENDING_UP', 'TRENDING_DOWN', 'RANGING', 'VOLATILE'
    confidence: int               # 0-100
    days_in_regime: int           # Số phiên trong regime này
    regime_strength: float        # 0-100 based on ADX distribution
    volatility_percentile: float  # So với 20 phiên gần nhất
    description: str


@dataclass
class MarketForecast:
    """
    Dự báo xác suất cho các kịch bản (rule-based)
    
    Based on current conditions, estimate probabilities for:
    - Bullish continuation/expansion
    - Bearish reversal/correction  
    - Sideways consolidation
    """
    bullish_probability: float    # 0-1: Xác suất thị trường tăng tiếp
    bearish_probability: float    # 0-1: Xác suất thị trường giảm
    sideways_probability: float   # 0-1: Xác suất sideway
    expected_direction: str       # 'UP', 'DOWN', 'SIDEWAYS'
    confidence: int               # 0-100: Độ tin cậy dự báo
    key_factors: List[str]        # Các yếu tố chính ảnh hưởng dự báo
    description: str


@dataclass
class LeadingIndicators:
    """
    Các chỉ báo dẫn dắt (leading indicators)
    
    Những chỉ số này thường báo trước thị trường:
    - New Highs/Lows ratio
    - Advance/Decline ratio
    - Volume confirmation
    """
    new_highs_count: int          # Số mã tạo new 20d high
    new_lows_count: int           # Số mã tạo new 20d low  
    net_new_highs: int            # new_highs - new_lows
    new_highs_ratio: float        # new_highs / total * 100
    advance_decline_ratio: float  # advancing / declining
    volume_confirmation: bool     # True nếu volume xác nhận trend
    interpretation: str           # 'BULLISH', 'BEARISH', 'NEUTRAL'


@dataclass
class RotationPhase:
    """
    Xác định phase rotation theo economic cycle
    
    Economic Cycle Phases:
    - EARLY_RECOVERY: Coming out of recession, cyclical sectors lead
    - MID_CYCLE: Economy growing, broad participation
    - LATE_CYCLE: Peak growth, defensive sectors start leading
    - RECESSION: Contraction, utilities/staples outperform
    """
    phase: str                    # 'EARLY_RECOVERY', 'MID_CYCLE', 'LATE_CYCLE', 'RECESSION', 'UNKNOWN'
    leading_sectors: List[str]    # Ngành đang dẫn dắt
    lagging_sectors: List[str]    # Ngành đang tụt lại
    confidence: int               # 0-100
    description: str


@dataclass
class SmartInsightReport:
    """
    Báo cáo nhận định thị trường có cấu trúc.

    Thay thế List[str] bullet-point cũ bằng narrative intelligence:
    - headline: nhận định tổng quan 1 câu
    - market_narrative: phân tích tổng hợp cross-reference các tín hiệu
    - context_bullets: bối cảnh (regime, velocity, forecast)
    - notable_points: điểm đáng chú ý (cross-referenced)
    - advisory: tư vấn hành động cụ thể
    - warnings: cảnh báo quan trọng
    - confidence_note: ghi chú về độ tin cậy
    """
    headline: str
    market_narrative: str
    context_bullets: List[str]
    notable_points: List[str]
    advisory: str
    warnings: List[str]
    confidence_note: str


class MarketRadarCalculator:
    """
    Calculator cho các chỉ số Radar Market
    
    Sử dụng dữ liệu thô từ db_manager và tính toán các insights
    """
    
    @cached_property
    def _sector_classification(self) -> Dict[str, List[str]]:
        """Load sector classification từ config/watchlists.yaml (cached)"""
        config_path = Path(__file__).parent.parent / "config" / "watchlists.yaml"
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
            import logging
            logging.getLogger(__name__).info(f"Loaded YAML config from: {config_path}")
        return config.get('sector_classification', {})
    
    def get_market_breadth_stats(self, screener_data: List[Dict], scan_date: str = "") -> MarketBreadthStats:
        """
        Tính các chỉ số breadth thị trường từ screener data
        
        Args:
            screener_data: List of dicts từ get_latest_screener_results()
            scan_date: Ngày quét
            
        Returns:
            MarketBreadthStats object
        """
        if not screener_data:
            return MarketBreadthStats(
                scan_date=scan_date,
                total_stocks=0,
                signal_distribution={},
                bullish_pct=0, bearish_pct=0, neutral_pct=0,
                avg_score=0, avg_rs_ibd=50,
                rs_leaders_count=0, rs_laggards_count=0,
                avg_mansfield=0, momentum_positive_pct=0
            )
        
        total = len(screener_data)
        
        # Signal distribution
        signal_dist = {}
        for item in screener_data:
            signal = item.get('signal', 'N/A') or 'N/A'
            signal_dist[signal] = signal_dist.get(signal, 0) + 1
        
        # Bullish = MUA MẠNH + MUA, Bearish = BÁN + BÁN MẠNH
        bullish_count = signal_dist.get('MUA MẠNH', 0) + signal_dist.get('MUA', 0)
        bearish_count = signal_dist.get('BÁN', 0) + signal_dist.get('BÁN MẠNH', 0)
        neutral_count = total - bullish_count - bearish_count
        
        bullish_pct = (bullish_count / total * 100) if total > 0 else 0
        bearish_pct = (bearish_count / total * 100) if total > 0 else 0
        neutral_pct = (neutral_count / total * 100) if total > 0 else 0
        
        # Average scores — filter None to avoid deflating average
        scores = [item['total_score'] for item in screener_data if item.get('total_score') is not None]
        avg_score = sum(scores) / len(scores) if scores else 0
        
        # RS IBD stats — filter None to avoid biasing avg toward 50
        rs_values = [item['rs_ibd'] for item in screener_data if item.get('rs_ibd') is not None]
        avg_rs = sum(rs_values) / len(rs_values) if rs_values else 50
        rs_leaders = sum(1 for rs in rs_values if rs >= 80)
        rs_laggards = sum(1 for rs in rs_values if rs <= 20)
        
        # Mansfield RS average — filter None
        mansfield_values = [item['mansfield_rs'] for item in screener_data if item.get('mansfield_rs') is not None]
        avg_mansfield = sum(mansfield_values) / len(mansfield_values) if mansfield_values else 0
        
        # Momentum positive % — filter None; None ≠ "not positive"
        momentum_items = [item for item in screener_data if item.get('momentum_score') is not None]
        momentum_positive = sum(1 for item in momentum_items if item['momentum_score'] > 50)
        momentum_count = len(momentum_items) if momentum_items else 1
        momentum_positive_pct = (momentum_positive / momentum_count * 100) if momentum_count > 0 else 0
        
        return MarketBreadthStats(
            scan_date=scan_date,
            total_stocks=total,
            signal_distribution=signal_dist,
            bullish_pct=bullish_pct,
            bearish_pct=bearish_pct,
            neutral_pct=neutral_pct,
            avg_score=avg_score,
            avg_rs_ibd=avg_rs,
            rs_leaders_count=rs_leaders,
            rs_laggards_count=rs_laggards,
            avg_mansfield=avg_mansfield,
            momentum_positive_pct=momentum_positive_pct
        )
    
    def get_market_trend_assessment(
        self, 
        screener_data: List[Dict], 
        sector_data: List[Dict]
    ) -> MarketTrendAssessment:
        """
        Đánh giá xu hướng thị trường tổng thể bằng weighted scoring
        
        Logic:
        1. Signal Weight: MUA MẠNH = +2, MUA = +1, BÁN = -1, BÁN MẠNH = -2
        2. RS Weight: Count RS>80 - Count RS<30
        3. Sector Flow: Count inflow sectors - Count outflow sectors
        4. Combine → Market State
        
        Args:
            screener_data: Dữ liệu từ screener
            sector_data: Dữ liệu từ industry flow
            
        Returns:
            MarketTrendAssessment object
        """
        if not screener_data:
            return MarketTrendAssessment(
                market_state='NO_DATA',
                confidence=0,
                signal_score=0, rs_score=0, sector_score=0,
                combined_score=0,
                description='Chưa có dữ liệu thị trường'
            )
        
        # 1. Signal Score (-2 to +2 per stock, normalized)
        signal_weights = {
            'MUA MẠNH': 2, 'MUA': 1, 'TRUNG LẬP': 0, 'BÁN': -1, 'BÁN MẠNH': -2
        }
        signal_score = 0
        for item in screener_data:
            signal = item.get('signal', 'TRUNG LẬP') or 'TRUNG LẬP'
            signal_score += signal_weights.get(signal, 0)
        # Normalize: max possible = 2 * len, scale to -100 to +100
        max_signal = 2 * len(screener_data)
        signal_score_normalized = (signal_score / max_signal * 100) if max_signal > 0 else 0
        
        # 2. RS Score — filter None; don't let missing RS bias leader/laggard counts
        rs_valid = [item['rs_ibd'] for item in screener_data if item.get('rs_ibd') is not None]
        rs_leaders = sum(1 for rs in rs_valid if rs >= 80)
        rs_laggards = sum(1 for rs in rs_valid if rs <= 20)
        rs_score = rs_leaders - rs_laggards
        # Normalize to -100 to +100 (relative ratio among extreme stocks)
        # In VN market only 10-25% of stocks have RS>=80 or RS<=20.
        # Dividing by total rs_count produces ±5-20 instead of ±100.
        # Use max(rs_leaders + rs_laggards, 1) to measure the tilt
        # among the stocks that actually have extreme RS readings.
        rs_extreme = max(rs_leaders + rs_laggards, 1)
        rs_score_normalized = (rs_score / rs_extreme) * 100
        
        # 3. Sector Flow Score — continuous weighting via tanh
        # tanh(net_mf / 20) smoothly maps each sector to [-1, +1],
        # preserving magnitude (sector at +50 > sector at +9.9)
        # and eliminating the old hardcoded threshold of 10.
        if sector_data:
            sector_weights = [
                math.tanh((s.get('net_mf', 0) or 0) / 20.0)
                for s in sector_data
            ]
            sector_score_normalized = (sum(sector_weights) / len(sector_weights)) * 100
        else:
            sector_score_normalized = 0
        
        # 4. Combined Score (weighted average)
        # Signal 50%, RS 30%, Sector 20%
        combined_score = (
            signal_score_normalized * 0.5 +
            rs_score_normalized * 0.3 +
            sector_score_normalized * 0.2
        )
        
        # Determine market state
        if combined_score >= 40:
            market_state = 'STRONG_BULLISH'
        elif combined_score >= 15:
            market_state = 'BULLISH'
        elif combined_score >= -15:
            market_state = 'NEUTRAL'
        elif combined_score >= -40:
            market_state = 'BEARISH'
        else:
            market_state = 'STRONG_BEARISH'
        
        # Confidence: sigmoid-like mapping via tanh — NEUTRAL → ~50%, extreme → ~95%
        confidence = 50 + 50 * math.tanh(combined_score / 30)
        confidence = max(0, min(100, confidence))
        
        # Generate description
        description = self._generate_market_description(
            market_state, screener_data, sector_data
        )
        
        return MarketTrendAssessment(
            market_state=market_state,
            confidence=int(confidence),
            signal_score=round(signal_score_normalized, 1),
            rs_score=round(rs_score_normalized, 1),
            sector_score=round(sector_score_normalized, 1),
            combined_score=combined_score,  # Full precision, computed once
            description=description
        )
    
    def get_sector_rotation_signals(
        self, 
        sector_flow_history: List[Dict]
    ) -> Tuple[List[SectorRotation], List[SectorRotation]]:
        """
        Phát hiện rotation ngành (ngành đang nổi lên vs suy yếu)
        
        Logic:
        - So sánh net_mf phiên mới nhất (D0) với trung bình 5 phiên (D0-D4)
        - Ngành có change > +5 = EMERGING
        - Ngành có change < -5 = FADING
        
        Args:
            sector_flow_history: Từ get_industry_flow_history()
            
        Returns:
            Tuple (emerging_sectors, fading_sectors)
        """
        emerging = []
        fading = []
        
        for sector in sector_flow_history:
            sector_name = sector.get('sector', '')
            current_mf = sector.get('net_mf_0') or 0
            
            # Tính trung bình 4 phiên trước (D1-D4), loại trừ phiên hiện tại
            mf_values = []
            for i in range(1, 5):
                val = sector.get(f'net_mf_{i}')
                if val is not None:
                    mf_values.append(val)
            
            if not mf_values:
                continue
            
            avg_mf = sum(mf_values) / len(mf_values)
            change = current_mf - avg_mf
            
            rotation = SectorRotation(
                sector=sector_name,
                status='STABLE',
                current_mf=current_mf,
                avg_mf_5d=avg_mf,
                change=change
            )
            
            if change > 5:
                rotation.status = 'EMERGING'
                emerging.append(rotation)
            elif change < -5:
                rotation.status = 'FADING'
                fading.append(rotation)
        
        # Sort by change magnitude
        emerging.sort(key=lambda x: x.change, reverse=True)
        fading.sort(key=lambda x: x.change)
        
        return emerging[:5], fading[:5]  # Top 5 mỗi loại
    
    def get_score_distribution(self, screener_data: List[Dict]) -> Dict[str, int]:
        """
        Phân bố điểm tổng để vẽ histogram
        
        Returns:
            {'0-20': count, '20-40': count, ...}
        """
        distribution = {
            '0-20': 0,
            '20-40': 0,
            '40-60': 0,
            '60-80': 0,
            '80-100': 0
        }
        
        for item in screener_data:
            score = item.get('total_score', 0) or 0
            if score < 20:
                distribution['0-20'] += 1
            elif score < 40:
                distribution['20-40'] += 1
            elif score < 60:
                distribution['40-60'] += 1
            elif score < 80:
                distribution['60-80'] += 1
            else:
                distribution['80-100'] += 1
        
        return distribution
    
    def get_technical_health_stats(self, full_data: List[Dict]) -> TechnicalHealthStats:
        """
        Tính toán thống kê sức khỏe kỹ thuật từ full export data
        
        Args:
            full_data: Từ get_full_export_data() - chứa rsi, mfi, adx, volume_ratio, clv
            
        Returns:
            TechnicalHealthStats object
        """
        if not full_data:
            return TechnicalHealthStats(
                total_stocks=0, overbought_count=0, oversold_count=0, neutral_rsi_count=0,
                mfi_positive_count=0, mfi_positive_pct=0, trending_count=0, trending_pct=0,
                sideway_count=0, volume_surge_count=0, volume_surge_pct=0, avg_clv=0
            )
        
        total = len(full_data)
        
        # RSI analysis - None = bỏ qua (không đếm), tránh inflate neutral
        rsi_items = [item for item in full_data if item.get('rsi') is not None]
        overbought = sum(1 for item in rsi_items if item['rsi'] > 70)
        oversold = sum(1 for item in rsi_items if item['rsi'] < 30)
        neutral_rsi = len(rsi_items) - overbought - oversold
        
        # MFI analysis (Money Flow positive = > 50) - None = bỏ qua
        mfi_items = [item for item in full_data if item.get('mfi') is not None]
        mfi_positive = sum(1 for item in mfi_items if item['mfi'] > 50)
        mfi_count = len(mfi_items) if mfi_items else 1
        mfi_positive_pct = (mfi_positive / mfi_count * 100) if mfi_count > 0 else 0
        
        # ADX analysis (Trending = > 25) — filter None; None ≠ sideway
        adx_items = [item for item in full_data if item.get('adx') is not None]
        trending = sum(1 for item in adx_items if item['adx'] > 25)
        adx_count = len(adx_items) if adx_items else 1
        trending_pct = (trending / adx_count * 100) if adx_count > 0 else 0
        sideway = adx_count - trending
        
        # Volume surge analysis — filter None; None ≠ "normal volume"
        vol_items = [item for item in full_data if item.get('volume_ratio') is not None]
        volume_surge = sum(1 for item in vol_items if item['volume_ratio'] > 1.5)
        vol_count = len(vol_items) if vol_items else 1
        volume_surge_pct = (volume_surge / vol_count * 100) if vol_count > 0 else 0
        
        # Average CLV — filter None
        clv_values = [item['clv'] for item in full_data if item.get('clv') is not None]
        avg_clv = sum(clv_values) / len(clv_values) if clv_values else 0
        
        return TechnicalHealthStats(
            total_stocks=total,
            overbought_count=overbought,
            oversold_count=oversold,
            neutral_rsi_count=neutral_rsi,
            mfi_positive_count=mfi_positive,
            mfi_positive_pct=mfi_positive_pct,
            trending_count=trending,
            trending_pct=trending_pct,
            sideway_count=sideway,
            volume_surge_count=volume_surge,
            volume_surge_pct=volume_surge_pct,
            avg_clv=avg_clv
        )
    
    def get_market_structure_stats(self, full_data: List[Dict]) -> MarketStructureStats:
        """
        Tính toán thống kê Market Structure từ full export data
        
        Args:
            full_data: Từ get_full_export_data() - chứa structure_bias, current_zone, msb_type, z_score_poc
            
        Returns:
            MarketStructureStats object
        """
        if not full_data:
            return MarketStructureStats(
                total_stocks=0, bullish_bias_count=0, bearish_bias_count=0, neutral_bias_count=0,
                bullish_bias_pct=0, bearish_bias_pct=0, demand_zone_count=0, supply_zone_count=0,
                neutral_zone_count=0, bullish_msb_count=0, bearish_msb_count=0,
                extended_up_count=0, extended_down_count=0
            )
        
        total = len(full_data)
        
        # Structure Bias analysis
        bullish_bias = sum(1 for item in full_data if item.get('structure_bias') == 'BULLISH')
        bearish_bias = sum(1 for item in full_data if item.get('structure_bias') == 'BEARISH')
        neutral_bias = total - bullish_bias - bearish_bias
        
        bullish_bias_pct = (bullish_bias / total * 100) if total > 0 else 0
        bearish_bias_pct = (bearish_bias / total * 100) if total > 0 else 0
        
        # Current Zone analysis
        demand_zone = sum(1 for item in full_data if item.get('current_zone') == 'DEMAND')
        supply_zone = sum(1 for item in full_data if item.get('current_zone') == 'SUPPLY')
        neutral_zone = total - demand_zone - supply_zone
        
        # MSB analysis
        bullish_msb = sum(1 for item in full_data if item.get('msb_type') == 'BULLISH')
        bearish_msb = sum(1 for item in full_data if item.get('msb_type') == 'BEARISH')
        
        # Z-Score extension analysis — filter None; None ≠ neutral
        z_items = [item for item in full_data if item.get('z_score_poc') is not None]
        extended_up = sum(1 for item in z_items if item['z_score_poc'] > 2)
        extended_down = sum(1 for item in z_items if item['z_score_poc'] < -2)
        
        return MarketStructureStats(
            total_stocks=total,
            bullish_bias_count=bullish_bias,
            bearish_bias_count=bearish_bias,
            neutral_bias_count=neutral_bias,
            bullish_bias_pct=bullish_bias_pct,
            bearish_bias_pct=bearish_bias_pct,
            demand_zone_count=demand_zone,
            supply_zone_count=supply_zone,
            neutral_zone_count=neutral_zone,
            bullish_msb_count=bullish_msb,
            bearish_msb_count=bearish_msb,
            extended_up_count=extended_up,
            extended_down_count=extended_down
        )
    
    def generate_smart_insights(
        self,
        breadth: MarketBreadthStats,
        assessment: MarketTrendAssessment,
        emerging: List[SectorRotation],
        fading: List[SectorRotation],
        tech_health: Optional[TechnicalHealthStats] = None,
        market_struct: Optional[MarketStructureStats] = None,
        velocity: Optional[MarketVelocity] = None,
        divergence: Optional[MarketDivergence] = None,
        regime: Optional[MarketRegime] = None,
        forecast: Optional[MarketForecast] = None,
        risk: Optional[RiskAssessment] = None,
        trend_change: Optional[TrendChangeSignal] = None,
        rotation_phase: Optional[RotationPhase] = None,
        action_rec: Optional[ActionRecommendation] = None,
        leading: Optional[LeadingIndicators] = None,
    ) -> 'SmartInsightReport':
        """
        Sinh nhận định thị trường có cấu trúc từ TOÀN BỘ analytics outputs.

        Cross-reference tất cả tín hiệu (breadth, velocity, divergence, regime,
        forecast, risk, rotation, leading indicators) để tạo narrative intelligence
        thay vì bullet-point liệt kê.

        Returns:
            SmartInsightReport — báo cáo nhận định có cấu trúc
        """
        headline = self._build_headline(assessment, velocity, divergence, trend_change)
        narrative = self._build_narrative(
            breadth, assessment, tech_health, market_struct,
            velocity, divergence, regime, risk
        )
        context = self._build_context_bullets(regime, velocity, forecast, leading)
        notable = self._build_notable_points(
            breadth, tech_health, market_struct, emerging, fading,
            divergence, rotation_phase, leading
        )
        advisory = self._build_advisory(
            assessment, action_rec, risk, regime, divergence,
            emerging, fading, tech_health
        )
        warnings = self._build_warnings(
            breadth, tech_health, market_struct, divergence, risk, trend_change
        )
        confidence_note = self._build_confidence_note(assessment, forecast)

        return SmartInsightReport(
            headline=headline,
            market_narrative=narrative,
            context_bullets=context,
            notable_points=notable,
            advisory=advisory,
            warnings=warnings,
            confidence_note=confidence_note,
        )

    # ------------------------------------------------------------------
    # Private helpers for generate_smart_insights
    # ------------------------------------------------------------------

    # Market state → Vietnamese label mapping (shared across helpers)
    _STATE_LABELS = {
        'STRONG_BULLISH': 'rất tích cực',
        'BULLISH': 'tích cực',
        'NEUTRAL': 'trung lập',
        'BEARISH': 'tiêu cực',
        'STRONG_BEARISH': 'rất tiêu cực',
        'NO_DATA': 'chưa có dữ liệu',
    }

    def _build_headline(
        self,
        assessment: MarketTrendAssessment,
        velocity: Optional[MarketVelocity],
        divergence: Optional[MarketDivergence],
        trend_change: Optional[TrendChangeSignal],
    ) -> str:
        """Nhận định tổng quan 1 câu — cross-reference state + velocity + divergence."""
        state_label = self._STATE_LABELS.get(assessment.market_state, 'không xác định')

        # Velocity qualifier
        vel_qualifier = ''
        if velocity:
            if velocity.interpretation == 'ACCELERATING':
                vel_qualifier = ' và đang tăng tốc'
            elif velocity.interpretation == 'DECELERATING':
                vel_qualifier = ' nhưng đang giảm tốc'
            elif velocity.interpretation == 'REVERSING':
                vel_qualifier = ' với dấu hiệu đảo chiều'

        # Divergence qualifier — only attach if present and meaningful
        div_qualifier = ''
        if divergence and divergence.divergence_type == 'BEARISH' and divergence.strength >= 30:
            div_qualifier = f' — cảnh báo bearish divergence ({divergence.days_developing}+ phiên)'
        elif divergence and divergence.divergence_type == 'BULLISH' and divergence.strength >= 30:
            div_qualifier = f' — ghi nhận bullish divergence ({divergence.days_developing}+ phiên)'

        # Trend reversal takes precedence if strong
        if trend_change and trend_change.direction == 'REVERSAL_UP' and trend_change.strength >= 60:
            return f"🚀 Thị trường đảo chiều tăng mạnh (score {trend_change.change:+.0f}){div_qualifier}"
        if trend_change and trend_change.direction == 'REVERSAL_DOWN' and trend_change.strength >= 60:
            return f"⚠️ Thị trường đảo chiều giảm mạnh (score {trend_change.change:+.0f}){div_qualifier}"

        return f"Thị trường đang {state_label}{vel_qualifier}{div_qualifier}"

    def _build_narrative(
        self,
        breadth: MarketBreadthStats,
        assessment: MarketTrendAssessment,
        tech_health: Optional[TechnicalHealthStats],
        market_struct: Optional[MarketStructureStats],
        velocity: Optional[MarketVelocity],
        divergence: Optional[MarketDivergence],
        regime: Optional[MarketRegime],
        risk: Optional[RiskAssessment],
    ) -> str:
        """Phân tích tổng hợp 2-4 câu — chỉ ra harmony/conflict giữa các tín hiệu."""
        parts = []

        # Sentence 1: Breadth summary
        parts.append(
            f"Tín hiệu mua chiếm {breadth.bullish_pct:.0f}%, "
            f"bán {breadth.bearish_pct:.0f}% "
            f"trên {breadth.total_stocks} mã được theo dõi."
        )

        # Sentence 2: Momentum + RS context
        momentum_desc = (
            'momentum tích cực' if breadth.momentum_positive_pct > 55
            else ('momentum yếu' if breadth.momentum_positive_pct < 45
                  else 'momentum trung bình')
        )
        rs_desc = ''
        if breadth.rs_leaders_count > breadth.rs_laggards_count * 2:
            rs_desc = f', nhóm RS mạnh (≥80) chiếm ưu thế với {breadth.rs_leaders_count} mã'
        elif breadth.rs_laggards_count > breadth.rs_leaders_count * 2:
            rs_desc = f', nhóm RS yếu (≤20) áp đảo với {breadth.rs_laggards_count} mã'
        parts.append(f"Thị trường có {momentum_desc}{rs_desc}.")

        # Sentence 3: Signal conflicts — most valuable part
        conflicts = self._detect_signal_conflicts(
            assessment, tech_health, market_struct, velocity, divergence, regime, risk
        )
        if conflicts:
            parts.append(' '.join(conflicts))

        return ' '.join(parts)

    def _detect_signal_conflicts(
        self,
        assessment: MarketTrendAssessment,
        tech_health: Optional[TechnicalHealthStats],
        market_struct: Optional[MarketStructureStats],
        velocity: Optional[MarketVelocity],
        divergence: Optional[MarketDivergence],
        regime: Optional[MarketRegime],
        risk: Optional[RiskAssessment],
    ) -> List[str]:
        """Phát hiện mâu thuẫn giữa các tín hiệu — chỉ trả về conflicts đáng kể."""
        conflicts = []
        is_bullish_state = assessment.market_state in ('STRONG_BULLISH', 'BULLISH')
        is_bearish_state = assessment.market_state in ('STRONG_BEARISH', 'BEARISH')

        # Conflict 1: Bullish state + Bearish divergence
        if is_bullish_state and divergence and divergence.divergence_type == 'BEARISH':
            conflicts.append(
                'Lưu ý: Dù tín hiệu tổng thể tích cực, '
                'breadth đang yếu đi so với index — dấu hiệu cảnh báo sớm.'
            )

        # Conflict 2: Bearish state + Bullish divergence
        if is_bearish_state and divergence and divergence.divergence_type == 'BULLISH':
            conflicts.append(
                'Tuy nhiên, breadth đang cải thiện dù index còn yếu — '
                'có thể là tín hiệu phục hồi.'
            )

        # Conflict 3: Bullish + High overbought + High risk
        if is_bullish_state and tech_health and tech_health.total_stocks > 0:
            ob_pct = tech_health.overbought_count / tech_health.total_stocks * 100
            if ob_pct > 20:
                conflicts.append(
                    f'Cẩn trọng: {ob_pct:.0f}% mã đang overbought, '
                    'áp lực chốt lời có thể gia tăng.'
                )

        # Conflict 4: Velocity decelerating in bullish market
        if is_bullish_state and velocity and velocity.interpretation == 'DECELERATING':
            conflicts.append(
                'Đáng chú ý: Tốc độ cải thiện đang chậm lại, '
                'xu hướng tăng có thể đang mất dần động lực.'
            )

        # Conflict 5: Bearish + Heavy oversold (potential reversal)
        if is_bearish_state and tech_health and tech_health.total_stocks > 0:
            os_pct = tech_health.oversold_count / tech_health.total_stocks * 100
            if os_pct > 20:
                conflicts.append(
                    f'Tích cực: {os_pct:.0f}% mã oversold, '
                    'thị trường có thể đã ở vùng quá bán.'
                )

        return conflicts[:3]  # Cap at 3 most important conflicts

    def _build_context_bullets(
        self,
        regime: Optional[MarketRegime],
        velocity: Optional[MarketVelocity],
        forecast: Optional[MarketForecast],
        leading: Optional[LeadingIndicators],
    ) -> List[str]:
        """Bối cảnh ngắn gọn: regime, velocity, forecast, leading indicators."""
        bullets = []

        # Regime context
        _REGIME_LABELS = {
            'TRENDING_UP': '📈 Xu hướng tăng',
            'TRENDING_DOWN': '📉 Xu hướng giảm',
            'RANGING': '↔️ Sideway',
            'VOLATILE': '⚡ Biến động cao',
        }
        if regime:
            label = _REGIME_LABELS.get(regime.regime, regime.regime)
            days_text = f' ({regime.days_in_regime} phiên)' if regime.days_in_regime > 0 else ''
            bullets.append(f"Regime: {label}{days_text}")

        # Velocity context
        if velocity and velocity.interpretation != 'STABLE':
            _VEL_LABELS = {
                'ACCELERATING': '🚀 Tăng tốc',
                'DECELERATING': '🔻 Giảm tốc',
                'REVERSING': '🔄 Đảo chiều',
            }
            vel_label = _VEL_LABELS.get(velocity.interpretation, velocity.interpretation)
            bullets.append(f"Velocity: {vel_label} ({velocity.combined_velocity:+.1f}%)")

        # Forecast context
        if forecast:
            bullets.append(
                f"Forecast: ↑{forecast.bullish_probability*100:.0f}% "
                f"↓{forecast.bearish_probability*100:.0f}% "
                f"→{forecast.sideways_probability*100:.0f}%"
            )

        # Leading indicators (only if noteworthy)
        if leading and leading.interpretation != 'NEUTRAL':
            ad = leading.advance_decline_ratio
            bullets.append(
                f"A/D Ratio: {ad:.2f} | Net New Highs: {leading.net_new_highs:+d}"
            )

        return bullets

    def _build_notable_points(
        self,
        breadth: MarketBreadthStats,
        tech_health: Optional[TechnicalHealthStats],
        market_struct: Optional[MarketStructureStats],
        emerging: List[SectorRotation],
        fading: List[SectorRotation],
        divergence: Optional[MarketDivergence],
        rotation_phase: Optional[RotationPhase],
        leading: Optional[LeadingIndicators],
    ) -> List[str]:
        """Điểm đáng chú ý — cross-referenced, numbered. Max 5 items."""
        points = []

        # 1. Sector rotation + cycle phase (cross-reference)
        if emerging:
            sector_names = ', '.join(s.sector for s in emerging[:3])
            phase_text = ''
            if rotation_phase and rotation_phase.phase != 'UNKNOWN':
                _PHASE_LABELS = {
                    'EARLY_RECOVERY': 'giai đoạn phục hồi sớm',
                    'MID_CYCLE': 'giai đoạn giữa chu kỳ',
                    'LATE_CYCLE': 'giai đoạn cuối chu kỳ',
                    'RECESSION': 'giai đoạn suy thoái',
                }
                phase_text = f" — phù hợp {_PHASE_LABELS.get(rotation_phase.phase, rotation_phase.phase)}"
            points.append(f"Dòng tiền vào {sector_names}{phase_text}")

        if fading:
            sector_names = ', '.join(s.sector for s in fading[:3])
            points.append(f"Dòng tiền rút khỏi {sector_names}")

        # 2. Divergence (leading indicator — always highlight)
        if divergence and divergence.divergence_type != 'NONE' and divergence.strength >= 25:
            if divergence.divergence_type == 'BEARISH':
                points.append(
                    f"Bearish divergence: Index tăng nhưng breadth yếu đi "
                    f"({divergence.days_developing}+ phiên, strength {divergence.strength})"
                )
            else:
                points.append(
                    f"Bullish divergence: Index giảm nhưng breadth mạnh lên "
                    f"({divergence.days_developing}+ phiên, strength {divergence.strength})"
                )

        # 3. Overbought/Oversold pressure (cross-reference with extended)
        if tech_health and tech_health.total_stocks > 0:
            ob_pct = tech_health.overbought_count / tech_health.total_stocks * 100
            ext_up = market_struct.extended_up_count if market_struct else 0
            if ob_pct > 15 and ext_up > 5:
                points.append(
                    f"{tech_health.overbought_count} mã overbought + "
                    f"{ext_up} mã extended (Z>2) → áp lực chốt lời"
                )
            elif ob_pct > 20:
                points.append(
                    f"{tech_health.overbought_count} mã overbought (RSI>70) → cẩn trọng điều chỉnh"
                )

            os_pct = tech_health.oversold_count / tech_health.total_stocks * 100
            ext_down = market_struct.extended_down_count if market_struct else 0
            if os_pct > 15 and ext_down > 5:
                points.append(
                    f"{tech_health.oversold_count} mã oversold + "
                    f"{ext_down} mã extended (Z<-2) → vùng tích luỹ tiềm năng"
                )

        # 4. MSB (Market Structure Break)
        if market_struct and market_struct.total_stocks > 0:
            net_msb = market_struct.bullish_msb_count - market_struct.bearish_msb_count
            if abs(net_msb) >= 3:
                if net_msb > 0:
                    points.append(
                        f"{market_struct.bullish_msb_count} MSB tăng vs "
                        f"{market_struct.bearish_msb_count} MSB giảm → cấu trúc nghiêng bullish"
                    )
                else:
                    points.append(
                        f"{market_struct.bearish_msb_count} MSB giảm vs "
                        f"{market_struct.bullish_msb_count} MSB tăng → cấu trúc nghiêng bearish"
                    )

        # 5. Volume confirmation
        if leading and leading.volume_confirmation:
            points.append("Volume xác nhận xu hướng hiện tại")

        return points[:5]

    def _build_advisory(
        self,
        assessment: MarketTrendAssessment,
        action_rec: Optional[ActionRecommendation],
        risk: Optional[RiskAssessment],
        regime: Optional[MarketRegime],
        divergence: Optional[MarketDivergence],
        emerging: List[SectorRotation],
        fading: List[SectorRotation],
        tech_health: Optional[TechnicalHealthStats],
    ) -> str:
        """Tư vấn hành động cụ thể 2-3 câu — tổng hợp action + risk + regime."""
        parts = []

        # Core action from recommendation
        if action_rec:
            _ACTION_TEXTS = {
                'AGGRESSIVE_BUY': 'Mở vị thế mạnh, ưu tiên mã RS cao ở ngành dẫn dắt.',
                'BUY': 'Có thể mở vị thế mới với tỷ trọng vừa phải.',
                'HOLD': 'Giữ vị thế hiện tại, hạn chế mở mới.',
                'REDUCE': 'Giảm tỷ trọng, ưu tiên bảo toàn vốn.',
                'SELL': 'Cắt lỗ và bảo toàn vốn là ưu tiên hàng đầu.',
                'WAIT': 'Chờ tín hiệu rõ ràng hơn, hạn chế giao dịch.',
            }
            parts.append(_ACTION_TEXTS.get(action_rec.action, 'Theo dõi thêm.'))
        else:
            parts.append('Theo dõi thêm diễn biến thị trường.')

        # Sector focus advice
        if emerging and assessment.market_state in ('STRONG_BULLISH', 'BULLISH'):
            top_sectors = ', '.join(s.sector for s in emerging[:2])
            parts.append(f'Ưu tiên nhóm {top_sectors} đang có dòng tiền.')
        elif fading and assessment.market_state in ('STRONG_BEARISH', 'BEARISH'):
            fade_sectors = ', '.join(s.sector for s in fading[:2])
            parts.append(f'Tránh nhóm {fade_sectors} đang bị rút vốn.')

        # Divergence warning advice
        if divergence and divergence.divergence_type == 'BEARISH' and divergence.strength >= 40:
            parts.append(
                'Theo dõi sát bearish divergence — nếu kéo dài thêm, cần giảm exposure.'
            )
        elif divergence and divergence.divergence_type == 'BULLISH' and divergence.strength >= 40:
            parts.append(
                'Bullish divergence đang hình thành — chuẩn bị watchlist cho cơ hội phục hồi.'
            )

        # Risk-adjusted sizing advice
        if risk and risk.risk_level in ('HIGH', 'VERY_HIGH'):
            parts.append(f'Rủi ro {risk.risk_level}: giảm kích thước vị thế.')

        return ' '.join(parts[:3])  # Max 3 sentences

    def _build_warnings(
        self,
        breadth: MarketBreadthStats,
        tech_health: Optional[TechnicalHealthStats],
        market_struct: Optional[MarketStructureStats],
        divergence: Optional[MarketDivergence],
        risk: Optional[RiskAssessment],
        trend_change: Optional[TrendChangeSignal],
    ) -> List[str]:
        """Cảnh báo quan trọng — chỉ những vấn đề cần chú ý ngay."""
        warnings = []

        # High risk
        if risk and risk.risk_score >= 65:
            warnings.append(f"⚠️ Rủi ro cao ({risk.risk_score}/100): {', '.join(risk.warnings[:2])}" if risk.warnings
                            else f"⚠️ Điểm rủi ro cao: {risk.risk_score}/100")

        # Bearish divergence
        if divergence and divergence.divergence_type == 'BEARISH' and divergence.strength >= 50:
            warnings.append(
                f"⚠️ Bearish divergence mạnh (strength {divergence.strength}), "
                f"{divergence.days_developing}+ phiên"
            )

        # Strong trend reversal down
        if trend_change and trend_change.direction == 'REVERSAL_DOWN':
            warnings.append(f"🔴 Đảo chiều giảm: score {trend_change.change:+.0f}")

        # Heavy overbought + extended
        if tech_health and tech_health.total_stocks > 0:
            ob_pct = tech_health.overbought_count / tech_health.total_stocks * 100
            if ob_pct > 25:
                warnings.append(f"⚠️ {ob_pct:.0f}% mã overbought — rủi ro điều chỉnh ngắn hạn")

        # Many bearish MSB
        if market_struct and market_struct.bearish_msb_count > market_struct.bullish_msb_count * 2:
            warnings.append(
                f"🔴 {market_struct.bearish_msb_count} MSB giảm — cấu trúc thị trường xấu đi"
            )

        return warnings[:4]  # Max 4 warnings

    def _build_confidence_note(
        self,
        assessment: MarketTrendAssessment,
        forecast: Optional[MarketForecast],
    ) -> str:
        """Ghi chú về độ tin cậy của nhận định."""
        conf = assessment.confidence
        if conf >= 75:
            level = 'Cao'
        elif conf >= 55:
            level = 'Trung bình'
        else:
            level = 'Thấp'

        note = f"Confidence: {conf}% ({level})"
        if forecast and forecast.confidence < 40:
            note += ' — forecast uncertainty cao, dữ liệu chưa đồng nhất'
        return note
    
    def _generate_market_description(
        self, 
        market_state: str,
        screener_data: List[Dict],
        sector_data: List[Dict]
    ) -> str:
        """Helper để sinh mô tả thị trường"""
        total = len(screener_data)
        
        # Count signals
        bullish = sum(1 for item in screener_data 
                     if item.get('signal', '') in ['MUA', 'MUA MẠNH'])
        bearish = sum(1 for item in screener_data 
                     if item.get('signal', '') in ['BÁN', 'BÁN MẠNH'])
        
        bullish_pct = (bullish / total * 100) if total > 0 else 0
        bearish_pct = (bearish / total * 100) if total > 0 else 0
        
        # Sector info
        if sector_data:
            inflow = sum(1 for s in sector_data
                         if math.tanh((s.get('net_mf', 0) or 0) / 20.0) > 0.25)
            outflow = sum(1 for s in sector_data
                          if math.tanh((s.get('net_mf', 0) or 0) / 20.0) < -0.25)
            sector_text = f", {inflow} ngành có tiền vào, {outflow} ngành bị rút vốn"
        else:
            sector_text = ""
        
        return (
            f"Có {bullish_pct:.0f}% mã bullish, {bearish_pct:.0f}% mã bearish"
            f"{sector_text}"
        )
    
    def get_action_recommendation(
        self,
        assessment: MarketTrendAssessment,
        tech_health: Optional[TechnicalHealthStats],
        market_struct: Optional[MarketStructureStats],
        breadth: MarketBreadthStats
    ) -> ActionRecommendation:
        """
        Sinh khuyến nghị hành động dựa trên ma trận quyết định
        
        Ma trận:
        | Market State    | Overbought | Oversold | MSB      | Action          |
        |-----------------|------------|----------|----------|-----------------|
        | STRONG_BULLISH  | Low        | -        | Bullish  | AGGRESSIVE_BUY  |
        | STRONG_BULLISH  | High       | -        | -        | HOLD            |
        | BULLISH         | Low        | -        | -        | BUY             |
        | BULLISH         | High       | -        | -        | HOLD/REDUCE     |
        | NEUTRAL         | -          | -        | -        | WAIT            |
        | BEARISH         | -          | Low      | -        | REDUCE          |
        | BEARISH         | -          | High     | Bearish  | WAIT (reversal) |
        | STRONG_BEARISH  | -          | -        | -        | SELL            |
        """
        state = assessment.market_state
        reasons = []
        warnings = []
        
        # Tính các chỉ số phụ trợ
        total = breadth.total_stocks if breadth.total_stocks > 0 else 1
        
        overbought_pct = 0
        oversold_pct = 0
        msb_bias = 'NEUTRAL'
        extended_up_pct = 0
        
        if tech_health and tech_health.total_stocks > 0:
            overbought_pct = (tech_health.overbought_count / tech_health.total_stocks * 100)
            oversold_pct = (tech_health.oversold_count / tech_health.total_stocks * 100)
        
        if market_struct and market_struct.total_stocks > 0:
            if market_struct.bullish_msb_count > market_struct.bearish_msb_count * 1.5:
                msb_bias = 'BULLISH'
            elif market_struct.bearish_msb_count > market_struct.bullish_msb_count * 1.5:
                msb_bias = 'BEARISH'
            extended_up_pct = (market_struct.extended_up_count / market_struct.total_stocks * 100)
        
        # Quyết định hành động
        is_high_overbought = overbought_pct > 20
        is_high_oversold = oversold_pct > 20
        is_high_extended = extended_up_pct > 5
        
        if state == 'NO_DATA':
            action = 'WAIT'
            traffic_light = 'CAUTION'
            position_sizing = 'NONE'
            reasons.append("Chưa có dữ liệu thị trường")
        
        elif state == 'STRONG_BULLISH':
            if is_high_overbought or is_high_extended:
                action = 'HOLD'
                traffic_light = 'CAUTION'
                position_sizing = 'HALF'
                reasons.append(f"Thị trường rất tích cực ({breadth.bullish_pct:.0f}% mã mua)")
                warnings.append(f"⚠️ {overbought_pct:.0f}% mã đang overbought, cẩn thận điều chỉnh")
                if is_high_extended:
                    warnings.append(f"⚠️ Nhiều mã extended quá mua (Z>2)")
            else:
                action = 'AGGRESSIVE_BUY'
                traffic_light = 'GO'
                position_sizing = 'FULL'
                reasons.append(f"Thị trường rất tích cực ({breadth.bullish_pct:.0f}% mã mua)")
                reasons.append(f"Chưa overbought ({overbought_pct:.0f}%)")
                if msb_bias == 'BULLISH':
                    reasons.append("MSB xác nhận xu hướng tăng")
        
        elif state == 'BULLISH':
            if is_high_overbought:
                action = 'HOLD'
                traffic_light = 'CAUTION'
                position_sizing = 'HALF'
                reasons.append(f"Thị trường tích cực ({breadth.bullish_pct:.0f}% mã mua)")
                warnings.append(f"⚠️ Overbought cao ({overbought_pct:.0f}%)")
            else:
                action = 'BUY'
                traffic_light = 'GO'
                position_sizing = 'HALF'
                reasons.append(f"Thị trường tích cực ({breadth.bullish_pct:.0f}% mã mua)")
                reasons.append(f"Momentum: {breadth.momentum_positive_pct:.0f}% dương")
        
        elif state == 'NEUTRAL':
            action = 'WAIT'
            traffic_light = 'CAUTION'
            position_sizing = 'QUARTER'
            reasons.append("Thị trường đang cân bằng, chờ tín hiệu rõ ràng")
            if breadth.momentum_positive_pct > 50:
                reasons.append("Momentum đang nghiêng về tích cực")
            else:
                reasons.append("Momentum đang yếu")
        
        elif state == 'BEARISH':
            if is_high_oversold and msb_bias != 'BEARISH':
                action = 'WAIT'
                traffic_light = 'CAUTION'
                position_sizing = 'NONE'
                reasons.append("Thị trường tiêu cực nhưng oversold")
                reasons.append("Có thể có cơ hội reversal, chờ xác nhận")
            else:
                action = 'REDUCE'
                traffic_light = 'STOP'
                position_sizing = 'NONE'
                reasons.append(f"Thị trường tiêu cực ({breadth.bearish_pct:.0f}% mã bán)")
                warnings.append("Hạn chế mở vị thế mới")
        
        elif state == 'STRONG_BEARISH':
            action = 'SELL'
            traffic_light = 'STOP'
            position_sizing = 'NONE'
            reasons.append(f"Thị trường rất tiêu cực ({breadth.bearish_pct:.0f}% mã bán)")
            warnings.append("🔴 Bảo toàn vốn là ưu tiên")
            if is_high_oversold:
                reasons.append("Oversold cao, nhưng chưa có tín hiệu đảo chiều")
        
        else:
            action = 'WAIT'
            traffic_light = 'CAUTION'
            position_sizing = 'NONE'
            reasons.append("Trạng thái không xác định")
        
        # Confidence dựa trên assessment
        confidence = assessment.confidence
        
        return ActionRecommendation(
            action=action,
            traffic_light=traffic_light,
            position_sizing=position_sizing,
            confidence=confidence,
            reasons=reasons,
            warnings=warnings
        )
    
    def calculate_risk_score(
        self,
        tech_health: Optional[TechnicalHealthStats],
        market_struct: Optional[MarketStructureStats],
        breadth: MarketBreadthStats
    ) -> RiskAssessment:
        """
        Tính điểm rủi ro thị trường (0-100)
        
        Dynamic weighting: only components with actual data contribute.
        When data is missing, weights are re-normalized across available 
        components instead of defaulting to 50 (which inflated risk).
        
        Base weights:
        - Overbought % (25%)
        - Extended stocks % Z>2 (20%)
        - Low volume confirmation (15%)
        - Bearish MSB % (20%)
        - MFI negative (10%)
        - Bearish signal % (10%)
        """
        components = {}
        available = {}  # key → (value, weight) for dynamic weighting
        warnings = []
        
        BASE_WEIGHTS = {
            'overbought': 0.25, 'extended': 0.20, 'volume': 0.15,
            'msb': 0.20, 'mfi': 0.10, 'bearish_signal': 0.10
        }
        
        # 1. Overbought risk
        if tech_health and tech_health.total_stocks > 0:
            overbought_pct = (tech_health.overbought_count / tech_health.total_stocks * 100)
            overbought_risk = min(100, overbought_pct * 3.33)
            components['overbought'] = overbought_risk
            available['overbought'] = overbought_risk
            if overbought_pct > 20:
                warnings.append(f"⚠️ {overbought_pct:.0f}% mã đang overbought")
        
        # 2. Extended stocks risk
        if market_struct and market_struct.total_stocks > 0:
            extended_pct = (market_struct.extended_up_count / market_struct.total_stocks * 100)
            extended_risk = min(100, extended_pct * 10)
            components['extended'] = extended_risk
            available['extended'] = extended_risk
            if extended_pct > 5:
                warnings.append(f"⚠️ {market_struct.extended_up_count} mã extended quá mua (Z>2)")
        
        # 3. Volume risk — context-aware using CLV
        if tech_health and tech_health.total_stocks > 0:
            volume_surge_pct = tech_health.volume_surge_pct
            # Base: low volume confirmation → high risk
            base_volume_risk = max(0, 100 - volume_surge_pct * 5)
            # CLV modifier: CLV < 0 + high volume = panic selling → flip risk
            # CLV > 0 + high volume = accumulation → keep risk low
            if tech_health.avg_clv < 0 and volume_surge_pct > 10:
                # Panic selling: volume surge in downtrend → risk increases
                panic_factor = min(1.0, volume_surge_pct / 20) * abs(tech_health.avg_clv)
                volume_risk = min(100, base_volume_risk + panic_factor * 80)
            else:
                volume_risk = base_volume_risk
            components['volume'] = volume_risk
            available['volume'] = volume_risk
        
        # 4. Bearish MSB risk
        if market_struct and market_struct.total_stocks > 0:
            bearish_msb_pct = (market_struct.bearish_msb_count / market_struct.total_stocks * 100)
            msb_risk = min(100, bearish_msb_pct * 5)
            components['msb'] = msb_risk
            available['msb'] = msb_risk
            if market_struct.bearish_msb_count > market_struct.bullish_msb_count:
                warnings.append(f"⚠️ MSB bearish nhiều hơn bullish")
        
        # 5. Money Flow negative — scale ×2.0 → reaches 100 at 50% MFI negative
        #    (parity: overbought reaches 100 at 30%; both are "clear signal" levels)
        if tech_health and tech_health.total_stocks > 0:
            mfi_negative_pct = 100 - tech_health.mfi_positive_pct
            mfi_risk = min(100, mfi_negative_pct * 2.0)
            components['mfi'] = mfi_risk
            available['mfi'] = mfi_risk
        
        # 6. Bearish signal risk (always available from breadth)
        bearish_signal_risk = min(100, breadth.bearish_pct * 2)
        components['bearish_signal'] = bearish_signal_risk
        available['bearish_signal'] = bearish_signal_risk
        
        # Dynamic weighted average — re-normalize weights for available components only
        total_weight = sum(BASE_WEIGHTS[k] for k in available)
        if total_weight > 0:
            risk_score = sum(
                available[k] * BASE_WEIGHTS[k] / total_weight 
                for k in available
            )
        else:
            risk_score = 50  # Truly no data at all
        
        # Determine risk level
        if risk_score <= 25:
            risk_level = 'LOW'
        elif risk_score <= 50:
            risk_level = 'MEDIUM'
        elif risk_score <= 75:
            risk_level = 'HIGH'
        else:
            risk_level = 'VERY_HIGH'
        
        return RiskAssessment(
            risk_score=int(risk_score),
            risk_level=risk_level,
            components=components,
            warnings=warnings
        )
    
    def detect_trend_change(
        self,
        current_score: float,
        previous_scores: List[float]
    ) -> TrendChangeSignal:
        """
        Phát hiện thay đổi xu hướng dựa trên combined score
        
        Logic:
        - Score tăng liên tục 3 phiên = IMPROVING
        - Score giảm liên tục 3 phiên = DETERIORATING
        - Score đảo chiều mạnh từ -40 lên +20 = REVERSAL_UP
        - Score đảo chiều mạnh từ +40 xuống -20 = REVERSAL_DOWN
        - Các trường hợp khác = STABLE
        
        Args:
            current_score: Combined score phiên hiện tại
            previous_scores: List combined scores các phiên trước (mới nhất trước)
        """
        if not previous_scores:
            return TrendChangeSignal(
                direction='STABLE',
                strength=50,
                previous_score=current_score,
                current_score=current_score,
                change=0,
                description='Chưa có dữ liệu lịch sử để so sánh'
            )
        
        prev_score = previous_scores[0]  # Phiên gần nhất
        change = current_score - prev_score
        
        # Kiểm tra reversal mạnh
        if len(previous_scores) >= 2:
            oldest_in_window = previous_scores[-1]
            total_change = current_score - oldest_in_window
            
            if oldest_in_window <= -30 and current_score >= 10:
                return TrendChangeSignal(
                    direction='REVERSAL_UP',
                    strength=min(100, int(abs(total_change) * 1.5)),
                    previous_score=prev_score,
                    current_score=current_score,
                    change=change,
                    description=f'🚀 Đảo chiều tăng mạnh! Score từ {oldest_in_window:.0f} lên {current_score:.0f}'
                )
            
            if oldest_in_window >= 30 and current_score <= -10:
                return TrendChangeSignal(
                    direction='REVERSAL_DOWN',
                    strength=min(100, int(abs(total_change) * 1.5)),
                    previous_score=prev_score,
                    current_score=current_score,
                    change=change,
                    description=f'⚠️ Đảo chiều giảm mạnh! Score từ {oldest_in_window:.0f} xuống {current_score:.0f}'
                )
        
        # Kiểm tra xu hướng liên tục
        if len(previous_scores) >= 2:
            # Tính xu hướng
            increasing = all(
                previous_scores[i] >= previous_scores[i+1] 
                for i in range(len(previous_scores)-1)
            ) and current_score > prev_score
            
            decreasing = all(
                previous_scores[i] <= previous_scores[i+1] 
                for i in range(len(previous_scores)-1)
            ) and current_score < prev_score
            
            if increasing:
                return TrendChangeSignal(
                    direction='IMPROVING',
                    strength=min(100, int(abs(change) * 3 + 50)),
                    previous_score=prev_score,
                    current_score=current_score,
                    change=change,
                    description=f'📈 Xu hướng cải thiện liên tục ({change:+.0f} so với phiên trước)'
                )
            
            if decreasing:
                return TrendChangeSignal(
                    direction='DETERIORATING',
                    strength=min(100, int(abs(change) * 3 + 50)),
                    previous_score=prev_score,
                    current_score=current_score,
                    change=change,
                    description=f'📉 Xu hướng xấu đi liên tục ({change:+.0f} so với phiên trước)'
                )
        
        # Stable
        return TrendChangeSignal(
            direction='STABLE',
            strength=50,
            previous_score=prev_score,
            current_score=current_score,
            change=change,
            description=f'↔️ Xu hướng ổn định ({change:+.0f} so với phiên trước)'
        )

    # ========================================================================
    # MARKET RADAR v2.0 - Predictive Analytics Methods
    # ========================================================================
    
    def calculate_market_velocity(
        self,
        current_breadth,  # Union[MarketBreadthStats, Dict]
        historical_breadth: list  # List[Union[MarketBreadthStats, Dict]]
    ) -> MarketVelocity:
        """
        Tính tốc độ và gia tốc thay đổi thị trường
        
        Velocity = (current - avg_3d) / avg_3d * 100
        Acceleration = velocity_today - velocity_3d_ago
        
        Args:
            current_breadth: MarketBreadthStats hoặc Dict với keys: bullish_pct, momentum_positive_pct, rs_leaders_count, total_stocks
            historical_breadth: List MarketBreadthStats hoặc Dict 5 phiên gần nhất (newest first)
        """
        # Helper để extract value từ cả dataclass lẫn Dict
        def get_val(obj, key, default=0):
            if isinstance(obj, dict):
                return obj.get(key, default) or default
            return getattr(obj, key, default) or default
        
        if not historical_breadth or len(historical_breadth) < 2:
            return MarketVelocity(
                breadth_velocity=0,
                breadth_acceleration=0,
                momentum_velocity=0,
                rs_velocity=0,
                combined_velocity=0,
                interpretation='STABLE',
                description='Chưa đủ dữ liệu lịch sử để tính velocity'
            )
        
        # Tính average 3 phiên gần nhất (không tính phiên hiện tại)
        recent_3 = historical_breadth[:3]
        
        avg_bullish_3d = sum(get_val(b, 'bullish_pct', 0) for b in recent_3) / len(recent_3)
        avg_momentum_3d = sum(get_val(b, 'momentum_positive_pct', 0) for b in recent_3) / len(recent_3)
        avg_rs_ratio_3d = sum(
            get_val(b, 'rs_leaders_count', 0) / max(get_val(b, 'total_stocks', 1), 1) * 100
            for b in recent_3
        ) / len(recent_3)
        
        # Velocity = Rate of Change
        cur_rs_leaders = get_val(current_breadth, 'rs_leaders_count', 0)
        cur_total = get_val(current_breadth, 'total_stocks', 1)
        cur_bullish = get_val(current_breadth, 'bullish_pct', 0)
        cur_momentum = get_val(current_breadth, 'momentum_positive_pct', 0)
        
        current_rs_ratio = (cur_rs_leaders / max(cur_total, 1) * 100)
        
        # Use max(avg, 10) to prevent extreme ROC when baseline is near-zero pct
        breadth_velocity = ((cur_bullish - avg_bullish_3d) / max(avg_bullish_3d, 10)) * 100
        momentum_velocity = ((cur_momentum - avg_momentum_3d) / max(avg_momentum_3d, 10)) * 100
        rs_velocity = ((current_rs_ratio - avg_rs_ratio_3d) / max(avg_rs_ratio_3d, 10)) * 100
        
        # Acceleration = Change in velocity (cần ít nhất 4 phiên)
        breadth_acceleration = 0
        if len(historical_breadth) >= 3:
            # Velocity 3 phiên trước
            older_3 = historical_breadth[1:4] if len(historical_breadth) >= 4 else historical_breadth[1:]
            if older_3:
                avg_bullish_older = sum(get_val(b, 'bullish_pct', 0) for b in older_3) / len(older_3)
                prev_bullish = get_val(historical_breadth[0], 'bullish_pct', 0)
                prev_velocity = ((prev_bullish - avg_bullish_older) / max(avg_bullish_older, 10)) * 100
                breadth_acceleration = breadth_velocity - prev_velocity
        
        # Combined velocity (weighted)
        combined_velocity = (
            breadth_velocity * 0.4 +
            momentum_velocity * 0.35 +
            rs_velocity * 0.25
        )
        
        # Interpretation
        if combined_velocity > 15 and breadth_acceleration > 5:
            interpretation = 'ACCELERATING'
            description = f'🚀 Thị trường đang tăng tốc mạnh (velocity: {combined_velocity:+.1f}%)'
        elif combined_velocity > 5:
            interpretation = 'ACCELERATING'
            description = f'📈 Thị trường đang cải thiện (velocity: {combined_velocity:+.1f}%)'
        elif combined_velocity < -15 and breadth_acceleration < -5:
            interpretation = 'DECELERATING'
            description = f'📉 Thị trường đang suy yếu nhanh (velocity: {combined_velocity:+.1f}%)'
        elif combined_velocity < -5:
            interpretation = 'DECELERATING'
            description = f'⚠️ Thị trường đang chậm lại (velocity: {combined_velocity:+.1f}%)'
        elif abs(breadth_acceleration) > 10 and combined_velocity * breadth_acceleration < 0:
            interpretation = 'REVERSING'
            description = f'🔄 Có dấu hiệu đảo chiều (acceleration: {breadth_acceleration:+.1f})'
        else:
            interpretation = 'STABLE'
            description = f'↔️ Velocity ổn định ({combined_velocity:+.1f}%)'
        
        return MarketVelocity(
            breadth_velocity=round(breadth_velocity, 2),
            breadth_acceleration=round(breadth_acceleration, 2),
            momentum_velocity=round(momentum_velocity, 2),
            rs_velocity=round(rs_velocity, 2),
            combined_velocity=round(combined_velocity, 2),
            interpretation=interpretation,
            description=description
        )
    
    def detect_market_divergence(
        self,
        index_changes: List[float],
        breadth_values: List[float],
        current_breadth_pct: Optional[float] = None
    ) -> MarketDivergence:
        """
        Phát hiện phân kỳ price-breadth
        
        Bearish Divergence: Index tăng liên tục nhưng breadth giảm
        Bullish Divergence: Index giảm liên tục nhưng breadth tăng
        
        Args:
            index_changes: List % thay đổi index 5 phiên (newest first)
            breadth_values: List bullish_pct phiên lịch sử (newest first)
            current_breadth_pct: bullish_pct hôm nay (prepended to breadth_values
                                 so current-session divergence is not missed)
        """
        # Prepend current breadth if provided
        if current_breadth_pct is not None:
            breadth_values = [current_breadth_pct] + list(breadth_values)
        
        if len(index_changes) < 3 or len(breadth_values) < 3:
            return MarketDivergence(
                divergence_type='NONE',
                strength=0,
                days_developing=0,
                index_direction='FLAT',
                breadth_direction='FLAT',
                description='Chưa đủ dữ liệu để phát hiện phân kỳ'
            )
        
        # Xác định direction của index — weighted average (not sum)
        # Weights: most recent = 3, then 2, then 1
        # Avoids treating choppy [-1,+3,-0.5] same as steady [+0.6,+0.5,+0.4]
        weights = [3, 2, 1]
        n = min(3, len(index_changes))
        weighted_sum = sum(index_changes[i] * weights[i] for i in range(n))
        total_weight = sum(weights[:n])
        index_trend = weighted_sum / total_weight  # weighted average %
        
        if index_trend > 0.5:
            index_direction = 'UP'
        elif index_trend < -0.5:
            index_direction = 'DOWN'
        else:
            index_direction = 'FLAT'
        
        # Xác định direction của breadth
        breadth_change = breadth_values[0] - breadth_values[2]
        if breadth_change > 5:
            breadth_direction = 'UP'
        elif breadth_change < -5:
            breadth_direction = 'DOWN'
        else:
            breadth_direction = 'FLAT'
        
        # Detect divergence
        divergence_type = 'NONE'
        strength = 0
        days_developing = 0
        description = 'Không có phân kỳ đáng kể'
        
        if index_direction == 'UP' and breadth_direction == 'DOWN':
            divergence_type = 'BEARISH'
            strength = min(100, int(abs(index_trend) * 20 + abs(breadth_change) * 2))
            # Count consecutive divergence days
            for i in range(min(len(index_changes), len(breadth_values)) - 1):
                if index_changes[i] > 0 and (breadth_values[i] < breadth_values[i+1]):
                    days_developing += 1
                else:
                    break
            description = f'⚠️ BEARISH DIVERGENCE: Index tăng nhưng breadth yếu ({days_developing}+ phiên)'
            
        elif index_direction == 'DOWN' and breadth_direction == 'UP':
            divergence_type = 'BULLISH'
            strength = min(100, int(abs(index_trend) * 20 + abs(breadth_change) * 2))
            for i in range(min(len(index_changes), len(breadth_values)) - 1):
                if index_changes[i] < 0 and (breadth_values[i] > breadth_values[i+1]):
                    days_developing += 1
                else:
                    break
            description = f'💡 BULLISH DIVERGENCE: Index giảm nhưng breadth mạnh lên ({days_developing}+ phiên)'
        
        return MarketDivergence(
            divergence_type=divergence_type,
            strength=strength,
            days_developing=days_developing,
            index_direction=index_direction,
            breadth_direction=breadth_direction,
            description=description
        )
    
    def detect_market_regime(
        self,
        tech_health: TechnicalHealthStats,
        historical_states: List[str],
        volatility_history: List[float]
    ) -> MarketRegime:
        """
        Xác định regime thị trường
        
        Args:
            tech_health: TechnicalHealthStats hiện tại
            historical_states: List market_state 10 phiên (newest first)
            volatility_history: List avg ATR% 10 phiên (newest first)
        """
        if not tech_health or tech_health.total_stocks == 0:
            return MarketRegime(
                regime='RANGING',
                confidence=30,
                days_in_regime=0,
                regime_strength=0,
                volatility_percentile=50,
                description='Chưa đủ dữ liệu để xác định regime'
            )
        
        # Trending strength based on ADX distribution
        regime_strength = tech_health.trending_pct
        
        # Volatility percentile — use bisect_left for correct ranking
        current_volatility = volatility_history[0] if volatility_history else 2.5
        if len(volatility_history) >= 5:
            sorted_vol = sorted(volatility_history)
            vol_rank = bisect_left(sorted_vol, current_volatility)
            # Mid-rank interpolation for proper percentile
            volatility_percentile = ((vol_rank + 0.5) / len(sorted_vol)) * 100
        else:
            volatility_percentile = 50
        
        # Determine regime
        bullish_states = {'STRONG_BULLISH', 'BULLISH'}
        bearish_states = {'STRONG_BEARISH', 'BEARISH'}
        
        if historical_states:
            recent_5 = historical_states[:5] if len(historical_states) >= 5 else historical_states
            bullish_count = sum(1 for s in recent_5 if s in bullish_states)
            bearish_count = sum(1 for s in recent_5 if s in bearish_states)
        else:
            bullish_count = bearish_count = 0
        
        # High volatility regime
        if volatility_percentile > 80 and regime_strength > 50:
            regime = 'VOLATILE'
            confidence = int(min(90, volatility_percentile))
            description = '⚡ VOLATILE: Biến động cao, giảm kích thước vị thế'
            
        # Trending regimes
        elif regime_strength > 60:
            if bullish_count >= 3:
                regime = 'TRENDING_UP'
                confidence = int(min(90, regime_strength + bullish_count * 5))
                description = '📈 TRENDING UP: Xu hướng tăng mạnh, follow the trend'
            elif bearish_count >= 3:
                regime = 'TRENDING_DOWN'
                confidence = int(min(90, regime_strength + bearish_count * 5))
                description = '📉 TRENDING DOWN: Xu hướng giảm, defensive mode'
            else:
                regime = 'RANGING'
                confidence = 50
                description = '↔️ RANGING: Sideway, mean reversion strategies'
        else:
            regime = 'RANGING'
            confidence = int(max(30, 100 - regime_strength))
            description = '↔️ RANGING: Thị trường không có xu hướng rõ ràng'
        
        # Count days in current regime
        days_in_regime = 0
        if historical_states:
            current_is_bullish = regime == 'TRENDING_UP'
            current_is_bearish = regime == 'TRENDING_DOWN'
            for state in historical_states:
                if current_is_bullish and state in bullish_states:
                    days_in_regime += 1
                elif current_is_bearish and state in bearish_states:
                    days_in_regime += 1
                elif regime == 'RANGING' and state == 'NEUTRAL':
                    days_in_regime += 1
                else:
                    break
        
        return MarketRegime(
            regime=regime,
            confidence=confidence,
            days_in_regime=days_in_regime,
            regime_strength=round(regime_strength, 1),
            volatility_percentile=round(volatility_percentile, 1),
            description=description
        )
    
    def calculate_market_forecast(
        self,
        assessment: MarketTrendAssessment,
        velocity: MarketVelocity,
        divergence: MarketDivergence,
        regime: MarketRegime,
        risk: RiskAssessment,
        breadth: Optional[MarketBreadthStats] = None,
        tech_health: Optional[TechnicalHealthStats] = None
    ) -> MarketForecast:
        """
        Probabilistic market forecast using logit-space ensemble.
        
        Each factor contributes a calibrated log-odds shift instead of
        ad-hoc probability additions. Final probabilities via softmax
        are mathematically guaranteed to sum to 1 and stay in (0,1).
        
        Model: Multinomial logistic regression (3-class)
          logit_bull = intercept_bull + sum(coeff_i * feature_i)
          logit_bear = intercept_bear + sum(coeff_i * feature_i)
          logit_side = 0  (reference class)
          P(class) = softmax(logit_bull, logit_bear, logit_side)
        """
        key_factors = []
        
        # 1. Extract continuous features normalized to ~[-1, +1]
        features = self._extract_forecast_features(
            assessment, velocity, divergence, regime, risk, breadth, tech_health
        )
        
        # 2. Compute log-odds for bull and bear (sideways is reference class)
        logit_bull, logit_bear = self._compute_logits(features, key_factors)
        
        # 3. Softmax → proper probabilities
        bull_p, bear_p, side_p = self._softmax_3class(logit_bull, logit_bear)
        
        # Determine expected direction
        if bull_p > bear_p and bull_p > side_p:
            expected_direction = 'UP'
        elif bear_p > bull_p and bear_p > side_p:
            expected_direction = 'DOWN'
        else:
            expected_direction = 'SIDEWAYS'
        
        # Confidence = how dominant the max probability is (entropy-based)
        max_prob = max(bull_p, bear_p, side_p)
        confidence = int(max_prob * 100)
        
        # Generate description
        direction_text = {
            'UP': f'📈 Xu hướng tăng ({bull_p*100:.0f}%)',
            'DOWN': f'📉 Xu hướng giảm ({bear_p*100:.0f}%)',
            'SIDEWAYS': f'↔️ Đi ngang ({side_p*100:.0f}%)'
        }
        description = direction_text.get(expected_direction, 'Không xác định')
        
        # Round then renormalize to guarantee sum == 1.0 after rounding
        r_bull = round(bull_p, 3)
        r_bear = round(bear_p, 3)
        r_side = round(side_p, 3)
        r_total = r_bull + r_bear + r_side
        if r_total > 0:
            r_bull /= r_total
            r_bear /= r_total
            r_side /= r_total
        
        return MarketForecast(
            bullish_probability=round(r_bull, 3),
            bearish_probability=round(r_bear, 3),
            sideways_probability=round(r_side, 3),
            expected_direction=expected_direction,
            confidence=confidence,
            key_factors=key_factors[:5],
            description=description
        )
    
    def _extract_forecast_features(
        self,
        assessment: MarketTrendAssessment,
        velocity: MarketVelocity,
        divergence: MarketDivergence,
        regime: MarketRegime,
        risk: RiskAssessment,
        breadth: Optional[MarketBreadthStats],
        tech_health: Optional[TechnicalHealthStats]
    ) -> Dict[str, float]:
        """
        Extract normalized features for forecast model.
        All features are scaled to approximately [-1, +1].
        """
        features = {}
        
        # 1. Signal strength: assessment.signal_score is in [-100, +100]
        features['signal'] = assessment.signal_score / 100.0

        # 2. RS momentum
        features['rs'] = assessment.rs_score / 100.0
        
        # 3. Sector flow
        features['sector'] = assessment.sector_score / 100.0
        
        # 4. Velocity: use tanh to bound extreme values
        features['velocity'] = math.tanh(velocity.combined_velocity / 30.0)
        
        # 5. Divergence signal: BEARISH=-1, NONE=0, BULLISH=+1, scaled by strength
        if divergence.divergence_type == 'BULLISH':
            features['divergence'] = divergence.strength / 100.0
        elif divergence.divergence_type == 'BEARISH':
            features['divergence'] = -divergence.strength / 100.0
        else:
            features['divergence'] = 0.0
        
        # 6. Regime trend: UP=+1, DOWN=-1, else 0, scaled by confidence
        regime_map = {'TRENDING_UP': 1.0, 'TRENDING_DOWN': -1.0, 'RANGING': 0.0, 'VOLATILE': 0.0}
        features['regime'] = regime_map.get(regime.regime, 0.0) * (regime.confidence / 100.0)
        
        # 7. Risk inverse: low risk → positive (bullish bias), high risk → negative
        features['risk'] = (50.0 - risk.risk_score) / 50.0
        
        # 8. Breadth net (if available): bullish_pct - bearish_pct normalized
        if breadth:
            features['breadth_net'] = (breadth.bullish_pct - breadth.bearish_pct) / 100.0
        else:
            features['breadth_net'] = 0.0
        
        return features
    
    # Pre-calibrated logit coefficients.
    # These approximate the old rule-based output while providing proper
    # probabilistic guarantees. Can later be calibrated via sklearn
    # LogisticRegression against actual market returns.
    _BULL_COEFFICIENTS = {
        'intercept': -0.3,   # Slight penalty vs sideways baseline
        'signal': 1.2,      # Strongest factor: breadth signal
        'rs': 0.6,          # RS leaders vs laggards
        'sector': 0.5,      # Sector money flow
        'velocity': 0.8,    # Market acceleration
        'divergence': 1.0,  # Divergence is a powerful leading indicator
        'regime': 0.9,      # Regime persistence
        'risk': 0.4,        # Risk environment
        'breadth_net': 0.7, # Net breadth
    }
    
    # Bear coefficients intentionally asymmetric — bear moves are sharper than
    # bull moves in VN market. Magnitudes ~10% higher than bull counterparts.
    _BEAR_COEFFICIENTS = {
        'intercept': -0.3,   # Slight penalty vs sideways baseline
        'signal': -1.3,
        'rs': -0.7,
        'sector': -0.5,
        'velocity': -0.9,
        'divergence': -1.1,
        'regime': -1.0,
        'risk': -0.5,
        'breadth_net': -0.8,
    }
    
    def _compute_logits(
        self, 
        features: Dict[str, float],
        key_factors: List[str]
    ) -> Tuple[float, float]:
        """
        Compute log-odds for bullish and bearish classes.
        Sideways is the reference class (logit = 0).
        
        Also populates key_factors with the top contributing signals.
        """
        logit_bull = self._BULL_COEFFICIENTS['intercept']
        logit_bear = self._BEAR_COEFFICIENTS['intercept']
        
        # Track contributions for key_factors reporting
        contributions = []
        
        for feat_name, feat_val in features.items():
            bull_coeff = self._BULL_COEFFICIENTS.get(feat_name, 0)
            bear_coeff = self._BEAR_COEFFICIENTS.get(feat_name, 0)
            
            bull_contrib = bull_coeff * feat_val
            bear_contrib = bear_coeff * feat_val
            
            logit_bull += bull_contrib
            logit_bear += bear_contrib
            
            # Track magnitude for reporting
            impact = abs(bull_contrib) + abs(bear_contrib)
            if impact > 0.1:  # Only report meaningful contributions
                contributions.append((feat_name, feat_val, impact))
        
        # Sort by impact and report top factors
        contributions.sort(key=lambda x: x[2], reverse=True)
        
        factor_labels = {
            'signal': ('📊 Signal', 'tín hiệu'),
            'rs': ('💪 RS', 'relative strength'),
            'sector': ('🏭 Sector', 'dòng tiền ngành'),
            'velocity': ('🚀 Velocity', 'tốc độ thay đổi'),
            'divergence': ('🔀 Divergence', 'phân kỳ'),
            'regime': ('📈 Regime', 'xu hướng'),
            'risk': ('🛡️ Risk', 'rủi ro'),
            'breadth_net': ('📶 Breadth', 'độ rộng'),
        }
        
        for feat_name, feat_val, impact in contributions[:5]:
            label_info = factor_labels.get(feat_name, (feat_name, feat_name))
            direction = '↑' if feat_val > 0 else ('↓' if feat_val < 0 else '→')
            key_factors.append(f"{label_info[0]} {direction} ({feat_val:+.2f})")
        
        return logit_bull, logit_bear
    
    @staticmethod
    def _softmax_3class(logit_bull: float, logit_bear: float) -> Tuple[float, float, float]:
        """
        3-class softmax with numerical stability.
        Sideways is reference class (logit = 0).
        
        Returns (P(bull), P(bear), P(sideways)), guaranteed to sum to 1.0.
        """
        logit_side = 0.0
        
        # Numerical stability: subtract max logit
        max_logit = max(logit_bull, logit_bear, logit_side)
        exp_bull = math.exp(logit_bull - max_logit)
        exp_bear = math.exp(logit_bear - max_logit)
        exp_side = math.exp(logit_side - max_logit)
        
        total = exp_bull + exp_bear + exp_side
        
        bull_p = exp_bull / total
        bear_p = exp_bear / total
        side_p = exp_side / total
        
        return bull_p, bear_p, side_p
    
    def calculate_leading_indicators(
        self,
        full_data: List[Dict],
        breadth: MarketBreadthStats
    ) -> LeadingIndicators:
        """
        Tính các chỉ báo dẫn dắt
        
        Args:
            full_data: Full export data với price history
            breadth: MarketBreadthStats hiện tại
        """
        if not full_data:
            return LeadingIndicators(
                new_highs_count=0,
                new_lows_count=0,
                net_new_highs=0,
                new_highs_ratio=0,
                advance_decline_ratio=1.0,
                volume_confirmation=False,
                interpretation='NEUTRAL'
            )
        
        total = len(full_data)
        
        # Count new highs/lows (dựa trên close vs high_20d, low_20d nếu có)
        # Nếu không có data, dùng proxy từ z_score
        new_highs = 0
        new_lows = 0
        advancing = 0
        declining = 0
        volume_confirmed = 0
        
        for item in full_data:
            # New High: z_score_poc > 1.5 (above value area)
            z_score = item.get('z_score_poc') or 0
            if z_score > 1.5:
                new_highs += 1
            elif z_score < -1.5:
                new_lows += 1
            
            # Advancing/Declining based on signal
            signal = item.get('signal', '')
            if signal in ['MUA', 'MUA MẠNH']:
                advancing += 1
            elif signal in ['BÁN', 'BÁN MẠNH']:
                declining += 1
            
            # Volume confirmation
            volume_ratio = item.get('volume_ratio') or 1.0
            clv = item.get('clv') or 0
            if volume_ratio > 1.3 and clv > 0.3:
                volume_confirmed += 1
        
        net_new_highs = new_highs - new_lows
        new_highs_ratio = (new_highs / total * 100) if total > 0 else 0
        advance_decline_ratio = (advancing / max(declining, 1))
        volume_confirmation = volume_confirmed > total * 0.15  # > 15% mã có volume confirm
        
        # Interpretation
        if net_new_highs > 5 and advance_decline_ratio > 1.5:
            interpretation = 'BULLISH'
        elif net_new_highs < -5 and advance_decline_ratio < 0.67:
            interpretation = 'BEARISH'
        else:
            interpretation = 'NEUTRAL'
        
        return LeadingIndicators(
            new_highs_count=new_highs,
            new_lows_count=new_lows,
            net_new_highs=net_new_highs,
            new_highs_ratio=round(new_highs_ratio, 1),
            advance_decline_ratio=round(advance_decline_ratio, 2),
            volume_confirmation=volume_confirmation,
            interpretation=interpretation
        )
    
    def detect_rotation_phase(
        self,
        emerging_sectors: List[SectorRotation],
        fading_sectors: List[SectorRotation],
        assessment: MarketTrendAssessment
    ) -> RotationPhase:
        """
        Xác định phase rotation theo economic cycle dựa trên sector performance
        
        Sector Classification:
        - Cyclical (sensitive to economy): Ngân hàng, BĐS, Chứng khoán, Thép, Xây dựng
        - Defensive (resistant): Thực phẩm, Điện, Bảo hiểm
        - Growth: Công nghệ, Bán lẻ
        - Industrial: Dầu khí, Hóa chất, Vận tải
        
        Phase Detection Logic:
        - EARLY_RECOVERY: Cyclicals lead, defensives fade
        - MID_CYCLE: Broad participation, growth leads
        - LATE_CYCLE: Defensives lead, cyclicals fade
        - RECESSION: Strong defensive, everything else weak
        """
        sc = self._sector_classification
        cyclical_sectors = set(sc.get('cyclical', []))
        defensive_sectors = set(sc.get('defensive', []))
        growth_sectors = set(sc.get('growth', []))
        
        # Count leading/lagging by type
        emerging_names = {s.sector for s in emerging_sectors}
        fading_names = {s.sector for s in fading_sectors}
        
        cyclical_leading = len(emerging_names & cyclical_sectors)
        cyclical_lagging = len(fading_names & cyclical_sectors)
        defensive_leading = len(emerging_names & defensive_sectors)
        defensive_lagging = len(fading_names & defensive_sectors)
        growth_leading = len(emerging_names & growth_sectors)
        growth_lagging = len(fading_names & growth_sectors)
        
        # Determine phase
        phase = 'UNKNOWN'
        confidence = 40
        description = 'Không xác định được phase rotation rõ ràng'
        
        # EARLY_RECOVERY: Cyclicals leading + defensives not leading
        if cyclical_leading >= 2 and defensive_leading == 0 and assessment.market_state in ['BULLISH', 'STRONG_BULLISH']:
            phase = 'EARLY_RECOVERY'
            confidence = min(90, 50 + cyclical_leading * 15)
            description = '🌱 EARLY RECOVERY: Ngành chu kỳ đang dẫn dắt phục hồi'
        
        # MID_CYCLE: Broad participation with growth leading
        elif growth_leading >= 1 and cyclical_leading >= 1 and assessment.market_state in ['BULLISH', 'STRONG_BULLISH']:
            phase = 'MID_CYCLE'
            confidence = min(85, 50 + (growth_leading + cyclical_leading) * 10)
            description = '📈 MID-CYCLE: Tăng trưởng rộng, growth sectors mạnh'
        
        # LATE_CYCLE: Defensives leading + cyclicals fading
        # Threshold >= 1 (not >= 2): VN market has fewer sectors, and
        # the confidence formula already self-calibrates based on counts.
        elif defensive_leading >= 1 and cyclical_lagging >= 1:
            phase = 'LATE_CYCLE'
            confidence = min(85, 50 + defensive_leading * 15 + cyclical_lagging * 10)
            description = '⚠️ LATE CYCLE: Ngành phòng thủ dẫn dắt, thận trọng'
        
        # RECESSION: Everything weak except defensives
        elif (cyclical_lagging >= 3 and growth_lagging >= 1 and 
              assessment.market_state in ['BEARISH', 'STRONG_BEARISH']):
            phase = 'RECESSION'
            confidence = min(90, 60 + cyclical_lagging * 10)
            description = '🔴 RECESSION: Thị trường suy thoái, chỉ phòng thủ'
        
        # If we have some pattern but not strong
        elif cyclical_leading >= 1 or defensive_leading >= 1:
            if cyclical_leading > defensive_leading:
                phase = 'EARLY_RECOVERY'
                confidence = 45
                description = '🌱 Có dấu hiệu phục hồi sớm'
            else:
                phase = 'LATE_CYCLE'
                confidence = 45
                description = '⚠️ Có dấu hiệu late cycle'
        
        return RotationPhase(
            phase=phase,
            leading_sectors=[s.sector for s in emerging_sectors[:3]],
            lagging_sectors=[s.sector for s in fading_sectors[:3]],
            confidence=confidence,
            description=description
        )

    # ========================================================================
    # Phase 2 Refactor: Logic moved from radar_tab.py to Calculator
    # ========================================================================

    # calculate_combined_score() REMOVED — combined_score is now a field
    # in MarketTrendAssessment, computed once at full precision in
    # get_market_trend_assessment() to avoid rounding inconsistency.

    def prepare_historical_data(
        self,
        radar_history: List[Dict],
        full_data: List[Dict],
        scan_date: str = ""
    ) -> Dict:
        """
        Chuẩn bị dữ liệu lịch sử cho các phép tính predictive analytics.

        Trước đây logic này nằm rải rác trong radar_tab._load_data_internal()
        (lines 1950-1971). Di chuyển vào đây để UI layer không xử lý logic.

        Args:
            radar_history: Lịch sử radar từ DB (newest first)
            full_data: Full export data hiện tại
            scan_date: Ngày scan thực tế từ screener data (YYYY-MM-DD).
                       Dùng để xác định phiên hiện tại thay vì datetime.now(),
                       tránh lỗi khi mở Radar Tab vào ngày khác ngày scan.

        Returns:
            Dict with keys:
            - avg_atr_pct: float — volatility trung bình hiện tại
            - previous_scores: List[float] — combined scores phiên trước
            - score_changes: List[float] — delta scores giữa các phiên
            - breadth_values: List[float] — bullish_pct 5 phiên
            - historical_states: List[str] — market_state 10 phiên
            - volatility_history: List[float] — avg_atr_pct history
        """
        result = {
            'avg_atr_pct': 0.0,
            'previous_scores': [],
            'score_changes': [],
            'breadth_values': [],
            'index_changes': [],
            'historical_for_velocity': [],
            'historical_states': [],
            'volatility_history': [],
        }

        # Tính avg_atr_pct từ full_data hiện tại
        atr_values = [
            item.get('atr_pct') or 0
            for item in full_data
            if (item.get('atr_pct') or 0) > 0
        ]
        avg_atr_pct = sum(atr_values) / len(atr_values) if atr_values else 0.0
        result['avg_atr_pct'] = avg_atr_pct

        if not radar_history:
            return result

        # Previous combined scores — skip today's entry if already saved
        # FIX Bug #1: Use scan_date from screener data, NOT datetime.now().
        # When user opens Radar Tab on a weekend/holiday (T+1), datetime.now()
        # would be T+1 while radar_history[0].scan_date = T, causing the skip
        # to fail and double-counting in trend/velocity calculations.
        skip_first = bool(scan_date and radar_history[0].get('scan_date', '') == scan_date)
        history_for_prev = radar_history[1:] if skip_first else radar_history
        result['previous_scores'] = [
            h.get('combined_score', 0) for h in history_for_prev
        ] if history_for_prev else []

        # Score changes (delta giữa các phiên liên tiếp)
        if len(radar_history) > 1:
            result['score_changes'] = [
                h.get('combined_score', 0) - radar_history[i + 1].get('combined_score', 0)
                for i, h in enumerate(radar_history[:-1])
            ]

        # Breadth values (5 phiên gần nhất) — apply same skip_first as previous_scores
        # to avoid velocity self-comparison when today's snapshot already exists
        history_for_breadth = radar_history[1:] if skip_first else radar_history
        result['breadth_values'] = [
            h.get('bullish_pct', 50) for h in history_for_breadth[:5]
        ]

        # Index changes: VNINDEX % change — apply same skip_first as breadth/scores
        history_for_index = radar_history[1:] if skip_first else radar_history
        result['index_changes'] = [
            h.get('index_change_pct') or 0
            for h in history_for_index[:5]
        ]

        # Historical breadth for velocity — same filtered list, exposed for radar_tab
        result['historical_for_velocity'] = history_for_breadth[:5]

        # Historical states (10 phiên)
        result['historical_states'] = [
            h.get('market_state', 'NEUTRAL') for h in radar_history[:10]
        ]

        # Volatility history: current ATR + historical
        result['volatility_history'] = [avg_atr_pct] + [
            h.get('avg_atr_pct') or avg_atr_pct
            for h in radar_history[:9]
        ]

        return result

    def build_radar_snapshot(
        self,
        scan_date: str,
        combined_score: float,
        assessment: MarketTrendAssessment,
        breadth: MarketBreadthStats,
        velocity: MarketVelocity,
        divergence: MarketDivergence,
        regime: 'MarketRegime',
        forecast: MarketForecast,
        risk: RiskAssessment,
        leading: LeadingIndicators,
        rotation_phase: RotationPhase,
        action_rec: Optional[ActionRecommendation],
        avg_atr_pct: float,
        index_change_pct: Optional[float] = None
    ) -> Dict:
        """
        Build radar snapshot dict cho DB persistence.

        Trước đây nằm trong radar_tab._load_data_internal() (lines 1986-2025).
        Di chuyển vào đây để UI layer không cần biết DB schema.
        """
        return {
            'scan_date': scan_date,
            'combined_score': combined_score,
            'market_state': assessment.market_state,
            'signal_score': assessment.signal_score,
            'rs_score': assessment.rs_score,
            'sector_score': assessment.sector_score,
            'confidence': assessment.confidence,
            'total_stocks': breadth.total_stocks,
            'bullish_pct': breadth.bullish_pct,
            'bearish_pct': breadth.bearish_pct,
            'momentum_positive_pct': breadth.momentum_positive_pct,
            'avg_rs_ibd': breadth.avg_rs_ibd,
            'rs_leaders_count': breadth.rs_leaders_count,
            'breadth_velocity': velocity.breadth_velocity,
            'momentum_velocity': velocity.momentum_velocity,
            'combined_velocity': velocity.combined_velocity,
            'velocity_interpretation': velocity.interpretation,
            'divergence_type': divergence.divergence_type,
            'divergence_strength': divergence.strength,
            'regime': regime.regime,
            'regime_confidence': regime.confidence,
            'regime_strength': regime.regime_strength,
            'bullish_probability': forecast.bullish_probability,
            'bearish_probability': forecast.bearish_probability,
            'sideways_probability': forecast.sideways_probability,
            'expected_direction': forecast.expected_direction,
            'risk_score': risk.risk_score,
            'risk_level': risk.risk_level,
            'new_highs_count': leading.new_highs_count,
            'new_lows_count': leading.new_lows_count,
            'advance_decline_ratio': leading.advance_decline_ratio,
            'avg_atr_pct': avg_atr_pct,
            'rotation_phase': rotation_phase.phase,
            'rotation_phase_confidence': rotation_phase.confidence,
            'action': action_rec.action if action_rec else 'WAIT',
            'traffic_light': action_rec.traffic_light if action_rec else 'CAUTION',
            'position_sizing': action_rec.position_sizing if action_rec else 'NONE',
            'index_change_pct': index_change_pct,
        }

    def analyze_market_session(
        self,
        full_data: List[Dict],
        sector_data: List[Dict],
        sector_history: List[Dict],
        radar_history: List[Dict],
        scan_date: str = "",
        index_change_pct: Optional[float] = None,
    ) -> Dict:
        """
        Shared EOD/backfill radar pipeline for one market session.

        Callers are responsible for passing datasets already scoped to the
        intended session. This keeps replay deterministic and prevents future
        rows from leaking into historical rebuilds.
        """
        breadth = self.get_market_breadth_stats(full_data, scan_date or "")
        assessment = self.get_market_trend_assessment(full_data, sector_data)
        emerging, fading = self.get_sector_rotation_signals(sector_history)
        distribution = self.get_score_distribution(full_data)

        tech_health = self.get_technical_health_stats(full_data)
        market_struct = self.get_market_structure_stats(full_data)
        action_rec = self.get_action_recommendation(
            assessment, tech_health, market_struct, breadth
        )
        risk_assessment = self.calculate_risk_score(
            tech_health, market_struct, breadth
        )
        leading = self.calculate_leading_indicators(full_data, breadth)
        rotation_phase = self.detect_rotation_phase(emerging, fading, assessment)

        combined_score = assessment.combined_score
        hist_data = self.prepare_historical_data(
            radar_history, full_data, scan_date or ""
        )
        trend_change = self.detect_trend_change(
            combined_score, hist_data['previous_scores']
        )
        velocity = self.calculate_market_velocity(
            breadth, hist_data.get('historical_for_velocity', [])
        )
        divergence = self.detect_market_divergence(
            hist_data['index_changes'],
            hist_data['breadth_values'],
            current_breadth_pct=breadth.bullish_pct,
        )
        regime = self.detect_market_regime(
            tech_health,
            hist_data['historical_states'],
            hist_data['volatility_history'],
        )
        forecast = self.calculate_market_forecast(
            assessment,
            velocity,
            divergence,
            regime,
            risk_assessment,
            breadth=breadth,
            tech_health=tech_health,
        )
        insights = self.generate_smart_insights(
            breadth,
            assessment,
            emerging,
            fading,
            tech_health,
            market_struct,
            velocity=velocity,
            divergence=divergence,
            regime=regime,
            forecast=forecast,
            risk=risk_assessment,
            trend_change=trend_change,
            rotation_phase=rotation_phase,
            action_rec=action_rec,
            leading=leading,
        )

        radar_snapshot = None
        if scan_date:
            radar_snapshot = self.build_radar_snapshot(
                scan_date=scan_date,
                combined_score=combined_score,
                assessment=assessment,
                breadth=breadth,
                velocity=velocity,
                divergence=divergence,
                regime=regime,
                forecast=forecast,
                risk=risk_assessment,
                leading=leading,
                rotation_phase=rotation_phase,
                action_rec=action_rec,
                avg_atr_pct=hist_data['avg_atr_pct'],
                index_change_pct=index_change_pct,
            )

        return {
            'breadth': breadth,
            'assessment': assessment,
            'emerging': emerging,
            'fading': fading,
            'distribution': distribution,
            'tech_health': tech_health,
            'market_struct': market_struct,
            'action_rec': action_rec,
            'risk_assessment': risk_assessment,
            'leading': leading,
            'rotation_phase': rotation_phase,
            'combined_score': combined_score,
            'hist_data': hist_data,
            'trend_change': trend_change,
            'velocity': velocity,
            'divergence': divergence,
            'regime': regime,
            'forecast': forecast,
            'insights': insights,
            'radar_snapshot': radar_snapshot,
        }
