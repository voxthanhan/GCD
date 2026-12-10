#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Market Structure Module - Phân tích cấu trúc thị trường

Mục đích: LOẠI BỎ giao dịch xấu, không phải dự đoán

Chức năng:
1. Rolling Volume Profile: POC, POC Slope, VAH, VAL, LVN zones
2. Supply/Demand Zones: Implosion/Explosion candle detection
"""

import threading
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.signal import find_peaks

from utils.logger import LoggerMixin
from core.data.scaling import (
    calculate_stage_probability, 
    stage_with_hysteresis,
    volatility_adjusted_threshold
)


@dataclass
class VolumeProfileResult:
    """Kết quả Volume Profile"""
    poc: float                              # Point of Control price
    poc_slope: float                        # POC slope qua 5 phiên
    vah: float                              # Value Area High
    val: float                              # Value Area Low
    lvn_zones: List[Tuple[float, float]]    # Low Volume Node zones


@dataclass 
class SupplyDemandResult:
    """Kết quả Supply/Demand Zones"""
    demand_zones: List[Dict]    # [{price_low, price_high, strength}]
    supply_zones: List[Dict]
    current_zone: str           # 'DEMAND', 'SUPPLY', 'NEUTRAL'
    zone_test_score: float      # 0-100, điểm an toàn test
    zone_strength: float        # 0.0-1.0, strength of the matching zone (normalized)


@dataclass
class SwingPoint:
    """Swing High/Low point"""
    price: float
    index: int
    type: str           # 'HIGH' or 'LOW'
    volume: float


@dataclass
class StructureResult:
    """Kết quả Market Structure Break & CHoCH"""
    swing_highs: List       # List[SwingPoint]
    swing_lows: List        # List[SwingPoint]
    msb_detected: bool      # Market Structure Break
    msb_type: str           # 'BULLISH' or 'BEARISH' or 'NONE'
    msb_price: float        # Giá bị phá vỡ
    choch_detected: bool    # Change of Character
    choch_type: str         # 'UP_TO_DOWN' or 'DOWN_TO_UP' or 'NONE'
    structure_bias: str     # 'BULLISH', 'BEARISH', 'NEUTRAL'
    structure_bias_confidence: float  # 0.0-1.0, confidence in bias direction


@dataclass
class FVGZone:
    """Fair Value Gap zone"""
    price_low: float
    price_high: float
    type: str               # 'BULLISH' or 'BEARISH'
    strength: float         # 0-100
    candle_idx: int


@dataclass
class LiquiditySweepResult:
    """Kết quả Liquidity Sweep detection"""
    sweep_detected: bool
    sweep_type: str             # 'STOP_HUNT_LOW', 'STOP_HUNT_HIGH', 'NONE'
    swept_level: float
    sweep_volume_ratio: float   # Volume tại sweep so với avg
    confirmation_strength: float  # 0.0-1.0, strength of sweep confirmation
    confirmation: bool          # Có reversal confirmation không


@dataclass
class PriceExtensionResult:
    """
    Kết quả đo Price Extension (Z-Score) - Anti-FOMO
    
    Mục đích: Đo độ giãn giá so với các mốc Market Structure
    để penalty điểm khi FOMO (mua quá cao) hoặc bonus khi oversold
    """
    z_score_poc: float          # Z-score so với POC (Point of Control)
    z_score_vah: float          # Z-score so với VAH (Value Area High)
    z_score_val: float          # Z-score so với VAL (Value Area Low)
    z_score_demand: float       # Z-score so với demand zone gần nhất
    z_score_supply: float       # Z-score so với supply zone gần nhất
    max_extension: float        # Max Z-score (absolute value)
    extension_direction: str    # 'UPSIDE', 'DOWNSIDE', 'NEUTRAL'
    price_std: float            # StdDev của giá (20-period)


@dataclass
class VCPResult:
    """
    VCP (Volatility Contraction Pattern) Detection - Mark Minervini
    
    Mẫu hình co hẹp biến động trước breakout:
    - Chuỗi contractions với biên độ giảm dần (T1 > T2 > T3...)
    - Volume "khô dần" ở các contractions sau
    - Pivot point xuất hiện ở cuối contraction cuối
    - Tightness đợt cuối < 3-5% = "yên bình trước cơn bão"
    """
    detected: bool
    num_contractions: int           # Số contractions (2-5)
    contraction_depths: List[float] # Độ sâu mỗi contraction (%)
    volume_dry_up: float           # Volume giảm dần score (0-100)
    pivot_price: float             # Pivot point (giá mua lý tưởng)
    confidence: float              # 0-100
    tightness_last_contraction: float = 0.0  # ✅ Độ biến động đợt cuối (%)


@dataclass
class PocketPivotResult:
    """
    Pocket Pivot Detection - Chris Kacher
    
    Điểm mua sớm trong nền giá:
    - Volume > Max(down-day volume trong 10 phiên)
    - Giá đóng tăng so với phiên trước
    - Đang trong base/consolidation (không extended)
    """
    detected: bool
    volume_vs_down_max: float      # Current vol / Max down-vol (>1 = triggered)
    in_base: bool                  # Có đang trong base không
    base_depth_pct: float          # Độ sâu của base (%)
    confidence: float              # 0-100


@dataclass
class StageAnalysisResult:
    """
    Stage Analysis - Stan Weinstein's Method
    
    4 giai đoạn thị trường:
    - Stage 1: BASING (Tích lũy) - MA150 phẳng, giá sideway quanh MA
    - Stage 2: ADVANCING (Tăng trưởng) - Giá > MA150, MA slope dương
    - Stage 3: TOPPING (Đỉnh) - Giá gần MA, MA slope phẳng/đảo chiều
    - Stage 4: DECLINING (Giảm) - Giá < MA150, MA slope âm
    """
    stage: int                      # 1, 2, 3, or 4 (FINAL stage after hysteresis)
    stage_name: str                 # 'BASING', 'ADVANCING', 'TOPPING', 'DECLINING'
    sub_stage: str                  # 'EARLY', 'STRONG', 'LATE', etc.
    confidence: float               # 0-100
    ma_slope: float                 # MA150 slope (% per week)
    price_vs_ma_pct: float          # Price distance from MA150 (%)
    transition_signal: str          # 'STAGE_2_EMERGING', 'STAGE_3_WARNING', etc.
    duration_estimate: int          # Estimated sessions in current stage
    # Whipsaw Prevention Fields
    raw_stage: int = 0              # Stage BEFORE hysteresis/confirmation
    confirmed: bool = False         # True if stage has been confirmed (N days)
    confirmation_days: int = 0      # Days in current stage consecutively
    stage_probabilities: dict = None  # {1: prob, 2: prob, 3: prob, 4: prob}


class MarketStructure(LoggerMixin):
    """
    Phân tích cấu trúc thị trường
    
    Market Structure KHÔNG dùng để dự đoán. 
    Mục đích chính là loại bỏ giao dịch xấu:
    - Không mua khi giá ở Supply zone với volume cao
    - Không bán khi giá test Demand zone với volume thấp
    - POC slope âm cảnh báo distribution đang diễn ra
    """
    
    def __init__(self):

        self.logger.info("MarketStructure đã khởi tạo")
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """
        Calculate Average True Range for volatility normalization
        
        Args:
            df: DataFrame with OHLCV data
            period: ATR period (default 14)
            
        Returns:
            ATR value, or 0.0 if unable to calculate
        """
        if len(df) < period + 1:
            return 0.0
        
        try:
            high = df['High'].values.astype(float)
            low = df['Low'].values.astype(float)
            close = df['Close'].values.astype(float)
            
            tr = np.maximum(
                high[1:] - low[1:],
                np.maximum(
                    np.abs(high[1:] - close[:-1]),
                    np.abs(low[1:] - close[:-1])
                )
            )
            return float(np.mean(tr[-period:]))
        except Exception:
            return 0.0
    
    def _calculate_swing_weight(self, swing_age: int, half_life: int = 15) -> float:
        """
        Exponential decay weight cho swing points
        
        Swing points gần đây có weight cao hơn, swing points cũ giảm dần.
        Công thức: weight = exp(-0.693 * age / half_life)
        
        Args:
            swing_age: Số phiên kể từ swing point
            half_life: Số phiên để weight giảm còn 50% (default 15)
            
        Returns:
            Weight từ 0.0 đến 1.0
        """
        return float(np.exp(-0.693 * swing_age / max(1, half_life)))
    
    def calculate_volume_profile(self, df: pd.DataFrame, 
                                  num_bins: int = 50) -> VolumeProfileResult:
        """
        Tính Rolling Volume Profile
        
        Args:
            df: DataFrame với OHLCV
            num_bins: Số bins cho price levels (50-100)
            
        Returns:
            VolumeProfileResult với POC, VAH, VAL, LVN zones
        """
        try:
            # Adaptive window: 60-120 phiên
            window = max(60, min(len(df), 120))
            df_window = df.tail(window).copy()
            
            high = df_window['High'].values.astype(float)
            low = df_window['Low'].values.astype(float)
            close = df_window['Close'].values.astype(float)
            volume = df_window['Volume'].values.astype(float)
            
            # Price range
            price_min = np.min(low)
            price_max = np.max(high)
            
            if price_max <= price_min:
                return self._empty_volume_profile()
            
            # Build volume profile và tính POC
            bin_edges, bin_centers, volume_profile = self._build_volume_profile(
                high, low, close, volume, price_min, price_max, num_bins
            )
            poc_idx = np.argmax(volume_profile)
            poc = float(bin_centers[poc_idx])
            
            # Value Area: 70% của tổng volume
            total_volume = np.sum(volume_profile)
            value_area_volume = total_volume * 0.70
            
            vah, val = self._calculate_value_area(
                bin_centers, volume_profile, poc_idx, value_area_volume
            )
            
            # LVN zones: Bins có volume thấp hơn 20% của trung bình
            avg_volume = np.mean(volume_profile)
            lvn_threshold = avg_volume * 0.20
            lvn_zones = self._find_lvn_zones(bin_edges, volume_profile, lvn_threshold)
            
            # POC Slope: So sánh POC hiện tại với POC của 5 phiên trước
            poc_slope = self._calculate_poc_slope(df, num_bins)
            
            return VolumeProfileResult(
                poc=round(poc, 2),
                poc_slope=round(poc_slope, 4),
                vah=round(vah, 2),
                val=round(val, 2),
                lvn_zones=lvn_zones
            )
            
        except Exception as e:
            self.logger.error(f"Lỗi tính Volume Profile: {e}")
            return self._empty_volume_profile()
    
    def _calculate_value_area(self, bin_centers: np.ndarray, 
                               volume_profile: np.ndarray,
                               poc_idx: int,
                               target_volume: float) -> Tuple[float, float]:
        """
        Tính Value Area High và Low (70% volume)
        
        Expand từ POC ra 2 bên cho đến khi đạt 70% volume
        """
        accumulated_volume = volume_profile[poc_idx]
        low_idx = poc_idx
        high_idx = poc_idx
        
        num_bins = len(volume_profile)
        
        while accumulated_volume < target_volume:
            # Kiểm tra có thể expand không
            can_go_lower = low_idx > 0
            can_go_higher = high_idx < num_bins - 1
            
            if not can_go_lower and not can_go_higher:
                break
            
            # So sánh volume 2 bên và expand về phía có volume cao hơn
            lower_vol = volume_profile[low_idx - 1] if can_go_lower else -1
            higher_vol = volume_profile[high_idx + 1] if can_go_higher else -1
            
            if lower_vol >= higher_vol and can_go_lower:
                low_idx -= 1
                accumulated_volume += volume_profile[low_idx]
            elif can_go_higher:
                high_idx += 1
                accumulated_volume += volume_profile[high_idx]
            else:
                low_idx -= 1
                accumulated_volume += volume_profile[low_idx]
        
        val = float(bin_centers[low_idx])
        vah = float(bin_centers[high_idx])
        
        return vah, val
    
    def _find_lvn_zones(self, bin_edges: np.ndarray,
                         volume_profile: np.ndarray,
                         threshold: float) -> List[Tuple[float, float]]:
        """
        Tìm Low Volume Node zones
        
        LVN là vùng giá có volume thấp bất thường,
        giá thường di chuyển nhanh qua các vùng này
        """
        lvn_zones = []
        in_lvn = False
        lvn_start = 0
        
        for i, vol in enumerate(volume_profile):
            if vol < threshold:
                if not in_lvn:
                    in_lvn = True
                    lvn_start = bin_edges[i]
            else:
                if in_lvn:
                    in_lvn = False
                    lvn_end = bin_edges[i]
                    lvn_zones.append((round(lvn_start, 2), round(lvn_end, 2)))
        
        # Close final LVN zone if still open
        if in_lvn:
            lvn_zones.append((round(lvn_start, 2), round(bin_edges[-1], 2)))
        
        return lvn_zones
    
    def _build_volume_profile(self, high: np.ndarray, low: np.ndarray,
                              close: np.ndarray, volume: np.ndarray,
                              price_min: float, price_max: float,
                              num_bins: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build volume profile bằng Triangle Distribution
        
        Volume được phân bổ giữa High-Low với weight cao nhất tại Close,
        giảm dần ra 2 bên.
        
        Args:
            high, low, close, volume: OHLCV arrays
            price_min, price_max: Price range boundaries
            num_bins: Số bins cho price levels
            
        Returns:
            Tuple[bin_edges, bin_centers, volume_profile]
        """
        bin_edges = np.linspace(price_min, price_max, num_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        volume_profile = np.zeros(num_bins)
        
        for i in range(len(close)):
            candle_low, candle_high = low[i], high[i]
            
            # Fallback nếu nến không có range
            if candle_high <= candle_low:
                bin_idx = np.searchsorted(bin_edges[1:], close[i])
                bin_idx = min(bin_idx, num_bins - 1)
                volume_profile[bin_idx] += volume[i]
                continue
            
            # Tìm range bins mà nến phủ qua
            low_bin = np.searchsorted(bin_edges[1:], candle_low)
            high_bin = np.searchsorted(bin_edges[1:], candle_high)
            low_bin = min(low_bin, num_bins - 1)
            high_bin = min(high_bin, num_bins - 1)
            
            # Nếu nến chỉ nằm trong 1 bin
            if low_bin == high_bin:
                volume_profile[low_bin] += volume[i]
                continue
            
            # Triangle distribution: Weight cao nhất ở Close, giảm dần ra 2 bên
            close_bin = np.searchsorted(bin_edges[1:], close[i])
            close_bin = min(close_bin, num_bins - 1)
            
            total_weight = 0.0
            weights = []
            for b in range(low_bin, high_bin + 1):
                distance = abs(b - close_bin)
                weight = max(0.2, 1.0 - distance * 0.15)  # Min weight 0.2
                weights.append((b, weight))
                total_weight += weight
            
            # Phân bổ volume theo weights
            if total_weight > 0:
                for b, w in weights:
                    volume_profile[b] += volume[i] * (w / total_weight)
        
        return bin_edges, bin_centers, volume_profile
    
    def _compute_poc(self, df_window: pd.DataFrame, num_bins: int = 50) -> float:
        """
        Tính POC (Point of Control) thật từ Volume Profile
        
        POC = mức giá có volume giao dịch cao nhất (MODE của phân phối volume),
        sử dụng bins + triangle distribution + argmax.
        
        Args:
            df_window: DataFrame OHLCV (đã cắt window)
            num_bins: Số bins cho price levels
            
        Returns:
            POC price (float), hoặc last close nếu không tính được
        """
        try:
            high = df_window['High'].values.astype(float)
            low = df_window['Low'].values.astype(float)
            close = df_window['Close'].values.astype(float)
            volume = df_window['Volume'].values.astype(float)
            
            price_min = np.min(low)
            price_max = np.max(high)
            
            if price_max <= price_min or np.sum(volume) <= 0:
                return float(close[-1])
            
            _, bin_centers, volume_profile = self._build_volume_profile(
                high, low, close, volume, price_min, price_max, num_bins
            )
            
            poc_idx = np.argmax(volume_profile)
            return float(bin_centers[poc_idx])
            
        except Exception:
            return float(df_window['Close'].iloc[-1])
    
    def _calculate_poc_slope(self, df: pd.DataFrame, num_bins: int = 50) -> float:
        """
        Tính POC Slope qua 5 phiên sử dụng True POC
        
        POC Slope dương: POC đang di chuyển lên → accumulation
        POC Slope âm: POC đang di chuyển xuống → distribution
        
        Tính True POC (bins + triangle distribution + argmax) cho 2 windows:
        - Window hiện tại: 60 phiên gần nhất
        - Window 5 phiên trước: 60 phiên kết thúc tại offset -5
        Slope = (POC_now - POC_5ago) / 5 / current_price * 100
        """
        if len(df) < 65:  # Cần ít nhất 60 + 5 phiên
            return 0.0
        
        try:
            # True POC cho window hiện tại (60 phiên gần nhất)
            poc_now = self._compute_poc(df.tail(60), num_bins)
            
            # True POC cho window 5 phiên trước
            poc_ago = self._compute_poc(df.iloc[:-5].tail(60), num_bins)
            
            current_price = float(df['Close'].iloc[-1])
            
            if current_price > 0 and poc_now > 0 and poc_ago > 0:
                slope = (poc_now - poc_ago) / 5.0 / current_price * 100
                return slope
            
            return 0.0
            
        except Exception as e:
            self.logger.debug(f"Lỗi tính POC slope: {e}")
            return 0.0
    
    def _empty_volume_profile(self) -> VolumeProfileResult:
        """Return empty result khi không thể tính"""
        return VolumeProfileResult(
            poc=0, poc_slope=0, vah=0, val=0, lvn_zones=[]
        )
    
    def detect_supply_demand_zones(self, df: pd.DataFrame,
                                    lookback: int = 50) -> SupplyDemandResult:
        """
        Phát hiện Supply/Demand zones sử dụng Implosion/Explosion
        
        - Explosion (ERC): Nến động lực mạnh → Tạo zone
        - Implosion (NRC): Nến co lại → Xác nhận zone
        - Test: Giá quay lại zone với volume thấp → Điểm mua an toàn
        
        Args:
            df: DataFrame OHLCV
            lookback: Số phiên để scan zones
            
        Returns:
            SupplyDemandResult với zones và test score
        """
        try:
            if len(df) < lookback:
                return self._empty_supply_demand()
            
            df_window = df.tail(lookback).copy()
            
            high = df_window['High'].values.astype(float)
            low = df_window['Low'].values.astype(float)
            open_price = df_window['Open'].values.astype(float)
            close = df_window['Close'].values.astype(float)
            volume = df_window['Volume'].values.astype(float)
            
            # Tính ATR (simplified) - proper slicing to avoid np.roll wrap-around
            tr = np.empty(len(high))
            tr[0] = high[0] - low[0]  # First candle: only H-L (no previous close)
            tr[1:] = np.maximum(
                high[1:] - low[1:],
                np.maximum(
                    np.abs(high[1:] - close[:-1]),
                    np.abs(low[1:] - close[:-1])
                )
            )
            atr = np.mean(tr[-14:])  # 14-period ATR
            
            if atr <= 0:
                return self._empty_supply_demand()
            
            demand_zones = []
            supply_zones = []
            
            # Scan cho Explosion candles
            for i in range(14, len(close)):  # Skip first 14 for ATR, include last candle
                body = abs(close[i] - open_price[i])
                range_candle = high[i] - low[i]
                
                if range_candle <= 0:
                    continue
                
                body_ratio = body / range_candle
                is_bullish = close[i] > open_price[i]
                
                # Explosion candle: Body > 1.5×ATR AND Body > 70% Range
                is_explosion = body > 1.5 * atr and body_ratio > 0.70
                
                # Volume surge check
                avg_volume = np.mean(volume[max(0, i-20):i]) if i > 0 else volume[i]
                volume_surge = volume[i] / avg_volume if avg_volume > 0 else 1
                
                if is_explosion and volume_surge > 1.3:
                    zone = {
                        'price_low': round(min(open_price[i], close[i]), 2),
                        'price_high': round(max(open_price[i], close[i]), 2),
                        'strength': min(100, round(volume_surge * 30 + body_ratio * 40, 2)),
                        'candle_idx': i
                    }
                    
                    if is_bullish:
                        # Bullish explosion → Demand zone (base of candle)
                        zone['price_high'] = round(open_price[i], 2)
                        zone['price_low'] = round(low[i], 2)
                        demand_zones.append(zone)
                    else:
                        # Bearish explosion → Supply zone (top of candle)
                        zone['price_low'] = round(open_price[i], 2)
                        zone['price_high'] = round(high[i], 2)
                        supply_zones.append(zone)
            
            # Xác định giá hiện tại đang ở zone nào
            current_price = close[-1]
            current_zone = 'NEUTRAL'
            zone_test_score = 50  # Neutral score
            zone_strength = 0.0   # No zone matched yet
            
            # Check Demand zones
            for zone in demand_zones:
                if zone['price_low'] <= current_price <= zone['price_high'] * 1.02:
                    current_zone = 'DEMAND'
                    # Test score dựa trên volume
                    avg_vol_20 = np.mean(volume[-20:])
                    current_vol = volume[-1]
                    vol_ratio = current_vol / avg_vol_20 if avg_vol_20 > 0 else 1
                    
                    if vol_ratio < 0.7:
                        zone_test_score = 80  # Low volume test → Safe
                    elif vol_ratio < 1.0:
                        zone_test_score = 65  # Normal volume
                    else:
                        zone_test_score = 45  # High volume → Less safe
                    
                    # Zone strength from zone attributes (normalized 0-1)
                    zone_strength = min(1.0, zone.get('strength', 70) / 100.0)
                    break
            
            # Check Supply zones
            for zone in supply_zones:
                if zone['price_low'] * 0.98 <= current_price <= zone['price_high']:
                    current_zone = 'SUPPLY'
                    avg_vol_20 = np.mean(volume[-20:])
                    current_vol = volume[-1]
                    vol_ratio = current_vol / avg_vol_20 if avg_vol_20 > 0 else 1
                    
                    if vol_ratio > 1.5:
                        zone_test_score = 25  # High volume at supply → Danger
                    elif vol_ratio > 1.0:
                        zone_test_score = 40  # Moderate caution
                    else:
                        zone_test_score = 55  # Low volume → Less dangerous
                    
                    # Zone strength from zone attributes (normalized 0-1)
                    zone_strength = min(1.0, zone.get('strength', 70) / 100.0)
                    break
            
            # Sort zones by strength (descending)
            demand_zones.sort(key=lambda x: x['strength'], reverse=True)
            supply_zones.sort(key=lambda x: x['strength'], reverse=True)
            
            # Keep only top 3 zones
            demand_zones = demand_zones[:3]
            supply_zones = supply_zones[:3]
            
            return SupplyDemandResult(
                demand_zones=demand_zones,
                supply_zones=supply_zones,
                current_zone=current_zone,
                zone_test_score=round(zone_test_score, 2),
                zone_strength=round(zone_strength, 3)
            )
            
        except Exception as e:
            self.logger.error(f"Lỗi detect Supply/Demand: {e}")
            return self._empty_supply_demand()
    
    def _empty_supply_demand(self) -> SupplyDemandResult:
        """Return empty result"""
        return SupplyDemandResult(
            demand_zones=[], supply_zones=[],
            current_zone='NEUTRAL', zone_test_score=50,
            zone_strength=0.0
        )
    
    # =========================================================================
    # MSB & CHoCH Detection
    # =========================================================================
    
    def detect_swing_points(self, df: pd.DataFrame, 
                            lookback: int = 5) -> Tuple[List[SwingPoint], List[SwingPoint]]:
        """
        Phát hiện Swing High và Swing Low
        
        Logic: Một điểm là Swing High nếu High[i] > High của `lookback` nến trước và sau.
        
        Args:
            df: DataFrame OHLCV
            lookback: Số phiên để xác định swing (5 = nhạy hơn, 7 = ổn định hơn)
            
        Returns:
            Tuple[swing_highs, swing_lows]
        """
        if len(df) < lookback * 2 + 1:
            return [], []
        
        high = df['High'].values.astype(float)
        low = df['Low'].values.astype(float)
        volume = df['Volume'].values.astype(float)
        
        swing_highs = []
        swing_lows = []
        
        for i in range(lookback, len(high) - lookback):
            # Swing High: Highest high in window
            # Dedup: only keep FIRST occurrence at a price level (leftmost)
            # to avoid duplicate swing points from HOSE limit-up plateaus
            window_highs = high[i-lookback:i+lookback+1]
            if high[i] == np.max(window_highs):
                is_first_at_level = all(high[j] < high[i] for j in range(i-lookback, i))
                if is_first_at_level:
                    swing_highs.append(SwingPoint(
                        price=float(high[i]), index=i, type='HIGH', volume=float(volume[i])
                    ))
            
            # Swing Low: Lowest low in window
            # Dedup: only keep FIRST occurrence at a price level (leftmost)
            # to avoid duplicate swing points from HOSE limit-down plateaus
            window_lows = low[i-lookback:i+lookback+1]
            if low[i] == np.min(window_lows):
                is_first_at_level = all(low[j] > low[i] for j in range(i-lookback, i))
                if is_first_at_level:
                    swing_lows.append(SwingPoint(
                        price=float(low[i]), index=i, type='LOW', volume=float(volume[i])
                    ))
        
        return swing_highs, swing_lows
    
    def detect_market_structure(self, df: pd.DataFrame,
                                lookback: int = 50) -> StructureResult:
        """
        Phát hiện MSB (Market Structure Break) và CHoCH (Change of Character)
        
        MSB: Giá phá vỡ swing high/low gần nhất với volume lớn
        CHoCH: Dấu hiệu đầu tiên của đảo chiều xu hướng
        
        Args:
            df: DataFrame OHLCV
            lookback: Số phiên để phân tích
            
        Returns:
            StructureResult với MSB và CHoCH signals
        """
        if len(df) < lookback:
            return self._empty_structure_result()
        
        try:
            df_window = df.tail(lookback).copy().reset_index(drop=True)
            swing_highs, swing_lows = self.detect_swing_points(df_window, lookback=5)
            
            close = df_window['Close'].values.astype(float)
            volume = df_window['Volume'].values.astype(float)
            avg_volume = np.mean(volume[-20:]) if len(volume) >= 20 else np.mean(volume)
            current_price = close[-1]
            current_volume = volume[-1]
            
            msb_detected = False
            msb_type = 'NONE'
            msb_price = 0.0
            choch_detected = False
            choch_type = 'NONE'
            
            # ===== Time-Decay Weighted Swing Points =====
            # Swing points gần đây có weight cao hơn (exponential decay)
            current_idx = len(df_window) - 1
            max_age = 50  # Max 50 phiên để xem xét
            
            weighted_highs = []
            for sh in swing_highs:
                age = current_idx - sh.index
                if age <= max_age:
                    weight = self._calculate_swing_weight(age)
                    weighted_highs.append((sh, weight))
            
            weighted_lows = []
            for sl in swing_lows:
                age = current_idx - sl.index
                if age <= max_age:
                    weight = self._calculate_swing_weight(age)
                    weighted_lows.append((sl, weight))
            
            # Volume surge threshold
            volume_surge = current_volume / avg_volume if avg_volume > 0 else 1
            
            # MSB Detection: Check BOTH directions, pick stronger evidence
            bull_msb_evidence = 0.0  # volume_surge / threshold ratio
            bull_msb_price = 0.0
            bear_msb_evidence = 0.0
            bear_msb_price = 0.0
            
            # MSB Bullish: Break above swing high với weighted priority
            if weighted_highs:
                best_high = max(weighted_highs, key=lambda x: x[1] * 0.7 + (x[0].price / current_price) * 0.3)
                sh, sh_weight = best_high
                bull_vol_threshold = 1.3 * sh_weight + 1.0 * (1 - sh_weight)
                if current_price > sh.price and volume_surge > bull_vol_threshold:
                    bull_msb_evidence = volume_surge / bull_vol_threshold
                    bull_msb_price = sh.price
            
            # MSB Bearish: Break below swing low (always checked, no bullish guard)
            if weighted_lows:
                best_low = max(weighted_lows, key=lambda x: x[1] * 0.7 + (x[0].price / current_price) * 0.3)
                sl, sl_weight = best_low
                bear_vol_threshold = 1.3 * sl_weight + 1.0 * (1 - sl_weight)
                if current_price < sl.price and volume_surge > bear_vol_threshold:
                    bear_msb_evidence = volume_surge / bear_vol_threshold
                    bear_msb_price = sl.price
            
            # Resolve: pick direction with stronger evidence ratio
            if bull_msb_evidence > 0 or bear_msb_evidence > 0:
                msb_detected = True
                if bear_msb_evidence > bull_msb_evidence:
                    msb_type = 'BEARISH'
                    msb_price = bear_msb_price
                else:
                    msb_type = 'BULLISH'
                    msb_price = bull_msb_price
            
            # CHoCH Detection (First sign of reversal)
            # Bullish to Bearish: Lower high followed by lower low
            # Bearish to Bullish: Higher low followed by higher high
            if len(swing_highs) >= 2 and len(swing_lows) >= 2:
                last_2_highs = sorted(swing_highs, key=lambda x: x.index)[-2:]
                last_2_lows = sorted(swing_lows, key=lambda x: x.index)[-2:]
                
                # Down to Up CHoCH (Higher highs + Higher lows)
                if (last_2_lows[-1].price > last_2_lows[-2].price and 
                    last_2_highs[-1].price > last_2_highs[-2].price):
                    choch_detected = True
                    choch_type = 'DOWN_TO_UP'
                
                # Up to Down CHoCH (Lower highs + Lower lows)
                elif (last_2_highs[-1].price < last_2_highs[-2].price and
                      last_2_lows[-1].price < last_2_lows[-2].price):
                    choch_detected = True
                    choch_type = 'UP_TO_DOWN'
            
            # Determine structure bias
            if msb_type == 'BULLISH' or choch_type == 'DOWN_TO_UP':
                structure_bias = 'BULLISH'
            elif msb_type == 'BEARISH' or choch_type == 'UP_TO_DOWN':
                structure_bias = 'BEARISH'
            else:
                structure_bias = 'NEUTRAL'
            
            # Compute structure_bias_confidence (0.0 - 1.0)
            structure_bias_confidence = 0.5  # baseline
            if msb_detected:
                structure_bias_confidence += 0.2
                # Volume surge bonus (capped at 0.15)
                structure_bias_confidence += min(0.15, max(0.0, (volume_surge - 1.0) * 0.1))
            if choch_detected:
                structure_bias_confidence += 0.15  # CHoCH alignment
            structure_bias_confidence = max(0.0, min(1.0, structure_bias_confidence))
            
            return StructureResult(
                swing_highs=swing_highs,
                swing_lows=swing_lows,
                msb_detected=msb_detected,
                msb_type=msb_type,
                msb_price=round(msb_price, 2),
                choch_detected=choch_detected,
                choch_type=choch_type,
                structure_bias=structure_bias,
                structure_bias_confidence=round(structure_bias_confidence, 3)
            )
            
        except Exception as e:
            self.logger.error(f"Lỗi detect Market Structure: {e}")
            return self._empty_structure_result()
    
    def _empty_structure_result(self) -> StructureResult:
        """Return empty StructureResult"""
        return StructureResult(
            swing_highs=[], swing_lows=[],
            msb_detected=False, msb_type='NONE', msb_price=0,
            choch_detected=False, choch_type='NONE',
            structure_bias='NEUTRAL',
            structure_bias_confidence=0.5
        )
    
    # =========================================================================
    # Fair Value Gap (FVG) Detection
    # =========================================================================
    
    def _is_fvg_mitigated(self, fvg: FVGZone, high: np.ndarray,
                           low: np.ndarray, total_bars: int) -> bool:
        """
        Check if an FVG has been mitigated by historical price action.
        
        A Bullish FVG is mitigated if any candle's Low has entered the zone
        since the FVG formed. A Bearish FVG is mitigated if any candle's High
        has entered the zone.
        
        CRITICAL: Scan starts from candle_idx + 2 (= i+3 in the original loop)
        to avoid off-by-one self-mitigation. candle_idx = i+1 (middle candle),
        so candle_idx + 1 = i+2 is the FORMATION candle whose Low/High defines
        the FVG boundary — scanning from there would always self-mitigate.
        
        Args:
            fvg: FVGZone to check
            high: Full high array from df_window
            low: Full low array from df_window
            total_bars: len(high)
            
        Returns:
            True if FVG has been mitigated (should be excluded)
        """
        # First candle AFTER the FVG triplet (i, i+1, i+2) has fully formed
        scan_start = fvg.candle_idx + 2  # = i + 3
        
        if fvg.type == 'BULLISH':
            # Bullish FVG zone: [price_low=high[i], price_high=low[i+2]]
            # Mitigated when any subsequent candle's low enters the zone
            for j in range(scan_start, total_bars):
                if low[j] <= fvg.price_high:
                    return True
        elif fvg.type == 'BEARISH':
            # Bearish FVG zone: [price_low=high[i+2], price_high=low[i]]
            # Mitigated when any subsequent candle's high enters the zone
            for j in range(scan_start, total_bars):
                if high[j] >= fvg.price_low:
                    return True
        return False
    
    def detect_fvg(self, df: pd.DataFrame, lookback: int = 30) -> List[FVGZone]:
        """
        Phát hiện Fair Value Gap (Imbalance) trong 30 phiên gần nhất
        
        Bullish FVG: Low[i+2] > High[i] (gap giữa nến 1 và nến 3 trong move tăng)
        Bearish FVG: High[i+2] < Low[i] (gap giữa nến 1 và nến 3 trong move giảm)
        
        Args:
            df: DataFrame OHLCV
            lookback: Số phiên để scan
            
        Returns:
            List[FVGZone] - Các FVG zones chưa được fill
        """
        if len(df) < lookback + 3:
            return []
        
        try:
            df_window = df.tail(lookback + 3).copy().reset_index(drop=True)
            high = df_window['High'].values.astype(float)
            low = df_window['Low'].values.astype(float)
            close = df_window['Close'].values.astype(float)
            volume = df_window['Volume'].values.astype(float)
            avg_volume = np.mean(volume)
            
            fvg_zones = []
            
            for i in range(len(high) - 2):
                # Bullish FVG: Nến 3 lên cao tạo gap với nến 1
                if low[i+2] > high[i]:
                    gap_size = low[i+2] - high[i]
                    avg_price = (high[i] + low[i+2]) / 2
                    gap_pct = gap_size / avg_price * 100 if avg_price > 0 else 0
                    
                    if gap_pct >= 0.3:  # Minimum 0.3% gap
                        vol_surge = volume[i+1] / avg_volume if avg_volume > 0 else 1
                        fvg_zones.append(FVGZone(
                            price_low=round(high[i], 2),
                            price_high=round(low[i+2], 2),
                            type='BULLISH',
                            strength=min(100, round(gap_pct * 10 + vol_surge * 15, 2)),
                            candle_idx=i+1
                        ))
                
                # Bearish FVG: Nến 3 xuống thấp tạo gap với nến 1
                if high[i+2] < low[i]:
                    gap_size = low[i] - high[i+2]
                    avg_price = (low[i] + high[i+2]) / 2
                    gap_pct = gap_size / avg_price * 100 if avg_price > 0 else 0
                    
                    if gap_pct >= 0.3:
                        vol_surge = volume[i+1] / avg_volume if avg_volume > 0 else 1
                        fvg_zones.append(FVGZone(
                            price_low=round(high[i+2], 2),
                            price_high=round(low[i], 2),
                            type='BEARISH',
                            strength=min(100, round(gap_pct * 10 + vol_surge * 15, 2)),
                            candle_idx=i+1
                        ))
            
            # Lọc FVG chưa được fill (historical mitigation check)
            # Scans all candles after FVG formation to detect if price
            # has ever entered the FVG zone — not just current price.
            total_bars = len(high)
            unfilled_fvg = []
            for fvg in fvg_zones:
                if not self._is_fvg_mitigated(fvg, high, low, total_bars):
                    unfilled_fvg.append(fvg)
            
            # Sort by strength and return top 5
            unfilled_fvg.sort(key=lambda x: x.strength, reverse=True)
            return unfilled_fvg[:5]
            
        except Exception as e:
            self.logger.error(f"Lỗi detect FVG: {e}")
            return []
    
    # =========================================================================
    # Liquidity Sweep Detection
    # =========================================================================
    
    def detect_liquidity_sweep(self, df: pd.DataFrame, 
                               swing_highs: List[SwingPoint],
                               swing_lows: List[SwingPoint]) -> LiquiditySweepResult:
        """
        Phát hiện Liquidity Sweep (Quét thanh khoản)
        
        Logic: Giá vượt qua swing high/low cũ một chút rồi rút chân nhanh + Volume đột biến.
        Đây là dấu hiệu của "stop hunt" trước khi đi đúng hướng.
        
        Args:
            df: DataFrame OHLCV
            swing_highs: List swing highs đã detect
            swing_lows: List swing lows đã detect
            
        Returns:
            LiquiditySweepResult
        """
        if len(df) < 3 or not swing_highs or not swing_lows:
            return self._empty_liquidity_sweep()
        
        try:
            high = df['High'].values.astype(float)
            low = df['Low'].values.astype(float)
            close = df['Close'].values.astype(float)
            volume = df['Volume'].values.astype(float)
            
            current_high = high[-1]
            current_low = low[-1]
            current_close = close[-1]
            current_volume = volume[-1]
            avg_volume = np.mean(volume[-20:]) if len(volume) >= 20 else np.mean(volume)
            volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
            
            # Tolerance: 0.5% fakeout zone
            tolerance = 0.005
            
            sweep_detected = False
            sweep_type = 'NONE'
            swept_level = 0.0
            confirmation = False
            confirmation_strength = 0.0
            
            # Check sweep low (stop hunt below swing low)
            for sl in swing_lows:
                level = sl.price
                # Swept below swing low then closed above
                if current_low < level * (1 - tolerance) and current_close > level:
                    if volume_ratio > 1.3:  # Volume surge
                        sweep_detected = True
                        sweep_type = 'STOP_HUNT_LOW'
                        swept_level = level
                        # Confirmation: Close near high of candle
                        candle_range = current_high - current_low
                        if candle_range > 0:
                            close_position = (current_close - current_low) / candle_range
                            confirmation = close_position > 0.6
                            confirmation_strength = min(1.0, max(0.0, (close_position - 0.4) / 0.6))
                        break
            
            # Check sweep high (stop hunt above swing high)
            if not sweep_detected:
                for sh in swing_highs:
                    level = sh.price
                    if current_high > level * (1 + tolerance) and current_close < level:
                        if volume_ratio > 1.3:
                            sweep_detected = True
                            sweep_type = 'STOP_HUNT_HIGH'
                            swept_level = level
                            candle_range = current_high - current_low
                            if candle_range > 0:
                                close_position = (current_close - current_low) / candle_range
                                confirmation = close_position < 0.4
                                confirmation_strength = min(1.0, max(0.0, (0.6 - close_position) / 0.6))
                            break
            
            return LiquiditySweepResult(
                sweep_detected=sweep_detected,
                sweep_type=sweep_type,
                swept_level=round(swept_level, 2),
                sweep_volume_ratio=round(volume_ratio, 2),
                confirmation=confirmation,
                confirmation_strength=round(confirmation_strength, 3)
            )
            
        except Exception as e:
            self.logger.error(f"Lỗi detect Liquidity Sweep: {e}")
            return self._empty_liquidity_sweep()
    
    def _empty_liquidity_sweep(self) -> LiquiditySweepResult:
        """Return empty LiquiditySweepResult"""
        return LiquiditySweepResult(
            sweep_detected=False, sweep_type='NONE', swept_level=0,
            sweep_volume_ratio=0, confirmation=False,
            confirmation_strength=0.0
        )
    
    # =========================================================================
    # Price Extension (Z-Score) - Anti-FOMO
    # =========================================================================
    
    def calculate_price_extension(self, df: pd.DataFrame,
                                   vp: VolumeProfileResult,
                                   sd: SupplyDemandResult,
                                   lookback: int = 20) -> PriceExtensionResult:
        """
        Tính Price Extension Z-Score để đo độ giãn giá
        
        Z-Score = (Current_Price - Reference_Level) / StdDev(Price, lookback)
        
        Interpretation:
        - Z > +2: Giá giãn quá xa trên reference → FOMO risk
        - -2 < Z < +2: Giá trong vùng bình thường
        - Z < -2: Giá giãn quá xa dưới reference → Oversold extreme
        
        Args:
            df: DataFrame OHLCV
            vp: VolumeProfileResult (POC, VAH, VAL)
            sd: SupplyDemandResult (Demand/Supply zones)
            lookback: Số phiên để tính StdDev (20 phiên ~ 1 tháng trading)
        
        Returns:
            PriceExtensionResult
        """
        try:
            if df is None or len(df) < lookback:
                return self._empty_price_extension()
            
            close = df['Close'].values.astype(float)
            current_price = close[-1]
            
            # Calculate StdDev từ lookback period
            price_window = close[-lookback:]
            price_std = float(np.std(price_window))
            
            # Guard against zero/very small StdDev (low volatility stocks)
            if price_std < current_price * 0.005:  # < 0.5% of price
                price_std = current_price * 0.005  # Floor at 0.5%
            
            # Calculate Z-scores for each reference level
            z_score_poc = 0.0
            z_score_vah = 0.0
            z_score_val = 0.0
            z_score_demand = 0.0
            z_score_supply = 0.0
            
            # POC Z-score
            if vp.poc > 0:
                z_score_poc = (current_price - vp.poc) / price_std
                z_score_poc = max(-3.5, min(3.5, z_score_poc))  # Clamp ±3.5
            
            # VAH Z-score
            if vp.vah > 0:
                z_score_vah = (current_price - vp.vah) / price_std
                z_score_vah = max(-3.5, min(3.5, z_score_vah))
            
            # VAL Z-score
            if vp.val > 0:
                z_score_val = (current_price - vp.val) / price_std
                z_score_val = max(-3.5, min(3.5, z_score_val))
            
            # Demand zone Z-score (nearest zone within 5% of price)
            if sd.demand_zones:
                for zone in sd.demand_zones:
                    zone_mid = (zone['price_low'] + zone['price_high']) / 2
                    if abs(current_price - zone_mid) / current_price < 0.05:
                        z_score_demand = (current_price - zone_mid) / price_std
                        z_score_demand = max(-3.5, min(3.5, z_score_demand))
                        break
            
            # Supply zone Z-score (nearest zone within 5% of price)
            if sd.supply_zones:
                for zone in sd.supply_zones:
                    zone_mid = (zone['price_low'] + zone['price_high']) / 2
                    if abs(current_price - zone_mid) / current_price < 0.05:
                        z_score_supply = (current_price - zone_mid) / price_std
                        z_score_supply = max(-3.5, min(3.5, z_score_supply))
                        break
            
            # Determine max extension and direction
            all_z_scores = [z_score_poc, z_score_vah, z_score_val]
            max_positive = max(0, max(all_z_scores))
            max_negative = min(0, min(all_z_scores))
            
            if abs(max_positive) >= abs(max_negative):
                max_extension = max_positive
                extension_direction = 'UPSIDE' if max_positive > 0.5 else 'NEUTRAL'
            else:
                max_extension = max_negative
                extension_direction = 'DOWNSIDE' if max_negative < -0.5 else 'NEUTRAL'
            
            return PriceExtensionResult(
                z_score_poc=round(z_score_poc, 3),
                z_score_vah=round(z_score_vah, 3),
                z_score_val=round(z_score_val, 3),
                z_score_demand=round(z_score_demand, 3),
                z_score_supply=round(z_score_supply, 3),
                max_extension=round(max_extension, 3),
                extension_direction=extension_direction,
                price_std=round(price_std, 4)
            )
            
        except Exception as e:
            self.logger.error(f"Lỗi calculate Price Extension: {e}")
            return self._empty_price_extension()
    
    def _empty_price_extension(self) -> PriceExtensionResult:
        """Return empty PriceExtensionResult"""
        return PriceExtensionResult(
            z_score_poc=0, z_score_vah=0, z_score_val=0,
            z_score_demand=0, z_score_supply=0,
            max_extension=0, extension_direction='NEUTRAL', price_std=0
        )
    
    # =========================================================================
    # VCP (Volatility Contraction Pattern) Detection - Mark Minervini
    # =========================================================================
    
    def detect_vcp(self, df: pd.DataFrame, lookback: int = 60) -> VCPResult:
        """
        Phát hiện VCP (Volatility Contraction Pattern)
        
        Logic (REFACTORED với scipy.signal.find_peaks):
        1. Dùng find_peaks để tìm swing highs/lows chính xác
        2. Tính depth theo từng cặp (Swing High - Swing Low) thay vì từ base_high
        3. Kiểm tra depth giảm dần (T1 > T2 > T3...)
        4. Tính tightness_last_contraction - "yên bình trước cơn bão"
        5. Kiểm tra volume "khô dần"
        
        Args:
            df: DataFrame OHLCV
            lookback: Số phiên để scan (default 60)
            
        Returns:
            VCPResult với detection status, tightness và confidence
        """
        if len(df) < lookback:
            return self._empty_vcp()
        
        try:
            df_window = df.tail(lookback).copy().reset_index(drop=True)
            high = df_window['High'].values.astype(float)
            low = df_window['Low'].values.astype(float)
            close = df_window['Close'].values.astype(float)
            volume = df_window['Volume'].values.astype(float)
            
            # ===== STEP 1: Tìm Swing Points bằng scipy.signal.find_peaks =====
            # Tính prominence dựa trên average range
            avg_range = np.mean(high - low)
            prominence_val = max(avg_range * 0.5, np.mean(high) * 0.01)  # Min 1% of price
            
            # Swing Highs: local maxima
            peak_indices, peak_props = find_peaks(
                high, 
                distance=3,  # Ít nhất 3 nến giữa các peaks
                prominence=prominence_val
            )
            
            # Swing Lows: local minima (đảo dấu để dùng find_peaks)
            trough_indices, trough_props = find_peaks(
                -low,  # Đảo dấu để tìm local minima
                distance=3,
                prominence=prominence_val
            )
            
            # Cần ít nhất 2 swing highs và 2 swing lows để hình thành VCP
            if len(peak_indices) < 2 or len(trough_indices) < 2:
                return self._empty_vcp()
            
            # ===== STEP 2: Tính Depth theo từng cặp (Swing High → Swing Low) =====
            contraction_depths = []
            swing_pairs = []  # [(swing_high_idx, swing_low_idx, depth), ...]
            
            for trough_idx in trough_indices:
                # Tìm swing high GẦN NHẤT TRƯỚC trough_idx
                prior_peaks = [p for p in peak_indices if p < trough_idx]
                if prior_peaks:
                    swing_high_idx = prior_peaks[-1]  # Swing high gần nhất
                    swing_high_price = high[swing_high_idx]
                    swing_low_price = low[trough_idx]
                    
                    # Depth = (Swing High - Swing Low) / Swing High * 100%
                    if swing_high_price > 0:
                        depth = (swing_high_price - swing_low_price) / swing_high_price * 100
                        contraction_depths.append(depth)
                        swing_pairs.append((swing_high_idx, trough_idx, depth))
            
            if len(contraction_depths) < 2:
                return self._empty_vcp()
            
            # ===== STEP 3: Kiểm tra Depth giảm dần (VCP core condition) =====
            # ATR-normalized tolerance: High volatility stocks có tolerance cao hơn
            atr = self._calculate_atr(df_window)
            avg_price = np.mean(close)
            atr_pct = atr / avg_price * 100 if avg_price > 0 else 2.0
            
            # Minervini: depth PHẢI giảm dần nghiêm ngặt
            # Noise margin chỉ cho phép sai số đo lường nhỏ TRONG HƯỚNG GIẢM
            # Scales: low vol (atr_pct=1%) → 0.5%, high vol (atr_pct=5%) → 2%
            noise_pct = min(0.02, max(0.005, atr_pct * 0.005))
            
            valid_contractions = 1  # Bắt đầu với 1 (contraction đầu tiên)
            first_depth = contraction_depths[0]
            
            for i in range(1, len(contraction_depths)):
                prev_depth = contraction_depths[i-1]
                curr_depth = contraction_depths[i]
                # Per-step: allow tiny noise, reject real increase
                per_step_ok = curr_depth <= prev_depth * (1.0 + noise_pct)
                # Anchor: no contraction can exceed first depth (prevents cumulative creep)
                # E.g. [10, 10.1, 10.2] → step1 OK (noise) but 10.2 > 10.0 → rejected
                anchored_ok = curr_depth <= first_depth
                if per_step_ok and anchored_ok:
                    valid_contractions += 1
                else:
                    break  # Ngừng đếm khi không còn giảm dần
            
            num_contractions = valid_contractions
            
            if num_contractions < 2:
                return self._empty_vcp()
            
            # ===== STEP 4: Tính tightness_last_contraction =====
            # Độ biến động của đợt thu hẹp cuối = % range từ swing high cuối đến hiện tại
            tightness_last = 100.0  # Default cao (không tight)
            
            if len(peak_indices) >= 1:
                last_swing_high_idx = peak_indices[-1]
                
                # Segment từ swing high cuối đến hiện tại
                if last_swing_high_idx < len(df_window) - 2:
                    last_segment_high = np.max(high[last_swing_high_idx:])
                    last_segment_low = np.min(low[last_swing_high_idx:])
                    
                    if last_segment_low > 0:
                        tightness_last = (last_segment_high - last_segment_low) / last_segment_low * 100
            
            # ===== STEP 5: Volume Dry-Up Analysis (Per-Contraction — Minervini) =====
            volume_dry_up = 0.0
            if len(swing_pairs) >= 2:
                # Measure average volume within each contraction period
                contraction_volumes = []
                for sh_idx, sl_idx, _ in swing_pairs:
                    start = min(sh_idx, sl_idx)
                    end = max(sh_idx, sl_idx) + 1
                    if end > start:
                        contraction_volumes.append(float(np.mean(volume[start:end])))
                
                # Score progressive decline across contractions
                if len(contraction_volumes) >= 2 and contraction_volumes[0] > 0:
                    vol_decline_pct = (contraction_volumes[0] - contraction_volumes[-1]) / contraction_volumes[0] * 100
                    volume_dry_up = min(100, max(0, vol_decline_pct * 2))
            else:
                # Fallback to simple split if no valid swing pairs
                mid_point = len(volume) // 2
                vol_first_half = np.mean(volume[:mid_point])
                vol_second_half = np.mean(volume[mid_point:])
                if vol_first_half > 0:
                    vol_decline_pct = (vol_first_half - vol_second_half) / vol_first_half * 100
                    volume_dry_up = min(100, max(0, vol_decline_pct * 2))
            
            # Pivot price = highest high trong 5 phiên gần nhất
            pivot_price = float(np.max(high[-5:]))
            current_price = close[-1]
            
            # ===== STEP 6: Confidence Calculation =====
            confidence = 0.0
            
            # Factor 1: Số contractions (max 30 points)
            confidence += min(30, num_contractions * 10)
            
            # Factor 2: Depth giảm dần rõ ràng (max 25 points)
            if len(contraction_depths) >= 2:
                depth_reduction = (contraction_depths[0] - contraction_depths[-1]) / max(contraction_depths[0], 1) * 100
                confidence += min(25, max(0, depth_reduction * 0.4))
            
            # Factor 3: Volume dry-up (max 20 points)
            confidence += volume_dry_up * 0.20
            
            # Factor 4: Giá gần pivot (max 10 points)
            distance_to_pivot = abs(pivot_price - current_price) / max(pivot_price, 1) * 100
            if distance_to_pivot <= 5:
                confidence += max(0, 10 - distance_to_pivot * 2)
            
            # Factor 5: Tightness đợt cuối (max 15 points) - BONUS MỚI
            # Minervini tìm kiếm tightness < 5% trước breakout
            if tightness_last <= 5.0:
                confidence += 15  # Cực tight = max bonus
            elif tightness_last <= 8.0:
                confidence += 10  # Khá tight
            elif tightness_last <= 12.0:
                confidence += 5   # Acceptable
            # > 12% không có bonus
            
            # ===== VCP Detection Result =====
            detected = num_contractions >= 2 and confidence >= 40
            
            return VCPResult(
                detected=detected,
                num_contractions=num_contractions,
                contraction_depths=contraction_depths[:4],  # Max 4 contractions
                volume_dry_up=round(volume_dry_up, 2),
                pivot_price=round(pivot_price, 2),
                confidence=round(min(100, confidence), 2),
                tightness_last_contraction=round(tightness_last, 2)
            )
            
        except Exception as e:
            self.logger.debug(f"Lỗi detect VCP: {e}")
            return self._empty_vcp()
    
    def _empty_vcp(self) -> VCPResult:
        """Return empty VCPResult"""
        return VCPResult(
            detected=False, num_contractions=0, contraction_depths=[],
            volume_dry_up=0, pivot_price=0, confidence=0,
            tightness_last_contraction=0
        )

    
    # =========================================================================
    # Pocket Pivot Detection - Chris Kacher
    # =========================================================================
    
    def detect_pocket_pivot(self, df: pd.DataFrame, lookback: int = 10) -> PocketPivotResult:
        """
        Phát hiện Pocket Pivot - điểm mua sớm trong nền giá
        
        Logic (Chris Kacher):
        1. Volume hôm nay > Max volume của tất cả down-days trong 10 phiên trước
        2. Giá đóng cửa phải tăng so với phiên trước
        3. Giá đang trong base (không quá extended)
        4. Không có volume spike quá lớn trong 10 phiên trước
        
        Args:
            df: DataFrame OHLCV
            lookback: Số phiên để check down-day volume (default 10)
            
        Returns:
            PocketPivotResult với detection status
        """
        if len(df) < lookback + 5:
            return self._empty_pocket_pivot()
        
        try:
            df_window = df.tail(lookback + 1).copy().reset_index(drop=True)
            close = df_window['Close'].values.astype(float)
            volume = df_window['Volume'].values.astype(float)
            
            current_close = close[-1]
            prev_close = close[-2]
            current_volume = volume[-1]
            
            # Condition 1: Giá đóng tăng so với phiên trước
            price_up = current_close > prev_close
            
            if not price_up:
                return self._empty_pocket_pivot()
            
            # Tìm max volume của down-days trong lookback period (không bao gồm hôm nay)
            down_volumes = []
            for i in range(len(close) - 2):  # Không bao gồm hôm nay và hôm qua
                if close[i+1] < close[i]:  # Down day
                    down_volumes.append(volume[i+1])
            
            if not down_volumes:
                # Không có down-day nào → rare case
                max_down_volume = np.mean(volume[:-1])
            else:
                max_down_volume = max(down_volumes)
            
            # Condition 2: Current volume > Max down-day volume
            volume_vs_down_max = current_volume / max_down_volume if max_down_volume > 0 else 0
            volume_trigger = volume_vs_down_max > 1.0
            
            # Condition 3: Check if in base (không quá extended)
            # Sử dụng 20-period data để check với ATR-normalized thresholds
            df_base = df.tail(30).copy()
            close_30 = df_base['Close'].values.astype(float)
            high_30 = df_base['High'].values.astype(float)
            low_30 = df_base['Low'].values.astype(float)
            
            # ATR-based dynamic thresholds
            atr = self._calculate_atr(df)
            atr_pct = atr / current_close * 100 if current_close > 0 else 2.0
            
            # Extension threshold: 10-20% scaled by volatility
            # Low vol stock (atr_pct=1%): threshold = 10 + 1*2.5 = 12.5%
            # High vol stock (atr_pct=4%): threshold = 10 + 4*2.5 = 20%
            extension_threshold = 10 + min(10, atr_pct * 2.5)
            
            # Base depth threshold: 20-45% scaled by volatility
            # Low vol stock (atr_pct=1%): threshold = 20 + 1*5 = 25%
            # High vol stock (atr_pct=4%): threshold = 20 + 4*5 = 40%
            base_depth_threshold = 20 + min(25, atr_pct * 5)
            
            base_low = np.min(low_30[-20:])  # Use Low (not Close) for true base bottom
            base_high = np.max(high_30[-20:])
            
            if base_low > 0:
                base_depth_pct = (base_high - base_low) / base_low * 100
                extension_from_low = (current_close - base_low) / base_low * 100
                in_base = extension_from_low <= extension_threshold and base_depth_pct <= base_depth_threshold
            else:
                base_depth_pct = 0
                in_base = False
            
            # Condition 4: Không có volume spike quá lớn gần đây (tránh climax)
            avg_volume_10 = np.mean(volume[:-1])
            no_recent_climax = all(v < avg_volume_10 * 3 for v in volume[-5:-1])  # 5 phiên gần nhất
            
            # Confidence calculation
            confidence = 0.0
            
            if volume_trigger:
                # Volume ratio contribution (max 40)
                confidence += min(40, volume_vs_down_max * 20)
            
            if in_base:
                # In base contribution (max 30)
                confidence += 30
            
            if no_recent_climax:
                # No climax contribution (max 20)
                confidence += 20
            
            # Price change contribution (max 10)
            price_change = (current_close - prev_close) / prev_close * 100 if prev_close > 0 else 0
            confidence += min(10, price_change * 3)
            
            # Pocket Pivot detected
            detected = volume_trigger and in_base and confidence >= 50
            
            return PocketPivotResult(
                detected=detected,
                volume_vs_down_max=round(volume_vs_down_max, 2),
                in_base=in_base,
                base_depth_pct=round(base_depth_pct, 2),
                confidence=round(min(100, confidence), 2)
            )
            
        except Exception as e:
            self.logger.debug(f"Lỗi detect Pocket Pivot: {e}")
            return self._empty_pocket_pivot()
    
    def _empty_pocket_pivot(self) -> PocketPivotResult:
        """Return empty PocketPivotResult"""
        return PocketPivotResult(
            detected=False, volume_vs_down_max=0, in_base=False,
            base_depth_pct=0, confidence=0
        )

    # =========================================================================
    # Stage Analysis - Stan Weinstein's Method
    # =========================================================================
    
    def detect_stage(self, indicators: Dict, 
                     atr_pct: float = 2.0,
                     previous_result: Optional[StageAnalysisResult] = None,
                     min_confirmation_days: int = 3) -> StageAnalysisResult:
        """
        Phát hiện Stage theo Stan Weinstein với Whipsaw Prevention
        
        Stage 1 (BASING): MA slope phẳng, giá gần MA
        Stage 2 (ADVANCING): MA slope dương, giá > MA
        Stage 3 (TOPPING): MA slope giảm, giá gần MA
        Stage 4 (DECLINING): MA slope âm, giá < MA
        
        Whipsaw Prevention:
        - Volatility-adjusted thresholds (dựa trên ATR%)
        - Probability-based transitions (smooth_step thay vì hard threshold)
        - Hysteresis (cần confidence cao hơn để chuyển stage)
        - Confirmation period (stage chỉ confirmed sau N ngày)
        
        Args:
            indicators: Dict từ TechnicalIndicators.calculate_all_indicators()
            atr_pct: ATR percentage để adjust thresholds (default 2.0)
            previous_result: Result từ lần tính trước (cho confirmation logic)
            min_confirmation_days: Số ngày cần để confirm stage (default 3)
        
        Returns:
            StageAnalysisResult với stage, confidence, và whipsaw prevention fields
        """
        # === EXTRACT INDICATORS ===
        ma_slope = indicators.get('sma_150_slope', 0) or 0
        price_vs_ma_pct = indicators.get('price_vs_ma_150_pct', 0) or 0
        sma_150 = indicators.get('sma_150', 0) or 0
        bb_width_pct = indicators.get('bb_width_pct', 0) or 0
        
        # === EXTRACT ADDITIONAL CONTEXT (Fixes #2, #4, #5) ===
        price_pos_52w = indicators.get('price_position_52w', 50) or 50
        poc_slope_val = indicators.get('poc_slope', 0) or 0
        rsi_div = indicators.get('rsi_divergence', None)
        obv_slope_val = indicators.get('obv_slope', 0) or 0
        
        # === EARLY RETURN IF INSUFFICIENT DATA ===
        if sma_150 == 0:
            return StageAnalysisResult(
                stage=0, stage_name='UNKNOWN', sub_stage='UNKNOWN',
                confidence=0, ma_slope=0, price_vs_ma_pct=0,
                transition_signal='INSUFFICIENT_DATA', duration_estimate=0,
                raw_stage=0, confirmed=False, confirmation_days=0, stage_probabilities=None
            )
        
        # === VOLATILITY-ADJUSTED THRESHOLDS ===
        slope_flat = volatility_adjusted_threshold(0.1, atr_pct, sensitivity=0.025)
        slope_strong = volatility_adjusted_threshold(0.3, atr_pct, sensitivity=0.05)
        price_near_ma = volatility_adjusted_threshold(5.0, atr_pct, sensitivity=1.5)
        price_extended = volatility_adjusted_threshold(15.0, atr_pct, sensitivity=3.0)
        # Ambiguous zone buffer scales with volatility: atr_pct=2% → +2, 4% → +3, capped +5
        ambiguous_buffer = min(5.0, 2.0 + max(0.0, (atr_pct - 2.0) * 0.5))
        
        # === CALCULATE STAGE PROBABILITIES ===
        stage_probs = calculate_stage_probability(ma_slope, price_vs_ma_pct, atr_pct,
                                                   poc_slope=poc_slope_val)
        
        # === DETERMINE RAW STAGE (before hysteresis) ===
        raw_stage = 0
        stage_name = 'UNKNOWN'
        sub_stage = 'UNKNOWN'
        confidence = 0.0
        transition_signal = ''
        duration_estimate = 0
        
        # Find stage with highest probability
        max_prob_stage = max(stage_probs, key=stage_probs.get)
        max_prob = stage_probs[max_prob_stage]
        
        # Previous stage context for disambiguation (Fix #3)
        prev_stage = previous_result.stage if previous_result else 0
        
        # ----- Stage 4: DECLINING (unambiguous) -----
        if ma_slope < -slope_flat and price_vs_ma_pct < 0:
            raw_stage = 4
            stage_name = 'DECLINING'
            
            confidence = max(50, min(95, stage_probs[4] * 100))
            
            if ma_slope < -slope_strong:
                sub_stage = 'ACCELERATING'
                confidence = min(95, confidence + 10)
            elif price_vs_ma_pct < -price_extended:
                sub_stage = 'OVERSOLD'
                transition_signal = 'STAGE_1_POTENTIAL'
            else:
                sub_stage = 'EARLY'
            
            duration_estimate = 30
        
        # ----- Stage 2: ADVANCING (unambiguous) -----
        elif ma_slope > slope_flat and price_vs_ma_pct > 0:
            raw_stage = 2
            stage_name = 'ADVANCING'
            
            confidence = max(55, min(95, stage_probs[2] * 100))
            
            if ma_slope > slope_strong and price_vs_ma_pct > 10:
                sub_stage = 'STRONG'
                confidence = min(95, confidence + 10)
            elif ma_slope > slope_strong:
                sub_stage = 'ACCELERATING'
            elif price_vs_ma_pct > price_extended:
                sub_stage = 'EXTENDED'
                transition_signal = 'STAGE_3_WARNING'
            elif ma_slope < 0.15:
                sub_stage = 'LATE'
                transition_signal = 'STAGE_3_APPROACHING'
            else:
                sub_stage = 'EARLY'
            
            duration_estimate = 60
        
        # ----- AMBIGUOUS ZONE: Stage 1 vs Stage 3 (Fixes #1, #2, #3, #4, #5) -----
        # Flat MA + price near MA: could be BASING (bottom) or TOPPING (top)
        # Use multi-factor scoring to disambiguate
        elif abs(ma_slope) <= slope_flat and abs(price_vs_ma_pct) <= price_near_ma + ambiguous_buffer:
            
            # --- Scoring system for Stage 1 (BASING) vs Stage 3 (TOPPING) ---
            stage_1_score = 0
            stage_3_score = 0
            
            # Factor 1: Price height context (strongest signal, Fix #2)
            # Low prices = accumulation territory, high prices = distribution territory
            if price_pos_52w < 25:
                stage_1_score += 35    # Near 52w low → strongly basing
            elif price_pos_52w < 40:
                stage_1_score += 20    # Lower range → likely basing
            elif price_pos_52w > 75:
                stage_3_score += 35    # Near 52w high → strongly topping
            elif price_pos_52w > 60:
                stage_3_score += 20    # Upper range → likely topping
            # 40-60: neutral, let secondary signals decide
            
            # Factor 2: Previous stage context (Fix #3 — Weinstein cycle order)
            # Natural cycle: 1→2→3→4→1. Coming from Stage 2 means topping likely.
            if prev_stage == 2:
                stage_3_score += 15    # Was advancing → now topping
            elif prev_stage == 4:
                stage_1_score += 15    # Was declining → now basing
            elif prev_stage == 3:
                stage_3_score += 5     # Still topping (continuity)
            elif prev_stage == 1:
                stage_1_score += 5     # Still basing (continuity)
            
            # Factor 3: POC Slope (Fix #4)
            # Rising POC = volume concentrating higher = accumulation
            # Falling POC = volume concentrating lower = distribution
            if poc_slope_val > 0.02:
                stage_1_score += 10
            elif poc_slope_val < -0.02:
                stage_3_score += 10
            
            # Factor 4: OBV character (Fix #5)
            # Rising OBV = smart money accumulating, Falling OBV = distributing
            if obv_slope_val > 0.5:
                stage_1_score += 8
            elif obv_slope_val < -0.5:
                stage_3_score += 8
            
            # Factor 5: RSI Divergence (Fix #4)
            # Bullish divergence at bottom = accumulation confirmation
            # Bearish divergence at top = distribution confirmation
            if rsi_div == 'BULLISH_DIVERGENCE':
                stage_1_score += 10
            elif rsi_div == 'BEARISH_DIVERGENCE':
                stage_3_score += 10
            
            # --- Determine Stage based on scores ---
            if stage_3_score > stage_1_score:
                raw_stage = 3
                stage_name = 'TOPPING'
                
                confidence = max(50, min(90, stage_probs[3] * 100))
                # Boost confidence by score margin
                score_margin = stage_3_score - stage_1_score
                confidence = min(90, confidence + min(15, score_margin * 0.5))
                
                if ma_slope < 0 and price_vs_ma_pct < 0:
                    sub_stage = 'LATE'
                    transition_signal = 'STAGE_4_IMMINENT'
                    confidence = min(90, confidence + 10)
                elif ma_slope < 0.05:
                    sub_stage = 'DISTRIBUTION'
                else:
                    sub_stage = 'EARLY'
                
                duration_estimate = 25
            else:
                raw_stage = 1
                stage_name = 'BASING'
                
                confidence = max(50, min(90, stage_probs[1] * 100))
                # Boost confidence by score margin
                score_margin = stage_1_score - stage_3_score
                confidence = min(90, confidence + min(15, score_margin * 0.5))
                
                if ma_slope > 0.05 and price_vs_ma_pct > 0:
                    sub_stage = 'LATE'
                    transition_signal = 'STAGE_2_EMERGING'
                    confidence = min(90, confidence + 10)
                elif bb_width_pct < 15:
                    sub_stage = 'TIGHT'
                else:
                    sub_stage = 'EARLY'
                
                duration_estimate = 40
        
        # ----- Edge Cases -----
        else:
            if price_vs_ma_pct > 0 and ma_slope < 0:
                raw_stage = 3
                stage_name = 'TOPPING'
                sub_stage = 'EARLY'
                confidence = max(45, stage_probs[3] * 100)
                transition_signal = 'STAGE_3_WARNING'
            elif price_vs_ma_pct < 0 and ma_slope > 0:
                raw_stage = 1
                stage_name = 'BASING'
                sub_stage = 'RECOVERY'
                confidence = max(45, stage_probs[1] * 100)
                transition_signal = 'STAGE_2_POTENTIAL'
            else:
                raw_stage = max_prob_stage if max_prob > 0.3 else 0
                stage_name = {1: 'BASING', 2: 'ADVANCING', 3: 'TOPPING', 4: 'DECLINING'}.get(raw_stage, 'UNKNOWN')
                sub_stage = 'MIXED'
                confidence = max(35, max_prob * 100)
            
            duration_estimate = 20
        
        # === APPLY HYSTERESIS ===
        previous_stage = previous_result.stage if previous_result else 0
        previous_confirmed = previous_result.confirmed if previous_result else False
        
        final_stage, did_switch, switch_reason = stage_with_hysteresis(
            raw_stage=raw_stage,
            previous_stage=previous_stage,
            confidence=confidence,
            previous_confirmed=previous_confirmed
        )
        
        # Update stage_name if hysteresis changed the stage
        if final_stage != raw_stage and final_stage in [1, 2, 3, 4]:
            stage_name = {1: 'BASING', 2: 'ADVANCING', 3: 'TOPPING', 4: 'DECLINING'}[final_stage]
            # Keep sub_stage from previous if not switching
            if previous_result:
                sub_stage = previous_result.sub_stage
        
        # === CONFIRMATION LOGIC ===
        if previous_result and final_stage == previous_result.stage:
            # Same stage as before → increment confirmation_days
            confirmation_days = previous_result.confirmation_days + 1
        else:
            # Stage changed → reset
            confirmation_days = 1
        
        confirmed = confirmation_days >= min_confirmation_days
        
        return StageAnalysisResult(
            stage=final_stage,
            stage_name=stage_name,
            sub_stage=sub_stage,
            confidence=round(confidence, 1),
            ma_slope=round(ma_slope, 3),
            price_vs_ma_pct=round(price_vs_ma_pct, 2),
            transition_signal=transition_signal,
            duration_estimate=duration_estimate,
            raw_stage=raw_stage,
            confirmed=confirmed,
            confirmation_days=confirmation_days,
            stage_probabilities=stage_probs
        )
    
    def _empty_stage_result(self) -> StageAnalysisResult:
        """Return empty StageAnalysisResult"""
        return StageAnalysisResult(
            stage=0, stage_name='UNKNOWN', sub_stage='UNKNOWN',
            confidence=0, ma_slope=0, price_vs_ma_pct=0,
            transition_signal='', duration_estimate=0,
            raw_stage=0, confirmed=False, confirmation_days=0, stage_probabilities=None
        )


    def analyze(self, df: pd.DataFrame, indicators: Optional[Dict] = None) -> Dict:
        """
        Main entry point - Phân tích toàn bộ Market Structure
        
        Args:
            df: DataFrame OHLCV
            indicators: Optional dict từ TechnicalIndicators (để dùng cho Stage Analysis)
            
        Returns:
            Dict với tất cả metrics để inject vào indicators
        """
        result = {}
        
        if df is None or len(df) < 50:
            return result
        
        try:
            # === EXISTING: Volume Profile (with Triangle Distribution) ===
            vp = self.calculate_volume_profile(df)
            result['poc'] = vp.poc
            result['poc_slope'] = vp.poc_slope
            result['vah'] = vp.vah
            result['val'] = vp.val
            result['lvn_zones'] = vp.lvn_zones
            result['lvn_count'] = len(vp.lvn_zones)
            
            # === EXISTING: Supply/Demand Zones ===
            sd = self.detect_supply_demand_zones(df)
            result['demand_zones_count'] = len(sd.demand_zones)
            result['supply_zones_count'] = len(sd.supply_zones)
            result['current_zone'] = sd.current_zone
            result['zone_strength'] = sd.zone_strength  # Normalized 0-1 zone strength
            zone_test_score = sd.zone_test_score  # Sẽ được enhance bởi liquidity sweep
            
            # === NEW: Market Structure (MSB/CHoCH) ===
            struct = self.detect_market_structure(df)
            result['msb_detected'] = struct.msb_detected
            result['msb_type'] = struct.msb_type
            result['msb_price'] = struct.msb_price
            result['choch_detected'] = struct.choch_detected
            result['choch_type'] = struct.choch_type
            result['structure_bias'] = struct.structure_bias
            result['structure_bias_confidence'] = struct.structure_bias_confidence
            
            # === NEW: Swing Lows for Higher Lows Pattern Detection ===
            # Serialize swing_lows as list of dicts for indicators
            result['swing_lows'] = [
                {'price': sl.price, 'index': sl.index, 'volume': sl.volume}
                for sl in struct.swing_lows
            ]
            
            # === Raw SwingPoint objects for Fibonacci calculation ===
            # Prefix '_' = internal use only (not serialized to DB/JSON)
            result['_swing_highs_raw'] = struct.swing_highs  # List[SwingPoint]
            result['_swing_lows_raw'] = struct.swing_lows     # List[SwingPoint]
            
            # === NEW: Fair Value Gap ===
            fvg_zones = self.detect_fvg(df)
            result['fvg_zones'] = fvg_zones
            result['fvg_count'] = len(fvg_zones)
            
            # Calculate FVG-Demand zone overlap bonus
            fvg_demand_overlap = 0
            for demand in sd.demand_zones:
                for fvg in fvg_zones:
                    if fvg.type == 'BULLISH':
                        if (demand['price_low'] <= fvg.price_high and 
                            demand['price_high'] >= fvg.price_low):
                            fvg_demand_overlap += 15
                            break
            result['fvg_zone_overlap_bonus'] = min(30, fvg_demand_overlap)
            
            # === NEW: Liquidity Sweep ===
            sweep = self.detect_liquidity_sweep(df, struct.swing_highs, struct.swing_lows)
            result['sweep_detected'] = sweep.sweep_detected
            result['sweep_type'] = sweep.sweep_type
            result['swept_level'] = sweep.swept_level
            result['sweep_volume_ratio'] = sweep.sweep_volume_ratio
            result['sweep_confirmed'] = sweep.confirmation
            result['sweep_confirmation_strength'] = sweep.confirmation_strength
            
            # === ENHANCED zone_test_score với Liquidity Sweep ===
            if sweep.sweep_detected and sweep.confirmation:
                if sweep.sweep_type == 'STOP_HUNT_LOW' and sd.current_zone == 'DEMAND':
                    zone_test_score = min(100, zone_test_score + 20)
                elif sweep.sweep_type == 'STOP_HUNT_HIGH' and sd.current_zone == 'SUPPLY':
                    zone_test_score = max(0, zone_test_score - 20)
            
            result['zone_test_score'] = round(zone_test_score, 2)
            
            # Price position relative to Value Area
            current_price = df['Close'].iloc[-1]
            if vp.vah > 0 and vp.val > 0:
                if current_price > vp.vah:
                    result['price_vs_va'] = 'ABOVE_VA'
                elif current_price < vp.val:
                    result['price_vs_va'] = 'BELOW_VA'
                else:
                    result['price_vs_va'] = 'INSIDE_VA'
            else:
                result['price_vs_va'] = 'UNKNOWN'
            
            # === NEW: Price Extension Z-Score (Anti-FOMO) ===
            pe = self.calculate_price_extension(df, vp, sd)
            result['z_score_poc'] = pe.z_score_poc
            result['z_score_vah'] = pe.z_score_vah
            result['z_score_val'] = pe.z_score_val
            result['z_score_demand'] = pe.z_score_demand
            result['z_score_supply'] = pe.z_score_supply
            result['max_extension'] = pe.max_extension
            result['extension_direction'] = pe.extension_direction
            result['price_std'] = pe.price_std
            
            # === NEW: VCP (Volatility Contraction Pattern) Detection ===
            vcp = self.detect_vcp(df)
            result['vcp_detected'] = vcp.detected
            result['vcp_num_contractions'] = vcp.num_contractions
            result['vcp_volume_dry_up'] = vcp.volume_dry_up
            result['vcp_pivot_price'] = vcp.pivot_price
            result['vcp_confidence'] = vcp.confidence
            result['vcp_tightness_last'] = vcp.tightness_last_contraction  # NEW: Tightness Filter

            
            # === NEW: Pocket Pivot Detection ===
            pp = self.detect_pocket_pivot(df)
            result['pocket_pivot_detected'] = pp.detected
            result['pocket_pivot_volume_ratio'] = pp.volume_vs_down_max
            result['pocket_pivot_in_base'] = pp.in_base
            result['pocket_pivot_confidence'] = pp.confidence
            
            # === NEW: Stage Analysis (Stan Weinstein) ===
            if indicators:
                atr_pct = indicators.get('atr_pct', 2.0) or 2.0
                
                # Build previous_result from indicators (loaded from DB in screener.py)
                previous_result = None
                previous_stage = indicators.get('previous_stage', 0) or 0
                if previous_stage > 0:
                    previous_result = StageAnalysisResult(
                        stage=previous_stage,
                        stage_name={1: 'BASING', 2: 'ADVANCING', 3: 'TOPPING', 4: 'DECLINING'}.get(previous_stage, 'UNKNOWN'),
                        sub_stage='UNKNOWN',  # Not critical for hysteresis
                        confidence=indicators.get('stage_confidence', 50) or 50,
                        ma_slope=0,
                        price_vs_ma_pct=0,
                        transition_signal='',
                        duration_estimate=0,
                        raw_stage=previous_stage,
                        confirmed=indicators.get('stage_confirmed', False) or False,
                        confirmation_days=indicators.get('stage_confirmation_days', 0) or 0,
                        stage_probabilities=None
                    )
                
                stage_result = self.detect_stage(indicators, atr_pct=atr_pct, previous_result=previous_result)
                result['stage'] = stage_result.stage
                result['stage_name'] = stage_result.stage_name
                result['stage_sub'] = stage_result.sub_stage
                result['stage_confidence'] = stage_result.confidence
                result['stage_ma_slope'] = stage_result.ma_slope
                result['stage_price_vs_ma'] = stage_result.price_vs_ma_pct
                result['stage_transition_signal'] = stage_result.transition_signal
                # NEW: Whipsaw prevention fields
                result['stage_confirmed'] = stage_result.confirmed
                result['stage_confirmation_days'] = stage_result.confirmation_days
                result['stage_raw'] = stage_result.raw_stage
                result['stage_probabilities'] = stage_result.stage_probabilities
            else:
                result['stage'] = 0
                result['stage_name'] = 'UNKNOWN'
                result['stage_sub'] = 'NO_INDICATORS'
                result['stage_confidence'] = 0
                result['stage_ma_slope'] = 0
                result['stage_price_vs_ma'] = 0
                result['stage_transition_signal'] = ''
                result['stage_confirmed'] = False
                result['stage_confirmation_days'] = 0
                result['stage_raw'] = 0
                result['stage_probabilities'] = None
            
            self.logger.debug(
                f"Market Structure: POC={vp.poc}, MSB={struct.msb_type}, "
                f"FVG={len(fvg_zones)}, Sweep={sweep.sweep_type}, "
                f"Z-POC={pe.z_score_poc:.2f}, VCP={vcp.detected}, PP={pp.detected}, "
                f"Stage={result.get('stage', 0)}"
            )
            
        except Exception as e:
            self.logger.error(f"Lỗi analyze Market Structure: {e}")
        
        return result



# Singleton instance (thread-safe)
_market_structure: Optional[MarketStructure] = None
_market_structure_lock = threading.Lock()

def get_market_structure() -> MarketStructure:
    """Lấy instance singleton của MarketStructure (thread-safe)"""
    global _market_structure
    if _market_structure is None:
        with _market_structure_lock:
            if _market_structure is None:
                _market_structure = MarketStructure()
    return _market_structure
