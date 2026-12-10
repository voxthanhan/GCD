#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tier Rule Engine - Smart Note Generation với Rule Table

Thay thế logic if-else cứng bằng rule table (YAML).
Hỗ trợ các operators: >=, <=, >, <, ==, !=, between, contains
"""

import yaml
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

from utils.logger import LoggerMixin


@dataclass
class StockMetrics:
    """Input metrics cho rule engine"""
    score: float          # 0-100 (total_score)
    rs_ibd: int           # 1-99  
    mansfield: float      # % outperform/underperform
    mansfield_slope: float  # % per week (rate of change)
    z_score: float        # -3.5 to +3.5 (z_score_poc)
    signal: str           # e.g., "MUA MẠNH", "BÁN"


@dataclass
class TierRule:
    """Một rule trong tier system"""
    tier: str             # "A0", "A1", "B1"...
    name: str
    category: str         # "LEADER", "FOMO", "LAGGARD"...
    market_phase: str     # "MARKUP", "DISTRIBUTION", "MARKDOWN", "ACCUMULATION"
    emoji: str
    note: str
    action: str           # "BUY", "SELL", "HOLD", "AVOID", "WATCH"
    risk: str             # "LOW", "MEDIUM", "HIGH"
    priority: int
    conditions: Dict[str, Dict[str, Any]]
    
    def matches(self, metrics: StockMetrics) -> bool:
        """
        Check if metrics match all conditions
        
        Supported operators:
        - >=, <=, >, <, ==, != : comparison
        - between: [low, high] inclusive
        - contains: substring check
        """
        for field, cond in self.conditions.items():
            value = getattr(metrics, field, None)
            if value is None:
                return False  # Bắt buộc phải có dữ liệu mới được match rule
            
            op = cond.get('op', '>=')
            target = cond.get('value')
            
            if target is None:
                continue
            
            # Comparison operators
            if op == '>=' and not (value >= target):
                return False
            elif op == '<=' and not (value <= target):
                return False
            elif op == '>' and not (value > target):
                return False
            elif op == '<' and not (value < target):
                return False
            elif op == '==' and not (value == target):
                return False
            elif op == '!=' and not (value != target):
                return False
            # Range operator
            elif op == 'between':
                low, high = target
                if not (low <= value <= high):
                    return False
            # String operator
            elif op == 'contains':
                if target not in str(value):
                    return False
        
        return True


class TierRuleEngine(LoggerMixin):
    """
    Engine để evaluate rules và trả về note
    
    Rules được load từ YAML file và sort theo priority (descending).
    Khi evaluate, rule đầu tiên match sẽ được sử dụng.
    """
    
    def __init__(self, rules_path: Optional[str] = None):
        self.rules: List[TierRule] = []
        self._load_rules(rules_path)
    
    def _load_rules(self, rules_path: Optional[str] = None):
        """Load rules từ YAML file"""
        if rules_path is None:
            rules_path = Path(__file__).parent.parent.parent / "config" / "tier_rules.yaml"
        else:
            rules_path = Path(rules_path)
        
        if not rules_path.exists():
            self.logger.warning(f"Rules file not found: {rules_path}")
            return
        
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            
            for rule_data in data.get('rules', []):
                self.rules.append(TierRule(**rule_data))
            
            # Sort by priority descending (higher priority first)
            self.rules.sort(key=lambda r: r.priority, reverse=True)
            
            self.logger.info(f"Loaded {len(self.rules)} tier rules from {rules_path}")
            
        except Exception as e:
            self.logger.error(f"Error loading rules: {e}")
    
    def evaluate(self, metrics: StockMetrics) -> Tuple[str, Optional[TierRule]]:
        """
        Evaluate metrics và trả về (note_string, matched_rule)
        
        Returns:
            Tuple[str, Optional[TierRule]]: (note với emoji, rule matched hoặc None)
        """
        for rule in self.rules:
            if rule.matches(metrics):
                return f"{rule.emoji} {rule.note}", rule
        return "—", None
    
    def get_rules_by_action(self, action: str) -> List[TierRule]:
        """Filter rules theo action (BUY, SELL, HOLD, AVOID, WATCH)"""
        return [r for r in self.rules if r.action == action]
    
    def get_rules_by_category(self, category: str) -> List[TierRule]:
        """Filter rules theo category (LEADER, FOMO, LAGGARD...)"""
        return [r for r in self.rules if r.category == category]
    
    def get_rules_by_risk(self, risk: str) -> List[TierRule]:
        """Filter rules theo risk level (LOW, MEDIUM, HIGH)"""
        return [r for r in self.rules if r.risk == risk]


# ============================================================================
# Singleton Pattern
# ============================================================================

_engine: Optional[TierRuleEngine] = None


def get_tier_engine() -> TierRuleEngine:
    """Get singleton instance of TierRuleEngine"""
    global _engine
    if _engine is None:
        _engine = TierRuleEngine()
    return _engine


def reload_tier_engine():
    """Force reload rules (useful after config change)"""
    global _engine
    _engine = TierRuleEngine()
    return _engine


# ============================================================================
# Public API
# ============================================================================

def generate_note(score: float, rs_ibd: int, mansfield: float,
                  z_score: float, signal: str, 
                  mansfield_slope: float = 0.0) -> str:
    """
    Generate smart note từ stock metrics
    
    Args:
        score: Total score (0-100)
        rs_ibd: RS IBD ranking (1-99)
        mansfield: Mansfield RS (%)
        z_score: Z-score POC (-3.5 to +3.5)
        signal: Signal string (e.g., "MUA MẠNH")
        mansfield_slope: Mansfield RS slope (% per week, default 0.0)
    
    Returns:
        str: Note string với emoji
    """
    engine = get_tier_engine()
    metrics = StockMetrics(score, rs_ibd, mansfield, mansfield_slope, z_score, signal)
    note, _ = engine.evaluate(metrics)
    return note


def generate_note_with_details(score: float, rs_ibd: int, mansfield: float,
                               z_score: float, signal: str,
                               mansfield_slope: float = 0.0) -> Tuple[str, Optional[Dict]]:
    """
    Generate note với chi tiết rule matched
    
    Returns:
        Tuple[str, Optional[Dict]]: (note, rule details hoặc None)
    """
    engine = get_tier_engine()
    metrics = StockMetrics(score, rs_ibd, mansfield, mansfield_slope, z_score, signal)
    note, rule = engine.evaluate(metrics)
    
    if rule:
        details = {
            'tier': rule.tier,
            'name': rule.name,
            'category': rule.category,
            'market_phase': rule.market_phase,
            'action': rule.action,
            'risk': rule.risk
        }
        return note, details
    
    return note, None
