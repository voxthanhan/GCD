#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Signal Performance Analyzer  v3.0
====================================
Đo lường hiệu quả thực tế của từng loại signal bằng forward returns.

Kiến trúc 5 tầng:
  1. Forward Returns per Signal  — raw + directional (flip sign cho BÁN)
  2. Signal × Market Regime      — cross-analysis
  3. Signal × P_Bullish Bins     — confidence breakdown
  4. Risk Metrics                — MDD, Calmar, Sortino
  5. Signal Action Map           — measurement vs execution recommendation

Thiết kế Action:
  - Layer 1–4: giữ RAW forward return (price-up) → đo độ biến động giá
  - Thêm DIRECTIONAL return = raw × signal_direction → đo chất lượng dự đoán
  - Layer 5: map signal → hành động thực tế (LONG/EXIT/WATCH/SKIP)
    với position sizing từ p_bullish

So với v2:
  - Thêm directional_return, dir_win_rate, dir_sharpe, dir_expectancy
  - Thêm Layer 5: Signal Action Map với position sizing
  - BULLISH/BEARISH/NEUTRAL signal sets được định nghĩa rõ ràng
  - Thêm --mode raw|directional|both (default: both)
  - Thêm --allow-short flag cho execution context
  - Summary table cuối: top signals by directional Sharpe
  - Export CSV ghi cả raw + directional metrics

Usage:
  python scripts/signal_performance.py
  python scripts/signal_performance.py --from 2025-01-01 --to 2026-03-20
  python scripts/signal_performance.py --horizon 5
  python scripts/signal_performance.py --mode directional
  python scripts/signal_performance.py --allow-short
  python scripts/signal_performance.py --export-csv --export-md
"""

import argparse
import csv
import logging
import math
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


# ============================================================================
# Logging
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ============================================================================
# Constants & Signal Classification
# ============================================================================

DB_PATH    = Path(__file__).parent.parent / "database" / "stock_ai.db"
REPORTS_DIR = Path(__file__).parent.parent / "reports"

DEFAULT_HORIZONS:      List[int] = [1, 3, 5, 10, 20]
TRADING_DAYS_PER_YEAR: int       = 252

# Thứ tự signal từ bullish → bearish (dùng cho display)
SIGNAL_ORDER: List[str] = [
    "MUA MẠNH",
    "MUA",
    "THEO DÕI MUA",
    "THEO DÕI MUA (Stage 1 Sớm)",
    "TRUNG LẬP",
    "THEO DÕI BÁN",
    "BÁN",
    "BÁN MẠNH",
]

# Phân loại hướng — dùng để flip sign cho directional return
BULLISH_SIGNALS: Set[str] = {
    "MUA MẠNH",
    "MUA",
    "THEO DÕI MUA",
    "THEO DÕI MUA (Stage 1 Sớm)",
}
BEARISH_SIGNALS: Set[str] = {
    "THEO DÕI BÁN",
    "BÁN",
    "BÁN MẠNH",
}
NEUTRAL_SIGNALS: Set[str] = {
    "TRUNG LẬP",
}

def signal_direction(signal: str) -> float:
    """
    +1.0 cho bullish, -1.0 cho bearish, 0.0 cho neutral.
    directional_return = raw_return × direction
    → BÁN MẠNH đúng (giá giảm) → directional return dương.
    """
    if signal in BULLISH_SIGNALS:
        return 1.0
    if signal in BEARISH_SIGNALS:
        return -1.0
    return 0.0  # neutral: không có dự đoán hướng → directional = 0


# Action map cho execution module
# position_size: phần trăm vốn base; None = dùng p_bullish để scale
@dataclass(frozen=True)
class ActionDef:
    action:        str    # LONG / EXIT_PARTIAL / EXIT_FULL / SHORT / WATCH / SKIP
    position_size: Optional[float]  # None = scale theo p_bullish
    note:          str

ACTION_MAP: Dict[str, ActionDef] = {
    "MUA MẠNH":                    ActionDef("LONG",         None,  "Full entry, size = p_bullish × max_pos"),
    "MUA":                         ActionDef("LONG",         0.75,  "Partial entry 75%"),
    "THEO DÕI MUA":                ActionDef("WATCH",        0.0,   "Chờ confirm, không mở mới"),
    "THEO DÕI MUA (Stage 1 Sớm)": ActionDef("WATCH",        0.0,   "Chờ stage 2 confirm"),
    "TRUNG LẬP":                   ActionDef("SKIP",         0.0,   "Hold existing, no new entry"),
    "THEO DÕI BÁN":               ActionDef("EXIT_PARTIAL",  0.50,  "Cắt 50% position"),
    "BÁN":                         ActionDef("EXIT_FULL",    0.0,   "Thoát toàn bộ"),
    "BÁN MẠNH":                    ActionDef("SHORT",        None,  "Thoát + short nếu broker cho phép"),
}

# p_bullish bins
P_BULLISH_BINS: Dict[str, Tuple[float, float]] = {
    "Bearish (<0.3)":    (0.0, 0.3),
    "Neutral (0.3-0.6)": (0.3, 0.6),
    "Bullish (>0.6)":    (0.6, 1.01),
}


# ============================================================================
# Data Types
# ============================================================================

@dataclass
class SignalRecord:
    symbol:           str
    scan_date:        str
    signal:           str
    total_score:      float
    signal_confidence: float
    p_bullish:        float
    p_neutral:        float
    p_bearish:        float
    close:            float
    open_price:       float
    high:             float
    low:              float
    market_state:     str
    direction:        float = field(init=False)

    def __post_init__(self) -> None:
        self.direction = signal_direction(self.signal)


@dataclass
class ForwardRecord:
    """SignalRecord + forward returns/MDDs cho mỗi horizon."""
    base:        SignalRecord
    entry_price: float
    entry_date:  str
    # raw_ret[h]  = (exit_close / entry_open) - 1
    # dir_ret[h]  = raw_ret[h] × direction  (flip sign cho BÁN)
    # mdd[h]      = min(low[T+1..T+h]) / entry - 1
    raw_ret:  Dict[int, Optional[float]] = field(default_factory=dict)
    dir_ret:  Dict[int, Optional[float]] = field(default_factory=dict)
    mdd:      Dict[int, Optional[float]] = field(default_factory=dict)


Metrics = Dict[str, float]


# ============================================================================
# Database
# ============================================================================

def _build_where(
    date_from: Optional[str],
    date_to:   Optional[str],
    alias:     str = "sh",
) -> Tuple[str, List[str]]:
    clauses: List[str] = []
    params:  List[str] = []
    if date_from:
        clauses.append(f"{alias}.scan_date >= ?")
        params.append(date_from)
    if date_to:
        clauses.append(f"{alias}.scan_date <= ?")
        params.append(date_to)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def load_data(
    db_path:   Path,
    date_from: Optional[str] = None,
    date_to:   Optional[str] = None,
) -> Dict[str, List[SignalRecord]]:
    """
    Load screener_history JOIN screener_indicators_history + radar_history.
    Returns {symbol: [SignalRecord...]} sorted by scan_date.
    """
    main_where,   main_params   = _build_where(date_from, date_to, alias="sh")
    regime_where, regime_params = _build_where(date_from, date_to, alias="rh")

    main_query = f"""
        SELECT
            sh.symbol,
            sh.scan_date,
            sh.signal,
            sh.total_score,
            sh.signal_confidence,
            sh.p_bullish,
            sh.p_neutral,
            sh.p_bearish,
            si.close,
            si.open,
            si.high,
            si.low
        FROM screener_history sh
        JOIN screener_indicators_history si
            ON sh.symbol = si.symbol AND sh.scan_date = si.scan_date
        {main_where}
        ORDER BY sh.symbol, sh.scan_date
    """
    regime_query = f"""
        SELECT rh.scan_date, rh.market_state
        FROM radar_history rh
        {regime_where}
        ORDER BY rh.scan_date
    """

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows        = conn.execute(main_query,   main_params).fetchall()
        regime_rows = conn.execute(regime_query, regime_params).fetchall()

    market_regime: Dict[str, str] = {
        r["scan_date"]: r["market_state"] for r in regime_rows
    }

    symbol_data: Dict[str, List[SignalRecord]] = defaultdict(list)
    for r in rows:
        rec = SignalRecord(
            symbol            = r["symbol"],
            scan_date         = r["scan_date"],
            signal            = r["signal"],
            total_score       = r["total_score"] or 0.0,
            signal_confidence = r["signal_confidence"] if r["signal_confidence"] is not None else 0.0,
            p_bullish         = r["p_bullish"]  if r["p_bullish"]  is not None else 0.0,
            p_neutral         = r["p_neutral"]  if r["p_neutral"]  is not None else 0.0,
            p_bearish         = r["p_bearish"]  if r["p_bearish"]  is not None else 0.0,
            close             = r["close"],
            open_price        = r["open"],
            high              = r["high"],
            low               = r["low"],
            market_state      = market_regime.get(r["scan_date"], "UNKNOWN"),
        )
        symbol_data[r["symbol"]].append(rec)

    total = sum(len(v) for v in symbol_data.values())
    log.info(f"Loaded {total:,} rows across {len(symbol_data)} symbols")
    return dict(symbol_data)


# ============================================================================
# Forward Return Computation
# ============================================================================

def compute_forward_returns(
    symbol_records: List[SignalRecord],
    horizons:       List[int],
) -> List[ForwardRecord]:
    """
    Hold period convention:
      Entry : open_price[T+1]   (ngày kế tiếp sau signal)
      Exit  : close[T+h]        (h ngày kể từ ngày signal)
      Hold  : (h-1) trading days
      MDD   : min(low[T+1 .. T+h]) / entry - 1

    raw_ret  = (exit / entry) - 1            → đo biến động giá thực tế
    dir_ret  = raw_ret × direction           → đo chất lượng dự đoán của signal
               +1 bullish, -1 bearish, 0 neutral
    """
    n = len(symbol_records)
    if n < 2:
        return []

    # Pre-build numpy low array nếu có
    if HAS_NUMPY:
        low_arr = np.array(
            [r.low if (r.low and r.low > 0) else 0.0 for r in symbol_records],
            dtype=np.float64,
        )

    results: List[ForwardRecord] = []

    for i in range(n - 1):
        entry_rec   = symbol_records[i + 1]
        entry_price = entry_rec.open_price
        if not entry_price or entry_price <= 0:
            continue

        fwd = ForwardRecord(
            base        = symbol_records[i],
            entry_price = entry_price,
            entry_date  = entry_rec.scan_date,
        )
        direction = symbol_records[i].direction

        for h in horizons:
            exit_idx = i + h
            if exit_idx >= n:
                fwd.raw_ret[h] = fwd.dir_ret[h] = fwd.mdd[h] = None
                continue

            exit_price = symbol_records[exit_idx].close
            if not exit_price or exit_price <= 0:
                fwd.raw_ret[h] = fwd.dir_ret[h] = fwd.mdd[h] = None
                continue

            raw = (exit_price / entry_price) - 1.0
            fwd.raw_ret[h] = raw
            # Neutral signal: dir_ret = None (không có dự đoán hướng để đánh giá)
            fwd.dir_ret[h] = raw * direction if direction != 0.0 else None

            # MDD: window [T+1 .. T+h]
            # Nếu tất cả low trong window đều invalid (≤0) → MDD = None
            # (không mask bad data bằng 0.0)
            if HAS_NUMPY:
                window = low_arr[i + 1 : exit_idx + 1]
                valid  = window[window > 0]
                fwd.mdd[h] = (float(np.min(valid)) / entry_price - 1.0) if len(valid) > 0 else None
            else:
                min_low = None
                for j in range(i + 1, exit_idx + 1):
                    lv = symbol_records[j].low
                    if lv and lv > 0:
                        min_low = lv if min_low is None else min(min_low, lv)
                fwd.mdd[h] = (min_low / entry_price - 1.0) if min_low is not None else None

        results.append(fwd)

    return results


# ============================================================================
# Metrics Engine
# ============================================================================

def _sample_stdev(values: List[float]) -> float:
    """Sample standard deviation (n-1). Returns 0.0 nếu n < 2."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))


def _beta_incomplete_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via continued fraction.

    Used to compute t-distribution CDF without scipy.
    Algorithm: modified Lentz method (Numerical Recipes §6.4, betacf).
    Accurate to ~1e-12 for typical a, b values used in t-tests.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    # Use symmetry relation when x > (a+1)/(a+b+2) for faster convergence
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _beta_incomplete_reg(b, a, 1.0 - x)

    # Log of the front factor: x^a * (1-x)^b / (a * B(a,b))
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a

    # Evaluate continued fraction using modified Lentz's method
    # I_x(a,b) = front * 1/(1+ d1/(1+ d2/(1+ ...)))
    # where d_{2m+1} = -(a+m)(a+b+m) x / ((a+2m)(a+2m+1))
    #       d_{2m}   =  m(b-m) x / ((a+2m-1)(a+2m))
    TINY = 1e-30
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < TINY:
        d = TINY
    d = 1.0 / d
    result = d

    for m in range(1, 201):
        # Even step: d_{2m}
        numerator = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
        d = 1.0 + numerator * d
        if abs(d) < TINY:
            d = TINY
        c = 1.0 + numerator / c
        if abs(c) < TINY:
            c = TINY
        d = 1.0 / d
        result *= d * c

        # Odd step: d_{2m+1}
        numerator = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        d = 1.0 + numerator * d
        if abs(d) < TINY:
            d = TINY
        c = 1.0 + numerator / c
        if abs(c) < TINY:
            c = TINY
        d = 1.0 / d
        delta = d * c
        result *= delta

        if abs(delta - 1.0) < 1e-12:
            break

    return front * result


def _t_cdf(t_val: float, df: float) -> float:
    """CDF of Student's t-distribution at t_val with df degrees of freedom.

    Uses regularized incomplete beta function:
      CDF(t) = 1 - 0.5 * I_x(df/2, 0.5)  where x = df / (df + t²)
    """
    x = df / (df + t_val * t_val)
    beta_val = _beta_incomplete_reg(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * beta_val if t_val >= 0 else 0.5 * beta_val


def _t_test(returns: List[float]) -> Tuple[float, float]:
    """One-sample t-test: H0: mean = 0.

    Returns (t_stat, p_value) using exact t-distribution CDF.
    Reliable for all sample sizes (including n < 30).
    """
    n = len(returns)
    if n < 2:
        return 0.0, 1.0
    mean = sum(returns) / n
    std  = _sample_stdev(returns)
    if std < 1e-15:  # guard against floating-point near-zero stdev
        return 0.0, 1.0
    t  = mean / (std / math.sqrt(n))
    df = n - 1
    # Two-tailed p-value
    p = 2.0 * (1.0 - _t_cdf(abs(t), df))
    # Clamp to [0, 1] for numerical safety
    p = max(0.0, min(1.0, p))
    return t, p


def _sortino(
    returns:       List[float],
    horizon:       int,
    mar:           float = 0.0,   # minimum acceptable return
) -> float:
    """Annualized Sortino = annualized_mean / downside_deviation."""
    if not returns:
        return 0.0
    n    = len(returns)
    mean = sum(returns) / n
    neg  = [r for r in returns if r < mar]
    if not neg:
        return float("inf") if mean > 0 else 0.0
    dd_std = math.sqrt(sum(x ** 2 for x in neg) / n)
    if dd_std == 0:
        return 0.0
    return mean / dd_std * math.sqrt(TRADING_DAYS_PER_YEAR / horizon)


def compute_metrics(
    returns:       List[float],
    mdds:          Optional[List[float]] = None,
    horizon:       int   = 5,
    win_threshold: float = 0.0,
    label:         str   = "",          # "raw" | "dir" — chỉ dùng cho logging
) -> Metrics:
    """
    Tính đầy đủ performance metrics.

    Sharpe  : annualized = (mean/std) × √(252/h)
    Sortino : annualized, chỉ phạt downside
    Calmar  : annualized_return / |worst_mdd|
    t_stat  : one-sample t-test (H0: mean=0)
    """
    empty: Metrics = {
        "count": 0, "mean": 0.0, "median": 0.0, "stdev": 0.0,
        "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
        "profit_factor": 0.0, "sharpe": 0.0, "sortino": 0.0,
        "expectancy": 0.0, "t_stat": 0.0, "p_value": 1.0,
        "avg_mdd": 0.0, "worst_mdd": 0.0, "calmar": 0.0,
        "pct_mdd_over_5": 0.0, "risk_adj_return": 0.0,
    }
    if not returns:
        return empty

    n          = len(returns)
    sorted_ret = sorted(returns)
    mean       = sum(returns) / n
    median     = (
        sorted_ret[n // 2]
        if n % 2 == 1
        else (sorted_ret[n // 2 - 1] + sorted_ret[n // 2]) / 2
    )

    wins   = [r for r in returns if r >= win_threshold]
    losses = [r for r in returns if r <  win_threshold]
    win_rate  = len(wins) / n
    avg_win   = sum(wins)   / len(wins)   if wins   else 0.0
    avg_loss  = sum(losses) / len(losses) if losses else 0.0

    sum_wins   = sum(wins)
    sum_losses = abs(sum(losses))
    profit_factor = (
        sum_wins / sum_losses if sum_losses > 0
        else (float("inf") if sum_wins > 0 else 0.0)
    )

    stdev      = _sample_stdev(returns)
    ann_factor = math.sqrt(TRADING_DAYS_PER_YEAR / horizon)
    sharpe     = (mean / stdev * ann_factor) if stdev > 0 else 0.0
    sortino_v  = _sortino(returns, horizon)
    expectancy = win_rate * avg_win - (1 - win_rate) * abs(avg_loss)
    t_stat, p_value = _t_test(returns)

    # Risk metrics
    avg_mdd = worst_mdd = pct_mdd_over_5 = calmar = 0.0
    if mdds:
        valid_mdds = [m for m in mdds if m is not None]
        if valid_mdds:
            avg_mdd        = sum(valid_mdds) / len(valid_mdds)
            worst_mdd      = min(valid_mdds)
            pct_mdd_over_5 = sum(1 for m in valid_mdds if m < -0.05) / len(valid_mdds)
            ann_ret        = mean * (TRADING_DAYS_PER_YEAR / horizon)
            calmar         = ann_ret / abs(worst_mdd) if worst_mdd != 0 else 0.0

    risk_adj_return = (mean / abs(avg_mdd)) if avg_mdd != 0 else 0.0

    return {
        "count":           n,
        "mean":            mean,
        "median":          median,
        "stdev":           stdev,
        "win_rate":        win_rate,
        "avg_win":         avg_win,
        "avg_loss":        avg_loss,
        "profit_factor":   profit_factor,
        "sharpe":          sharpe,
        "sortino":         sortino_v,
        "expectancy":      expectancy,
        "t_stat":          t_stat,
        "p_value":         p_value,
        "avg_mdd":         avg_mdd,
        "worst_mdd":       worst_mdd,
        "calmar":          calmar,
        "pct_mdd_over_5":  pct_mdd_over_5,
        "risk_adj_return": risk_adj_return,
    }


# ============================================================================
# Aggregation Helpers
# ============================================================================

def _gather(
    all_records:   List[ForwardRecord],
    horizons:      List[int],
    group_fn,                             # (fwd) → str | None
    ret_field:     str = "raw",           # "raw" | "dir"
) -> Dict[str, Dict[int, Tuple[List[float], List[float]]]]:
    """
    Generic grouper: group_fn nhận ForwardRecord, trả về group key (hoặc None để skip).
    Trả về {group_key: {horizon: (returns[], mdds[])}}.
    """
    result: Dict[str, Dict[int, Tuple[List[float], List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: ([], []))
    )
    for fwd in all_records:
        key = group_fn(fwd)
        if key is None:
            continue
        for h in horizons:
            ret = fwd.dir_ret[h] if ret_field == "dir" else fwd.raw_ret[h]
            mdd = fwd.mdd[h]
            if ret is not None:
                result[key][h][0].append(ret)
            if mdd is not None:
                result[key][h][1].append(mdd)
    return result


# ============================================================================
# Layer 1: Forward Returns per Signal
# ============================================================================

def layer1_signal_returns(
    all_records:   List[ForwardRecord],
    horizons:      List[int],
    win_threshold: float = 0.0,
) -> Dict[str, Dict[str, Dict[str, Metrics]]]:
    """
    Returns {signal: {"raw": {hd: Metrics}, "dir": {hd: Metrics}}}.
    raw = price return không phụ thuộc hướng signal.
    dir = directional return — BÁN đúng → dương.
    neutral signals sẽ không có dir metrics (direction=0).
    """
    grouped_raw = _gather(all_records, horizons, lambda f: f.base.signal, "raw")
    grouped_dir = _gather(all_records, horizons, lambda f: f.base.signal, "dir")

    results: Dict[str, Dict[str, Dict[str, Metrics]]] = {}
    for sig in SIGNAL_ORDER:
        results[sig] = {"raw": {}, "dir": {}}
        for h in horizons:
            hk = f"{h}d"
            raw_rets, raw_mdds = grouped_raw.get(sig, {}).get(h, ([], []))
            dir_rets, _        = grouped_dir.get(sig, {}).get(h, ([], []))

            results[sig]["raw"][hk] = compute_metrics(
                raw_rets, mdds=raw_mdds, horizon=h, win_threshold=win_threshold
            )
            # Neutral signals: dir không có ý nghĩa → empty metrics
            if sig in NEUTRAL_SIGNALS:
                results[sig]["dir"][hk] = compute_metrics([], horizon=h)
            else:
                results[sig]["dir"][hk] = compute_metrics(
                    dir_rets, mdds=raw_mdds, horizon=h, win_threshold=win_threshold
                )

    return results


# ============================================================================
# Layer 2: Signal × Market Regime
# ============================================================================

def layer2_regime_analysis(
    all_records:   List[ForwardRecord],
    horizon:       int,
    win_threshold: float = 0.0,
    ret_field:     str   = "dir",
) -> Tuple[Dict[str, Dict[str, Metrics]], List[str]]:
    """
    Cross-analysis signal × market_state.
    ret_field: "raw" hoặc "dir" (default "dir" — đo prediction quality theo regime).
    """
    grouped = _gather(
        all_records, [horizon],
        lambda f: f"{f.base.signal}||{f.base.market_state}",
        ret_field,
    )

    all_combos = [k for k in grouped if grouped[k][horizon][0]]
    regimes    = sorted({k.split("||")[1] for k in all_combos})
    results: Dict[str, Dict[str, Metrics]] = {}

    for sig in SIGNAL_ORDER:
        results[sig] = {}
        for regime in regimes:
            combo_key = f"{sig}||{regime}"
            rets, mdds = grouped.get(combo_key, {}).get(horizon, ([], []))
            results[sig][regime] = compute_metrics(
                rets, mdds=mdds, horizon=horizon, win_threshold=win_threshold
            )

    return results, regimes


# ============================================================================
# Layer 3: Signal × P_Bullish Bins
# ============================================================================

def layer3_confidence_analysis(
    all_records:   List[ForwardRecord],
    horizon:       int,
    win_threshold: float = 0.0,
    ret_field:     str   = "dir",
) -> Dict[str, Dict[str, Metrics]]:
    """
    Group by signal × p_bullish bin.
    Cho thấy p_bullish có discriminating power hay không.
    """
    def group_fn(fwd: ForwardRecord) -> Optional[str]:
        p = fwd.base.p_bullish or 0.0
        for bin_name, (lo, hi) in P_BULLISH_BINS.items():
            if lo <= p < hi:
                return f"{fwd.base.signal}||{bin_name}"
        return None  # p_bullish = 1.0 chính xác: bỏ qua

    grouped = _gather(all_records, [horizon], group_fn, ret_field)
    results: Dict[str, Dict[str, Metrics]] = {}

    for sig in SIGNAL_ORDER:
        results[sig] = {}
        for bin_name in P_BULLISH_BINS:
            rets, mdds = grouped.get(f"{sig}||{bin_name}", {}).get(horizon, ([], []))
            results[sig][bin_name] = compute_metrics(
                rets, mdds=mdds, horizon=horizon, win_threshold=win_threshold
            )

    return results


# ============================================================================
# Layer 4: Risk Metrics (reuse từ Layer 1, không recompute)
# ============================================================================

def layer4_risk_metrics(
    layer1_results: Dict[str, Dict[str, Dict[str, Metrics]]],
    horizons:       List[int],
) -> Dict[str, Dict[str, Metrics]]:
    """
    Pass-through view từ Layer 1 raw metrics (MDD luôn tính trên raw price).
    """
    results: Dict[str, Dict[str, Metrics]] = {}
    for sig in SIGNAL_ORDER:
        results[sig] = {}
        for h in horizons:
            hk = f"{h}d"
            m  = layer1_results.get(sig, {}).get("raw", {}).get(hk, {})
            results[sig][hk] = {
                "count":          m.get("count", 0),
                "avg_mdd":        m.get("avg_mdd", 0.0),
                "worst_mdd":      m.get("worst_mdd", 0.0),
                "pct_mdd_over_5": m.get("pct_mdd_over_5", 0.0),
                "calmar":         m.get("calmar", 0.0),
                "sortino":        m.get("sortino", 0.0),
            }
    return results


# ============================================================================
# Layer 5: Signal Action Map
# ============================================================================

def layer5_action_map(
    layer1_results: Dict[str, Dict[str, Dict[str, Metrics]]],
    primary_horizon: int,
    allow_short:    bool = False,
) -> List[Dict]:
    """
    Tổng hợp: signal → action recommendation kèm metrics từ Layer 1.
    allow_short: nếu False, BÁN MẠNH → EXIT_FULL thay vì SHORT.
    Trả về list of dicts sorted by dir_sharpe descending.
    """
    hk   = f"{primary_horizon}d"
    rows = []

    for sig in SIGNAL_ORDER:
        action_def = ACTION_MAP.get(sig, ActionDef("SKIP", 0.0, ""))
        raw_m = layer1_results.get(sig, {}).get("raw", {}).get(hk, {})
        dir_m = layer1_results.get(sig, {}).get("dir", {}).get(hk, {})

        # Override SHORT → EXIT_FULL nếu không allow_short
        action = action_def.action
        if action == "SHORT" and not allow_short:
            action = "EXIT_FULL"

        pos_size = action_def.position_size
        pos_note = action_def.note
        if pos_size is None:
            pos_note += " (scale = p_bullish)"

        rows.append({
            "signal":        sig,
            "direction_cat": (
                "BULLISH" if sig in BULLISH_SIGNALS
                else "BEARISH" if sig in BEARISH_SIGNALS
                else "NEUTRAL"
            ),
            "action":        action,
            "pos_size":      pos_size,
            "pos_note":      pos_note,
            # Raw metrics
            "raw_count":     raw_m.get("count", 0),
            "raw_mean":      raw_m.get("mean", 0.0),
            "raw_win_rate":  raw_m.get("win_rate", 0.0),
            "raw_sharpe":    raw_m.get("sharpe", 0.0),
            # Directional metrics (quality of prediction)
            "dir_count":     dir_m.get("count", 0),
            "dir_mean":      dir_m.get("mean", 0.0),
            "dir_win_rate":  dir_m.get("win_rate", 0.0),
            "dir_sharpe":    dir_m.get("sharpe", 0.0),
            "dir_p_value":   dir_m.get("p_value", 1.0),
            "dir_sortino":   dir_m.get("sortino", 0.0),
            "dir_calmar":    dir_m.get("calmar", 0.0),
        })

    # Sort by directional Sharpe (best prediction quality first)
    rows.sort(key=lambda r: r["dir_sharpe"], reverse=True)
    return rows


# ============================================================================
# Format Helpers
# ============================================================================

def _pct(v: float) -> str:
    return f"{v * 100:+.2f}%"

def _pct_abs(v: float) -> str:
    return f"{v * 100:.1f}%"

def _f2(v: float) -> str:
    if v == float("inf"):  return "∞"
    if v == float("-inf"): return "-∞"
    if abs(v) > 9999:      return f"{v:.0f}"
    return f"{v:.2f}"

def _sig(p: float) -> str:
    """★ p<0.05, ☆ p<0.10, · otherwise."""
    if p < 0.05:  return "★"
    if p < 0.10:  return "☆"
    return "·"

def _action_display(action: str) -> str:
    icons = {
        "LONG":         "↑ LONG",
        "EXIT_PARTIAL": "↓ EXIT 50%",
        "EXIT_FULL":    "✕ EXIT",
        "SHORT":        "↓↓ SHORT",
        "WATCH":        "◎ WATCH",
        "SKIP":         "— SKIP",
    }
    return icons.get(action, action)

def print_sep(char: str = "═", width: int = 132) -> None:
    print(char * width)


# ============================================================================
# Print: Layer 1
# ============================================================================

def print_layer1(
    results:  Dict[str, Dict[str, Dict[str, Metrics]]],
    horizons: List[int],
    mode:     str = "both",    # "raw" | "dir" | "both"
) -> None:
    print()
    print_sep()
    print("  LAYER 1 — FORWARD RETURNS PER SIGNAL")
    print("  RAW  = price return (không phụ thuộc hướng signal)")
    print("  DIR  = directional return = raw × signal_direction  "
          "(BÁN đúng → dương · NEUTRAL không có DIR)")
    print("  Sharpe & Sortino annualized ×√(252/h)  ·  ★ p<0.05  ☆ p<0.10  · otherwise")
    print_sep()

    show_raw = mode in ("raw", "both")
    show_dir = mode in ("dir", "both")

    for h in horizons:
        hk = f"{h}d"
        print(f"\n  ── T+{h}d (hold {h-1} days: entry=open[T+1], exit=close[T+{h}]) ──")

        if show_raw:
            print(f"\n  [RAW]  {'Signal':<35s} {'N':>6} {'Mean':>8} {'WR':>7} "
                  f"{'Sharpe':>8} {'PF':>6} {'AvgMDD':>8} {'Expect':>8}")
            print(f"         {'─'*35} {'─'*6} {'─'*8} {'─'*7} {'─'*8} {'─'*6} {'─'*8} {'─'*8}")
            for sig in SIGNAL_ORDER:
                m = results[sig]["raw"].get(hk, {})
                if not m or m.get("count", 0) == 0:
                    continue
                print(f"         {sig:<35s} {m['count']:>6,} {_pct(m['mean']):>8} "
                      f"{_pct_abs(m['win_rate']):>7} {_f2(m['sharpe']):>8} "
                      f"{_f2(m['profit_factor']):>6} {_pct(m['avg_mdd']):>8} "
                      f"{_pct(m['expectancy']):>8}")

        if show_dir:
            print(f"\n  [DIR]  {'Signal':<35s} {'N':>6} {'Mean':>8} {'WR':>7} "
                  f"{'Sharpe':>9} {'Sortino':>8} {'Calmar':>7} {'p':>6}")
            print(f"         {'─'*35} {'─'*6} {'─'*8} {'─'*7} {'─'*9} {'─'*8} {'─'*7} {'─'*6}")
            for sig in SIGNAL_ORDER:
                m = results[sig]["dir"].get(hk, {})
                if not m or m.get("count", 0) == 0:
                    continue
                if sig in NEUTRAL_SIGNALS:
                    print(f"         {sig:<35s} {'(neutral — no directional prediction)':>70s}")
                    continue
                star = _sig(m.get("p_value", 1.0))
                print(f"         {sig:<35s} {m['count']:>6,} {_pct(m['mean']):>8} "
                      f"{_pct_abs(m['win_rate']):>7} {_f2(m['sharpe']):>8}{star} "
                      f"{_f2(m['sortino']):>8} {_f2(m['calmar']):>7} "
                      f"{m['p_value']:>6.3f}")


# ============================================================================
# Print: Layer 2
# ============================================================================

def print_layer2(
    results: Dict[str, Dict[str, Metrics]],
    regimes: List[str],
    horizon: int,
    ret_field: str = "dir",
) -> None:
    label = "DIR" if ret_field == "dir" else "RAW"
    print()
    print_sep()
    print(f"  LAYER 2 — SIGNAL × MARKET REGIME  [{label}]  (T+{horizon}d)")
    print(f"  ⚠  N<100 → statistics unreliable")
    print_sep()

    hdr = f"  {'Signal':<35s}"
    sub = f"  {'─'*35}"
    for r in regimes:
        hdr += f" │ {r:^26s}"
        sub += f" │ {'Mean':>8} {'WR':>6} {'N':>5} {'p':>4}"
    print(hdr)
    print(sub)

    for sig in SIGNAL_ORDER:
        if sig in NEUTRAL_SIGNALS and ret_field == "dir":
            continue
        line = f"  {sig:<35s}"
        for r in regimes:
            m = results[sig].get(r, {})
            n = m.get("count", 0)
            if n == 0:
                line += f" │ {'—':>8} {'—':>6} {'0':>5} {'—':>4}"
            else:
                warn = "⚠" if n < 100 else " "
                line += (f" │ {_pct(m['mean']):>8} {_pct_abs(m['win_rate']):>6} "
                         f"{n:>4,}{warn} {m['p_value']:>4.2f}")
        print(line)


# ============================================================================
# Print: Layer 3
# ============================================================================

def print_layer3(
    results:  Dict[str, Dict[str, Metrics]],
    horizon:  int,
    ret_field: str = "dir",
) -> None:
    label = "DIR" if ret_field == "dir" else "RAW"
    print()
    print_sep()
    print(f"  LAYER 3 — SIGNAL × P_BULLISH BINS  [{label}]  (T+{horizon}d)")
    print(f"  Kiểm tra xem p_bullish có discriminating power hay không")
    print_sep()

    hdr = f"  {'Signal':<35s}"
    sub = f"  {'─'*35}"
    for b in P_BULLISH_BINS:
        hdr += f" │ {b:^24s}"
        sub += f" │ {'Mean':>8} {'WR':>6} {'N':>7}"
    print(hdr)
    print(sub)

    for sig in SIGNAL_ORDER:
        if sig in NEUTRAL_SIGNALS and ret_field == "dir":
            continue
        line = f"  {sig:<35s}"
        for b in P_BULLISH_BINS:
            m = results[sig].get(b, {})
            n = m.get("count", 0)
            if n == 0:
                line += f" │ {'—':>8} {'—':>6} {'0':>7}"
            else:
                line += f" │ {_pct(m['mean']):>8} {_pct_abs(m['win_rate']):>6} {n:>7,}"
        print(line)


# ============================================================================
# Print: Layer 4
# ============================================================================

def print_layer4(
    results:  Dict[str, Dict[str, Metrics]],
    horizons: List[int],
) -> None:
    print()
    print_sep()
    print("  LAYER 4 — RISK METRICS  [RAW price MDD]")
    print("  Calmar = annualized_return / |worst_MDD|  ·  Sortino annualized")
    print_sep()

    for h in horizons:
        hk = f"{h}d"
        print(f"\n  ── T+{h}d ──")
        print(f"  {'Signal':<35s} {'N':>6} {'AvgMDD':>8} {'WorstMDD':>9} "
              f"{'MDD>5%':>7} {'Calmar':>8} {'Sortino':>8}")
        print(f"  {'─'*35} {'─'*6} {'─'*8} {'─'*9} {'─'*7} {'─'*8} {'─'*8}")
        for sig in SIGNAL_ORDER:
            m = results[sig].get(hk, {})
            if not m or m.get("count", 0) == 0:
                continue
            print(f"  {sig:<35s} {m['count']:>6,} {_pct(m['avg_mdd']):>8} "
                  f"{_pct(m['worst_mdd']):>9} {_pct_abs(m['pct_mdd_over_5']):>7} "
                  f"{_f2(m['calmar']):>8} {_f2(m['sortino']):>8}")


# ============================================================================
# Print: Layer 5
# ============================================================================

def print_layer5(
    rows:            List[Dict],
    primary_horizon: int,
    allow_short:     bool,
) -> None:
    print()
    print_sep()
    print(f"  LAYER 5 — SIGNAL ACTION MAP  (T+{primary_horizon}d, sorted by DIR Sharpe ↓)")
    if not allow_short:
        print("  ⚠  --allow-short not set: BÁN MẠNH → EXIT_FULL (no short position)")
    print("  DIR Sharpe ★ p<0.05 = statistically significant edge")
    print_sep()

    print(f"  {'Signal':<35s} {'Dir':>7} {'Action':<14s} {'PosSize':>8} "
          f"{'N':>6} {'DirMean':>8} {'DirWR':>7} {'DirSharpe':>10} "
          f"{'Sortino':>8} {'Calmar':>7} {'p':>6}")
    print(f"  {'─'*35} {'─'*7} {'─'*14} {'─'*8} "
          f"{'─'*6} {'─'*8} {'─'*7} {'─'*10} {'─'*8} {'─'*7} {'─'*6}")

    for r in rows:
        sig     = r["signal"]
        pos_str = f"{r['pos_size']*100:.0f}%" if r["pos_size"] is not None else "p_bull×"
        is_neut = sig in NEUTRAL_SIGNALS
        dir_str = r["direction_cat"][:7]
        star    = _sig(r["dir_p_value"]) if not is_neut else " "

        if is_neut:
            print(f"  {sig:<35s} {dir_str:>7} {_action_display(r['action']):<14s} "
                  f"{'—':>8} {r['raw_count']:>6,} {'—':>8} {'—':>7} "
                  f"{'—':>9}  {'—':>8} {'—':>7} {'—':>6}")
        else:
            print(
                f"  {sig:<35s} {dir_str:>7} {_action_display(r['action']):<14s} "
                f"{pos_str:>8} {r['dir_count']:>6,} "
                f"{_pct(r['dir_mean']):>8} {_pct_abs(r['dir_win_rate']):>7} "
                f"{_f2(r['dir_sharpe']):>9}{star} "
                f"{_f2(r['dir_sortino']):>8} {_f2(r['dir_calmar']):>7} "
                f"{r['dir_p_value']:>6.3f}"
            )

    print()
    print("  Position sizing guide:")
    print("  · pos_size = fixed fraction of max_position")
    print("  · p_bull×  = dynamic: position = p_bullish × max_position (e.g. p=0.85 → 85%)")


# ============================================================================
# Export: CSV
# ============================================================================

def export_csv(
    layer1_results: Dict[str, Dict[str, Dict[str, Metrics]]],
    layer5_rows:    List[Dict],
    horizons:       List[int],
    output_path:    Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Signal", "Direction", "Horizon",
            # Raw
            "Raw_N", "Raw_Mean%", "Raw_WinRate%", "Raw_Sharpe(ann)", "Raw_PF",
            "Raw_AvgMDD%", "Raw_WorstMDD%", "Raw_Calmar(ann)",
            # Directional
            "Dir_N", "Dir_Mean%", "Dir_WinRate%", "Dir_Sharpe(ann)",
            "Dir_Sortino(ann)", "Dir_Calmar(ann)", "Dir_tStat", "Dir_pValue",
            "Dir_Expectancy%",
            # Action
            "Action", "PosSize",
        ])

        action_lookup = {r["signal"]: r for r in layer5_rows}

        for sig in SIGNAL_ORDER:
            for h in horizons:
                hk  = f"{h}d"
                raw = layer1_results.get(sig, {}).get("raw", {}).get(hk, {})
                dr  = layer1_results.get(sig, {}).get("dir", {}).get(hk, {})
                ar  = action_lookup.get(sig, {})

                if not raw or raw.get("count", 0) == 0:
                    continue

                pos_str = (
                    f"{ar.get('pos_size',0)*100:.0f}%"
                    if ar.get("pos_size") is not None
                    else "p_bullish"
                )
                writer.writerow([
                    sig,
                    "BULLISH" if sig in BULLISH_SIGNALS else
                    "BEARISH" if sig in BEARISH_SIGNALS else "NEUTRAL",
                    f"T+{h}d",
                    raw.get("count", 0),
                    f"{raw.get('mean',0)*100:.4f}",
                    f"{raw.get('win_rate',0)*100:.2f}",
                    f"{raw.get('sharpe',0):.4f}",
                    f"{raw.get('profit_factor',0):.4f}",
                    f"{raw.get('avg_mdd',0)*100:.4f}",
                    f"{raw.get('worst_mdd',0)*100:.4f}",
                    f"{raw.get('calmar',0):.4f}",
                    dr.get("count", 0),
                    f"{dr.get('mean',0)*100:.4f}",
                    f"{dr.get('win_rate',0)*100:.2f}",
                    f"{dr.get('sharpe',0):.4f}",
                    f"{dr.get('sortino',0):.4f}",
                    f"{dr.get('calmar',0):.4f}",
                    f"{dr.get('t_stat',0):.4f}",
                    f"{dr.get('p_value',1):.4f}",
                    f"{dr.get('expectancy',0)*100:.4f}",
                    ar.get("action", ""),
                    pos_str,
                ])

    log.info(f"CSV exported: {output_path}")


# ============================================================================
# Export: Markdown
# ============================================================================

def export_markdown(
    layer1_results:  Dict[str, Dict[str, Dict[str, Metrics]]],
    layer2_results:  Dict[str, Dict[str, Metrics]],
    layer3_results:  Dict[str, Dict[str, Metrics]],
    layer4_results:  Dict[str, Dict[str, Metrics]],
    layer5_rows:     List[Dict],
    regimes:         List[str],
    horizons:        List[int],
    primary_horizon: int,
    output_path:     Path,
    date_range:      Tuple[str, str],
    allow_short:     bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hk = f"{primary_horizon}d"

    lines = [
        "# Signal Performance Report  v3",
        "",
        f"> Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> Data range: {date_range[0]} → {date_range[1]}",
        f"> Primary horizon: T+{primary_horizon}d",
        f"> Sharpe & Sortino annualized ×√(252/h)",
        f"> ★ p<0.05  ☆ p<0.10  (one-sample t-test mean≠0)",
        f"> Short selling: {'allowed' if allow_short else 'NOT allowed (BÁN MẠNH → EXIT only)'}",
        "",
    ]

    # ── Layer 1: raw + dir side by side ──
    lines += [f"## 1. Forward Returns — RAW vs DIRECTIONAL (T+{primary_horizon}d)", ""]
    lines += [
        "| Signal | Dir | Raw Mean | Raw WR | Raw Sharpe | Dir Mean | Dir WR | Dir Sharpe | p |",
        "|--------|-----|--------:|-------:|-----------:|---------:|-------:|-----------:|---|",
    ]
    for sig in SIGNAL_ORDER:
        raw = layer1_results[sig]["raw"].get(hk, {})
        dr  = layer1_results[sig]["dir"].get(hk, {})
        if not raw or raw.get("count", 0) == 0:
            continue
        dir_cat = ("↑" if sig in BULLISH_SIGNALS else "↓" if sig in BEARISH_SIGNALS else "—")
        star = _sig(dr.get("p_value", 1.0)) if sig not in NEUTRAL_SIGNALS else "—"
        dir_mean_s  = _pct(dr.get("mean", 0.0))  if sig not in NEUTRAL_SIGNALS else "—"
        dir_wr_s    = _pct_abs(dr.get("win_rate", 0.0)) if sig not in NEUTRAL_SIGNALS else "—"
        dir_sharpe_s = _f2(dr.get("sharpe", 0.0)) if sig not in NEUTRAL_SIGNALS else "—"
        lines.append(
            f"| {sig} | {dir_cat} | {_pct(raw['mean'])} | {_pct_abs(raw['win_rate'])} | "
            f"{_f2(raw['sharpe'])} | {dir_mean_s} | {dir_wr_s} | {dir_sharpe_s}{star} | "
            f"{dr.get('p_value', 1.0):.3f} |"
        )

    # ── Layer 2 ──
    lines += ["", f"## 2. Signal × Market Regime — DIRECTIONAL (T+{primary_horizon}d)", ""]
    rh  = "| Signal |" + "".join(f" {r} Mean | {r} WR | {r} N |" for r in regimes)
    rs  = "|--------|" + "".join("------:|------:|-----:|" for _ in regimes)
    lines += [rh, rs]
    for sig in SIGNAL_ORDER:
        if sig in NEUTRAL_SIGNALS:
            continue
        line = f"| {sig} |"
        for r in regimes:
            m = layer2_results[sig].get(r, {})
            n = m.get("count", 0)
            if n == 0:
                line += " — | — | 0 |"
            else:
                line += f" {_pct(m['mean'])} | {_pct_abs(m['win_rate'])} | {n:,} |"
        lines.append(line)

    # ── Layer 3 ──
    lines += ["", f"## 3. Signal × P_Bullish — DIRECTIONAL (T+{primary_horizon}d)", ""]
    ch = "| Signal |" + "".join(f" {b} Mean | {b} WR |" for b in P_BULLISH_BINS)
    cs = "|--------|" + "".join("------:|------:|" for _ in P_BULLISH_BINS)
    lines += [ch, cs]
    for sig in SIGNAL_ORDER:
        if sig in NEUTRAL_SIGNALS:
            continue
        line = f"| {sig} |"
        for b in P_BULLISH_BINS:
            m = layer3_results[sig].get(b, {})
            n = m.get("count", 0)
            line += (" — | — |" if n == 0
                     else f" {_pct(m['mean'])} | {_pct_abs(m['win_rate'])} |")
        lines.append(line)

    # ── Layer 4 ──
    lines += ["", f"## 4. Risk Metrics (T+{primary_horizon}d)", ""]
    lines += [
        "| Signal | N | AvgMDD | WorstMDD | MDD>5% | Calmar(ann) | Sortino(ann) |",
        "|--------|--:|-------:|---------:|-------:|------------:|-------------:|",
    ]
    for sig in SIGNAL_ORDER:
        m = layer4_results[sig].get(hk, {})
        if not m or m.get("count", 0) == 0:
            continue
        lines.append(
            f"| {sig} | {m['count']:,} | {_pct(m['avg_mdd'])} | "
            f"{_pct(m['worst_mdd'])} | {_pct_abs(m['pct_mdd_over_5'])} | "
            f"{_f2(m['calmar'])} | {_f2(m['sortino'])} |"
        )

    # ── Layer 5 ──
    lines += ["", f"## 5. Signal Action Map (T+{primary_horizon}d, sorted by Dir Sharpe ↓)", ""]
    lines += [
        "| Signal | Direction | Action | PosSize | Dir Mean | Dir WR | Dir Sharpe | p |",
        "|--------|-----------|--------|--------:|---------:|-------:|-----------:|---|",
    ]
    for r in layer5_rows:
        sig     = r["signal"]
        pos_str = (f"{r['pos_size']*100:.0f}%" if r["pos_size"] is not None else "p_bullish×")
        is_neut = sig in NEUTRAL_SIGNALS
        star    = _sig(r["dir_p_value"]) if not is_neut else ""
        p_str       = "—" if is_neut else f"{r['dir_p_value']:.3f}"
        dir_mean_s  = "—" if is_neut else _pct(r["dir_mean"])
        dir_wr_s    = "—" if is_neut else _pct_abs(r["dir_win_rate"])
        dir_sh_s    = "—" if is_neut else _f2(r["dir_sharpe"]) + star
        lines.append(
            f"| {sig} | {r['direction_cat']} | {r['action']} | {pos_str} | "
            f"{dir_mean_s} | {dir_wr_s} | {dir_sh_s} | {p_str} |"
        )

    lines += [
        "",
        "---",
        "> **RAW return** = forward price return — đo biến động giá thực tế.",
        "> **DIR return** = raw × signal_direction — đo chất lượng dự đoán của signal.",
        "> **Action** phụ thuộc vào context execution (có short không, Kelly sizing, v.v.).",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    log.info(f"Markdown exported: {output_path}")


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Signal Performance Analyzer v3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python signal_performance.py
  python signal_performance.py --from 2025-01-01 --to 2026-03-20 --horizon 5
  python signal_performance.py --mode directional --allow-short
  python signal_performance.py --export-csv --export-md
        """,
    )
    parser.add_argument("--from",  dest="date_from", default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--to",    dest="date_to",   default=None, help="End date   YYYY-MM-DD")
    parser.add_argument("--horizon", type=int, default=5,
                        help="Primary horizon for Layers 2-5 (default: 5)")
    parser.add_argument("--mode", choices=["raw", "dir", "both"], default="both",
                        help="Display mode for Layer 1 (default: both)")
    parser.add_argument("--win-threshold", type=float, default=0.0,
                        help="Win/loss threshold (default: 0.0)")
    parser.add_argument("--allow-short", action="store_true",
                        help="BÁN MẠNH → SHORT instead of EXIT_FULL")
    parser.add_argument("--export-csv", action="store_true")
    parser.add_argument("--export-md",  action="store_true")
    parser.add_argument("--db",      default=None,  help="Custom DB path")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    db_path = Path(args.db) if args.db else DB_PATH
    if not db_path.exists():
        log.error(f"Database not found: {db_path}")
        sys.exit(1)

    # Local horizons — không mutate global
    horizons = sorted(set(DEFAULT_HORIZONS + ([args.horizon] if args.horizon not in DEFAULT_HORIZONS else [])))
    primary  = args.horizon

    print_sep("═")
    print("  📊 SIGNAL PERFORMANCE ANALYZER  v3.0")
    print_sep("═")
    print(f"  Database       : {db_path}")
    print(f"  Date range     : {args.date_from or 'ALL'} → {args.date_to or 'ALL'}")
    print(f"  Primary horizon: T+{primary}d")
    print(f"  All horizons   : {', '.join(f'T+{h}d' for h in horizons)}")
    print(f"  Mode           : {args.mode.upper()}")
    print(f"  Win threshold  : return ≥ {args.win_threshold:.1%}")
    print(f"  Short allowed  : {'YES' if args.allow_short else 'NO'}")
    print(f"  numpy          : {'✅ vectorized MDD' if HAS_NUMPY else '⚠ fallback pure-Python'}")
    print()

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    log.info("Loading data...")
    symbol_data = load_data(db_path, args.date_from, args.date_to)
    if not symbol_data:
        log.error("No data loaded. Check DB path and date range.")
        sys.exit(1)

    # ── Step 2: Forward returns ───────────────────────────────────────────────
    log.info("Computing forward returns...")
    all_records: List[ForwardRecord] = []
    for records in symbol_data.values():
        all_records.extend(compute_forward_returns(records, horizons))
    log.info(f"Computed {len(all_records):,} signal events with forward returns")

    if not all_records:
        log.warning("No forward records. Check data range / data availability.")
        sys.exit(0)

    dates      = [r.base.scan_date for r in all_records]
    date_range = (min(dates), max(dates))
    wt         = args.win_threshold

    # ── Step 3: Layer 1 ───────────────────────────────────────────────────────
    log.info("Layer 1: Signal returns (raw + directional)...")
    l1 = layer1_signal_returns(all_records, horizons, win_threshold=wt)
    print_layer1(l1, horizons, mode=args.mode)

    # ── Step 4: Layer 2 ───────────────────────────────────────────────────────
    log.info("Layer 2: Market regime analysis...")
    l2, regimes = layer2_regime_analysis(all_records, primary, win_threshold=wt, ret_field="dir")
    print_layer2(l2, regimes, primary, ret_field="dir")

    # ── Step 5: Layer 3 ───────────────────────────────────────────────────────
    log.info("Layer 3: P_bullish confidence analysis...")
    l3 = layer3_confidence_analysis(all_records, primary, win_threshold=wt, ret_field="dir")
    print_layer3(l3, primary, ret_field="dir")

    # ── Step 6: Layer 4 ───────────────────────────────────────────────────────
    log.info("Layer 4: Risk metrics...")
    l4 = layer4_risk_metrics(l1, horizons)
    print_layer4(l4, horizons)

    # ── Step 7: Layer 5 ───────────────────────────────────────────────────────
    log.info("Layer 5: Signal action map...")
    l5 = layer5_action_map(l1, primary, allow_short=args.allow_short)
    print_layer5(l5, primary, allow_short=args.allow_short)

    # ── Step 8: Export ────────────────────────────────────────────────────────
    # Nếu không chỉ định flag nào → export cả hai (default)
    neither_specified = not args.export_csv and not args.export_md
    do_csv = args.export_csv or neither_specified
    do_md  = args.export_md  or neither_specified

    if do_csv:
        export_csv(l1, l5, horizons, REPORTS_DIR / "signal_performance_v3.csv")
    if do_md:
        export_markdown(
            l1, l2, l3, l4, l5,
            regimes, horizons, primary,
            REPORTS_DIR / "signal_performance_v3.md",
            date_range, args.allow_short,
        )

    print()
    print_sep("═")
    print("  ✅ ANALYSIS COMPLETE")
    print_sep("═")


if __name__ == "__main__":
    main()