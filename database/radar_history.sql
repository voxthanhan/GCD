-- Schema SQL cho Radar History
-- Lưu snapshot radar data mỗi phiên để tracking historical trends

CREATE TABLE IF NOT EXISTS radar_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_date DATE NOT NULL,
    
    -- Market Trend Assessment
    combined_score REAL DEFAULT 0,
    market_state TEXT DEFAULT 'NEUTRAL',
    signal_score REAL DEFAULT 0,
    rs_score REAL DEFAULT 0,
    sector_score REAL DEFAULT 0,
    confidence INTEGER DEFAULT 50,
    
    -- Market Breadth Stats
    total_stocks INTEGER DEFAULT 0,
    bullish_pct REAL DEFAULT 0,
    bearish_pct REAL DEFAULT 0,
    momentum_positive_pct REAL DEFAULT 0,
    avg_rs_ibd REAL DEFAULT 50,
    rs_leaders_count INTEGER DEFAULT 0,
    
    -- Market Velocity (v2.0)
    breadth_velocity REAL DEFAULT 0,
    momentum_velocity REAL DEFAULT 0,
    combined_velocity REAL DEFAULT 0,
    velocity_interpretation TEXT DEFAULT 'STABLE',
    
    -- Market Divergence (v2.0)
    divergence_type TEXT DEFAULT 'NONE',
    divergence_strength INTEGER DEFAULT 0,
    
    -- Market Regime (v2.0)
    regime TEXT DEFAULT 'RANGING',
    regime_confidence INTEGER DEFAULT 50,
    regime_strength REAL DEFAULT 0,
    avg_atr_pct REAL DEFAULT 0,
    
    -- Rotation Phase (v2.1)
    rotation_phase TEXT DEFAULT 'UNKNOWN',
    rotation_phase_confidence INTEGER DEFAULT 0,
    
    -- Market Forecast (v2.0)
    bullish_probability REAL DEFAULT 0.33,
    bearish_probability REAL DEFAULT 0.33,
    sideways_probability REAL DEFAULT 0.34,
    expected_direction TEXT DEFAULT 'SIDEWAYS',
    
    -- Risk Assessment
    risk_score INTEGER DEFAULT 50,
    risk_level TEXT DEFAULT 'MEDIUM',
    
    -- Leading Indicators (v2.0)
    new_highs_count INTEGER DEFAULT 0,
    new_lows_count INTEGER DEFAULT 0,
    advance_decline_ratio REAL DEFAULT 1.0,
    
    -- Action Recommendation
    action TEXT DEFAULT 'WAIT',
    traffic_light TEXT DEFAULT 'CAUTION',
    position_sizing TEXT DEFAULT 'NONE',
    
    -- VN-Index Tracking (v2.2)
    index_change_pct REAL DEFAULT NULL,  -- VNINDEX daily % change
    
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(scan_date)
);

-- Index cho truy vấn theo ngày
CREATE INDEX IF NOT EXISTS idx_radar_history_date ON radar_history(scan_date);

-- Index cho truy vấn theo market_state
CREATE INDEX IF NOT EXISTS idx_radar_history_state ON radar_history(market_state);

-- Index cho truy vấn theo regime
CREATE INDEX IF NOT EXISTS idx_radar_history_regime ON radar_history(regime);
