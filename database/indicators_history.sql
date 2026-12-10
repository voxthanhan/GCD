-- Screener Indicators History Schema
-- Lưu trữ các chỉ báo kỹ thuật (RSI, MFI, ADX...) theo ngày quét

CREATE TABLE IF NOT EXISTS screener_indicators_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    scan_date DATE NOT NULL,
    
    -- Price (OHLC)
    close REAL,
    open REAL,                    -- Open price (for realistic entry in forward returns)
    high REAL,                    -- High price (intraday)
    low REAL,                     -- Low price (for accurate max drawdown)
    
    -- Oscillators
    rsi REAL,                     -- Relative Strength Index (0-100)
    mfi REAL,                     -- Money Flow Index (0-100)
    
    -- Trend Strength
    adx REAL,                     -- Average Directional Index
    plus_di REAL,                 -- +DI
    minus_di REAL,                -- -DI
    
    -- Volatility
    atr_pct REAL,                 -- ATR as % of price
    
    -- Volume Analysis
    volume_ratio REAL,            -- Current vol / 20-day avg
    volume_ratio_3d_avg REAL,     -- 3-day avg vol / 20-day avg (dry-up detection)
    clv REAL,                     -- Close Location Value (-1 to +1)
    
    -- MACD
    macd_histogram REAL,
    
    -- Additional
    rsi_divergence TEXT DEFAULT 'NONE',  -- RSI divergence classification
    vwap REAL,
    relative_strength REAL,       -- vs VNINDEX
    distance_to_resistance REAL,
    risk_reward REAL,
    
    -- Market Regime
    market_regime TEXT,           -- STRONG_TREND, MODERATE_TREND, SIDEWAY
    
    -- Extra (JSON for future expansion)
    extra_details TEXT,
    
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(symbol, scan_date)
);

-- Index cho truy vấn nhanh
CREATE INDEX IF NOT EXISTS idx_indicators_symbol_date ON screener_indicators_history(symbol, scan_date);
