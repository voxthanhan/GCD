-- Schema SQL cho Stock AI Application
-- Bảng lưu phiên phân tích

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    title TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Bảng lưu tin nhắn trong phiên
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'ai')),
    content TEXT NOT NULL,
    attachments TEXT,  -- JSON array của đường dẫn file
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

-- Index cho tìm kiếm nhanh
CREATE INDEX IF NOT EXISTS idx_sessions_symbol ON sessions(symbol);
CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created_at);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);

-- Bảng lưu danh sách cổ phiếu (watchlist)
CREATE TABLE IF NOT EXISTS watchlists (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    is_system INTEGER DEFAULT 0,  -- 1 = danh sách mặc định, không cho xóa
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Bảng lưu mã cổ phiếu trong watchlist
CREATE TABLE IF NOT EXISTS watchlist_stocks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    watchlist_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    added_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (watchlist_id) REFERENCES watchlists(id) ON DELETE CASCADE,
    UNIQUE(watchlist_id, symbol)
);

-- Index cho watchlist
CREATE INDEX IF NOT EXISTS idx_watchlist_stocks_watchlist ON watchlist_stocks(watchlist_id);

-- Bảng lưu lịch sử điểm screener
CREATE TABLE IF NOT EXISTS screener_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    scan_date DATE NOT NULL,
    total_score REAL,
    trend_score REAL,
    momentum_score REAL,
    volume_score REAL,
    volatility_score REAL,
    rs_ibd INTEGER DEFAULT 50,  -- IBD-style RS ranking (1-99)
    mansfield_rs REAL DEFAULT 0,  -- Mansfield RS (% above/below 52w MA)
    signal TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(symbol, scan_date)  -- Mỗi cổ phiếu chỉ 1 điểm/ngày
);

-- Index cho truy vấn lịch sử điểm
CREATE INDEX IF NOT EXISTS idx_screener_symbol_date ON screener_history(symbol, scan_date);

-- Bảng lưu lịch sử Market Structure (Volume Profile, Z-Score, MSB/CHoCH, etc.)
CREATE TABLE IF NOT EXISTS market_structure_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    scan_date DATE NOT NULL,
    
    -- Volume Profile
    poc REAL DEFAULT 0,           -- Point of Control
    poc_slope REAL DEFAULT 0,     -- POC Slope (accumulation/distribution)
    vah REAL DEFAULT 0,           -- Value Area High
    val REAL DEFAULT 0,           -- Value Area Low
    lvn_zones TEXT DEFAULT NULL,  -- JSON-encoded list of [low, high] LVN zones
    
    -- Price Extension (Z-Score based)
    z_score_poc REAL DEFAULT 0,   -- Z-Score vs POC
    z_score_vah REAL DEFAULT 0,   -- Z-Score vs VAH
    z_score_val REAL DEFAULT 0,   -- Z-Score vs VAL
    extension_direction TEXT DEFAULT 'NEUTRAL',  -- UPSIDE, DOWNSIDE, NEUTRAL
    
    -- Market Structure (MSB/CHoCH)
    msb_type TEXT DEFAULT 'NONE',           -- BULLISH, BEARISH, NONE
    structure_bias TEXT DEFAULT 'NEUTRAL',  -- BULLISH, BEARISH, NEUTRAL
    
    -- Supply/Demand Zones
    current_zone TEXT DEFAULT 'NEUTRAL',    -- DEMAND, SUPPLY, NEUTRAL
    zone_test_score REAL DEFAULT 50,        -- 0-100
    
    -- Liquidity Sweep
    sweep_type TEXT DEFAULT 'NONE',         -- STOP_HUNT_LOW, STOP_HUNT_HIGH, NONE
    sweep_confirmed INTEGER DEFAULT 0,      -- 0 or 1

    -- VCP / Pocket Pivot
    vcp_detected INTEGER DEFAULT 0,         -- 0 or 1
    vcp_confidence REAL DEFAULT 0,          -- 0-100
    vcp_pivot_price REAL DEFAULT 0,         -- breakout pivot
    vcp_tightness_last REAL DEFAULT 100,    -- last-contraction tightness (%)
    pocket_pivot_detected INTEGER DEFAULT 0,
    pocket_pivot_confidence REAL DEFAULT 0,

    -- Stage Analysis
    stage INTEGER DEFAULT 0,
    stage_name TEXT DEFAULT 'UNKNOWN',
    stage_confidence REAL DEFAULT 0,
    stage_transition_signal TEXT DEFAULT '',
    stage_confirmed INTEGER DEFAULT 0,
    stage_confirmation_days INTEGER DEFAULT 0,
    stage_probabilities TEXT DEFAULT NULL,

    -- Fibonacci Levels (computed by core.data.fibonacci)
    fib_direction TEXT DEFAULT 'NEUTRAL',        -- UPTREND, DOWNTREND, NEUTRAL
    fib_zone TEXT DEFAULT 'NEUTRAL',             -- GOLDEN_ZONE, DEEP_RETRACE, SHALLOW, EXTENSION, BREAKDOWN, BETWEEN, NEUTRAL
    fib_confluence_score REAL DEFAULT 0,         -- 0-100 confluence with other S/R
    fib_support REAL DEFAULT 0,                  -- Nearest Fibonacci support below price
    fib_resistance REAL DEFAULT 0,               -- Nearest Fibonacci resistance above price
    
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(symbol, scan_date)
);

-- Index cho market structure
CREATE INDEX IF NOT EXISTS idx_market_struct_symbol_date ON market_structure_history(symbol, scan_date);
