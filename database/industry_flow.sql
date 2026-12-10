-- Industry Flow History Schema
-- Lưu trữ dòng tiền ngành theo ngày (30 ngày gần nhất)

CREATE TABLE IF NOT EXISTS industry_flow_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sector TEXT NOT NULL,
    flow_date DATE NOT NULL,
    net_mf REAL,              -- Tổng Net Money Flow (normalized -100 to +100)
    volume_surge REAL,        -- Sector Vol / Avg 20 phiên
    price_roc_5d REAL,        -- Rate of Change 5 phiên (%)
    flow_5d_trend REAL,       -- Slope của MF 5 ngày (momentum)
    signal TEXT,              -- 'STRONG_INFLOW', 'INFLOW', 'OUTFLOW', 'STRONG_OUTFLOW', 'NEUTRAL'
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(sector, flow_date)
);

-- Indexes để query nhanh
CREATE INDEX IF NOT EXISTS idx_industry_flow_date ON industry_flow_history(flow_date);
CREATE INDEX IF NOT EXISTS idx_industry_flow_sector ON industry_flow_history(sector);
