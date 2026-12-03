-- research-digest 01: researcher account, settings, sign-in attempts
CREATE TABLE IF NOT EXISTS researchers (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    username TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    claims_disclosure_ack_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    daily_budget_micros INTEGER NOT NULL DEFAULT 2000000 CHECK (daily_budget_micros >= 0),
    provider_base_url TEXT,
    provider_api_key TEXT,
    model_screen TEXT,
    model_analyse TEXT,
    model_extract TEXT,
    top_n INTEGER NOT NULL DEFAULT 40 CHECK (top_n BETWEEN 0 AND 500),
    analysis_threshold INTEGER NOT NULL DEFAULT 70 CHECK (analysis_threshold BETWEEN 0 AND 100),
    embedding_model TEXT NOT NULL DEFAULT 'BAAI/bge-small-en-v1.5',
    profile_revision INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signin_attempts (
    id INTEGER PRIMARY KEY,
    attempted_at TEXT NOT NULL,
    success INTEGER NOT NULL CHECK (success IN (0, 1))
);
CREATE INDEX IF NOT EXISTS ix_signin_attempts_attempted_at ON signin_attempts (attempted_at);
