-- research-digest 02: interest profile, research claims, profile vectors
CREATE TABLE IF NOT EXISTS profile_categories (
    category TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_topics (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('topic', 'keyword')),
    text TEXT NOT NULL CHECK (length(text) BETWEEN 1 AND 500),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL CHECK (length(text) BETWEEN 1 AND 1000),
    source TEXT NOT NULL CHECK (source IN ('manual', 'own_paper', 'draft')),
    source_ref TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    deleted_at TEXT
);

-- requires the sqlite-vec extension to be loaded on the connection
CREATE VIRTUAL TABLE IF NOT EXISTS vec_profile_items USING vec0 (
    item_key TEXT PRIMARY KEY,
    embedding float[384]
);
