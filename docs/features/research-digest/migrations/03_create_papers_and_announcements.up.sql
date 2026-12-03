-- research-digest 03: announcements, papers, versions, full texts, paper vectors
CREATE TABLE IF NOT EXISTS announcements (
    id INTEGER PRIMARY KEY,
    announce_date TEXT NOT NULL,
    category TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'ready', 'no_announcement', 'unavailable')),
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    published_at TEXT,
    ready_at TEXT,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_announcements_date_category ON announcements (announce_date, category);
CREATE INDEX IF NOT EXISTS ix_announcements_status ON announcements (status);

CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY,
    arxiv_id TEXT NOT NULL UNIQUE,
    latest_version INTEGER NOT NULL CHECK (latest_version >= 1),
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    authors TEXT NOT NULL CHECK (json_valid(authors)),
    categories TEXT NOT NULL CHECK (json_valid(categories)),
    submitted_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_versions (
    id INTEGER PRIMARY KEY,
    paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
    version INTEGER NOT NULL CHECK (version >= 1),
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_paper_versions_paper_version ON paper_versions (paper_id, version);

CREATE TABLE IF NOT EXISTS paper_texts (
    paper_version_id INTEGER PRIMARY KEY REFERENCES paper_versions (id) ON DELETE CASCADE,
    source TEXT NOT NULL CHECK (source IN ('html', 'pdf')),
    text TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS announcement_papers (
    announcement_id INTEGER NOT NULL REFERENCES announcements (id) ON DELETE CASCADE,
    paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('new', 'cross', 'replaced')),
    PRIMARY KEY (announcement_id, paper_id)
);
CREATE INDEX IF NOT EXISTS ix_announcement_papers_paper ON announcement_papers (paper_id);

CREATE VIRTUAL TABLE IF NOT EXISTS vec_papers USING vec0 (
    paper_id INTEGER PRIMARY KEY,
    embedding float[384]
);
