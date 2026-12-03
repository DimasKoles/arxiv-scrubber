-- research-digest 05: feedback, missed-paper reports, imports, drafts, proposals
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY,
    screening_id INTEGER REFERENCES screenings (id) ON DELETE CASCADE,
    verdict_id INTEGER REFERENCES verdicts (id) ON DELETE CASCADE,
    paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
    mark TEXT NOT NULL CHECK (mark IN ('relevant', 'not_relevant', 'agree', 'disagree')),
    created_at TEXT NOT NULL,
    CHECK ((screening_id IS NOT NULL AND verdict_id IS NULL AND mark IN ('relevant', 'not_relevant'))
        OR (verdict_id IS NOT NULL AND screening_id IS NULL AND mark IN ('agree', 'disagree')))
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_feedback_screening ON feedback (screening_id);
CREATE UNIQUE INDEX IF NOT EXISTS ux_feedback_verdict ON feedback (verdict_id);
CREATE INDEX IF NOT EXISTS ix_feedback_paper ON feedback (paper_id);

CREATE TABLE IF NOT EXISTS missed_reports (
    id INTEGER PRIMARY KEY,
    arxiv_id TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS imports (
    id INTEGER PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'ready', 'failed')),
    last_error TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS import_items (
    id INTEGER PRIMARY KEY,
    import_id INTEGER NOT NULL REFERENCES imports (id) ON DELETE CASCADE,
    arxiv_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'found', 'not_found', 'done', 'budget_reached'))
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_import_items_import_arxiv ON import_items (import_id, arxiv_id);

CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes BETWEEN 1 AND 52428800),
    consent_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('stored', 'queued', 'extracting', 'unreadable', 'done', 'failed')),
    error TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY,
    import_id INTEGER REFERENCES imports (id) ON DELETE CASCADE,
    draft_id INTEGER REFERENCES drafts (id) ON DELETE CASCADE,
    arxiv_id TEXT,
    kind TEXT NOT NULL CHECK (kind IN ('topic', 'claim')),
    text TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('proposed', 'confirmed', 'rejected')),
    created_at TEXT NOT NULL,
    CHECK ((import_id IS NULL) <> (draft_id IS NULL))
);
CREATE INDEX IF NOT EXISTS ix_proposals_import ON proposals (import_id);
CREATE INDEX IF NOT EXISTS ix_proposals_draft ON proposals (draft_id);
