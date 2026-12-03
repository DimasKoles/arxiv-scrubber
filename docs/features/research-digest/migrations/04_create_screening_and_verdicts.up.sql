-- research-digest 04: searches, screenings, claim verdicts
CREATE TABLE IF NOT EXISTS searches (
    id INTEGER PRIMARY KEY,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'ready', 'failed')),
    last_error TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    CHECK (period_end >= period_start)
);

CREATE TABLE IF NOT EXISTS screenings (
    id INTEGER PRIMARY KEY,
    paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
    announcement_id INTEGER REFERENCES announcements (id) ON DELETE CASCADE,
    search_id INTEGER REFERENCES searches (id) ON DELETE CASCADE,
    paper_version INTEGER NOT NULL,
    rank_similarity REAL NOT NULL,
    score INTEGER CHECK (score BETWEEN 0 AND 100),
    reason TEXT,
    status TEXT NOT NULL CHECK (status IN ('ranked', 'scored', 'ranked_only_budget', 'screened_only_budget',
                                           'analysis_queued', 'analysed', 'analysis_failed')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK ((announcement_id IS NULL) <> (search_id IS NULL))
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_screenings_announcement_paper ON screenings (announcement_id, paper_id);
CREATE UNIQUE INDEX IF NOT EXISTS ux_screenings_search_paper ON screenings (search_id, paper_id);
CREATE INDEX IF NOT EXISTS ix_screenings_paper ON screenings (paper_id);

CREATE TABLE IF NOT EXISTS verdicts (
    id INTEGER PRIMARY KEY,
    paper_version_id INTEGER NOT NULL REFERENCES paper_versions (id) ON DELETE CASCADE,
    claim_id INTEGER NOT NULL REFERENCES claims (id),
    verdict TEXT NOT NULL CHECK (verdict IN ('supports', 'contradicts', 'extends', 'unrelated', 'unclear')),
    quote TEXT,
    explanation TEXT,
    model TEXT NOT NULL,
    stale_reason TEXT CHECK (stale_reason IN ('new_version', 'claim_changed')),
    created_at TEXT NOT NULL,
    CHECK (verdict IN ('unrelated', 'unclear') OR quote IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS ix_verdicts_paper_version ON verdicts (paper_version_id);
CREATE INDEX IF NOT EXISTS ix_verdicts_claim ON verdicts (claim_id);
