-- research-digest 06: job table (ADR-0007) and spend ledger
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    type TEXT NOT NULL CHECK (type IN ('poll_announcements', 'ingest_announcement', 'embed_profile', 'screen',
                                       'analyse_paper', 'extract_draft', 'import_papers', 'search', 'housekeeping')),
    payload TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(payload)),
    idempotency_key TEXT,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 5,
    next_run_at TEXT NOT NULL,
    locked_at TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_jobs_status_next_run ON jobs (status, next_run_at);
CREATE UNIQUE INDEX IF NOT EXISTS ux_jobs_idempotency_open ON jobs (idempotency_key)
    WHERE idempotency_key IS NOT NULL AND status IN ('queued', 'running');

CREATE TABLE IF NOT EXISTS spend_entries (
    id INTEGER PRIMARY KEY,
    day TEXT NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('screen', 'analyse', 'extract', 'search', 'eval')),
    job_id INTEGER REFERENCES jobs (id) ON DELETE SET NULL,
    model TEXT NOT NULL,
    reserved_micros INTEGER NOT NULL CHECK (reserved_micros >= 0),
    actual_micros INTEGER CHECK (actual_micros >= 0),
    status TEXT NOT NULL CHECK (status IN ('reserved', 'settled', 'released')),
    created_at TEXT NOT NULL,
    settled_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_spend_entries_day ON spend_entries (day);
CREATE INDEX IF NOT EXISTS ix_spend_entries_job ON spend_entries (job_id);
