DROP INDEX IF EXISTS ix_spend_entries_job;
DROP INDEX IF EXISTS ix_spend_entries_day;
DROP TABLE IF EXISTS spend_entries;
DROP INDEX IF EXISTS ux_jobs_idempotency_open;
DROP INDEX IF EXISTS ix_jobs_status_next_run;
DROP TABLE IF EXISTS jobs;
