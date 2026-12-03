# Operations

## Install

Install Docker Engine and the Docker Compose plugin on the host. Clone this
repository, change into its directory, and start both services:

```bash
docker compose up -d --build
```

`web` runs database migrations before it accepts requests. `worker` checks the
shared database every five seconds and starts claiming jobs only after the schema
is at the Alembic head. Both services share the named `data` volume at `/data`.
It contains the SQLite database, uploaded drafts, generated session secret, and
automatic backups. The sentence-transformers model cache is kept at
`/data/models` when embedding jobs are enabled.

The web service is intentionally bound to `127.0.0.1:8000`; complete the setup
wizard there after the first start. Confirm the service is live with:

```bash
curl --fail http://127.0.0.1:8000/healthz
```

## Upgrade

Check out or pull the desired release and rerun the start command:

```bash
docker compose up -d --build
```

Before upgrading a database that is not already at the current schema revision,
the web service saves a SQLite-consistent copy to `/data/backups/`. The ten most
recent automatic backups are retained. If an upgrade must be rolled back, stop
the stack, restore a backup, check out the earlier release, then start it again.

## Backup and restore

For a manual backup, stop both services first so the SQLite file is not changing,
then copy it out of the stopped `web` container and keep the copy outside
Docker-managed storage:

```bash
docker compose stop
docker compose cp web:/data/arxiv_scrubber.sqlite3 ./arxiv_scrubber-backup.sqlite3
```

To restore, stop the stack, remove the old SQLite write-ahead-log files, copy
the saved file back into the existing `web` container, reset its ownership, and
start the target application version:

```bash
docker compose stop
docker compose run --rm --no-deps --user root web sh -c \
  'rm -f /data/arxiv_scrubber.sqlite3-wal /data/arxiv_scrubber.sqlite3-shm'
docker compose cp ./arxiv_scrubber-backup.sqlite3 web:/data/arxiv_scrubber.sqlite3
docker compose run --rm --no-deps --user root web \
  chown 10001:10001 /data/arxiv_scrubber.sqlite3
docker compose up -d --build
```

The automatic backups in `data/backups/` are a convenient source for a migration
rollback, but are not a substitute for off-host backups. After restoring, verify
the application with `curl --fail http://127.0.0.1:8000/healthz`.

## Logs

Both services write structured JSON logs to standard output. View them with:

```bash
docker compose logs --follow web worker
```

## Expose through Caddy

Keep the Compose port bound to localhost and terminate TLS in a reverse proxy.
For example, a Caddyfile on the same host can contain:

```caddyfile
digest.example.com {
    reverse_proxy 127.0.0.1:8000
}
```

Replace `digest.example.com` with the host name you control, then reload Caddy.
Set `ARXIV_SCRUBBER_SESSION_HTTPS_ONLY=true` in the host environment before
starting the stack for an HTTPS deployment so session cookies are sent only over
TLS:

```bash
ARXIV_SCRUBBER_SESSION_HTTPS_ONLY=true docker compose up -d --build
```
