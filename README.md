# arxiv_scrubber

arxiv_scrubber is a self-hosted assistant for one researcher. It reads new arXiv announcements in the categories you choose, finds papers relevant to your topics and methods, and checks the strongest matches against your research claims. The result is a private daily digest with directly related work, method-related work, and evidence-backed claim verdicts.

![Example digest using recorded arXiv test data](docs/images/digest-example.svg)

## Quick start

You need Docker Engine with the Compose plugin. Clone this repository or extract the source archive. From that directory, run:

```bash
docker compose up -d --build
```

Open http://127.0.0.1:8000 and follow the setup wizard. It explains the model connection and does not make paid model calls merely by saving settings. Next, build your research profile, choose **Start your initial review**, check its paper-count and cost estimate, set a one-off limit, and explicitly confirm. The review results appear on that page as they are processed; the first daily digest appears after the next arXiv announcement is processed.

The setup wizard offers an OpenAI-compatible Base URL. For the OpenAI API, use `https://api.openai.com/v1` and create an API key in your provider account. A key is needed only when the selected provider requires one; use the in-app connection page to test and choose models.

## Development

```bash
uv sync --all-extras --dev
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

## Install and run with Docker

Install Docker Engine with the Compose plugin, then start the application from this
repository directory:

```bash
docker compose up -d --build
```

The web interface is available only on the host at http://127.0.0.1:8000. On first
start, complete the setup wizard. Docker keeps the database, uploaded drafts,
generated session secret, and automatic migration backups in the named `data`
volume. When embedding jobs are enabled, their local model cache is stored there
at `/data/models` as well.

To upgrade a checked-out deployment, update it to the desired version and run the
same command again. The web service copies an older database to
`/data/backups/` before it runs migrations. See `docs/operations.md` for backup,
restore, logs, and reverse-proxy instructions.

### Local development without password sign-in

For a single-user development stand on a Linux host, start the explicitly local
override instead of the normal Compose command:

```bash
docker compose -f compose.yaml -f compose.local-dev.yaml up -d --build
```

It enables `ARXIV_SCRUBBER_LOCAL_DEVELOPMENT` and starts the web server on the
host's loopback interface. The application also verifies the direct peer address
and permits only `localhost`, `127.0.0.1`, or `::1` in the Host header. Proxy
headers are disabled for this launch, so forwarded headers and a Compose port
mapping cannot enable password-free access. This mode automatically opens the
existing researcher profile (or the setup wizard on an empty database) and
displays a warning in the interface. Its sessions are valid only while this mode
and boundary are active; they never become password-authenticated sessions.
Return to normal password-protected operation with:

```bash
docker compose down
docker compose up -d --build
```

Do not use the local override with a reverse proxy, a remote Docker daemon, or
any network-exposed host.

On the Windows Docker Desktop configuration used for testing, Compose `host`
networking did not publish the host loopback. With Python 3.12 already
installed, run the web process directly instead:

```powershell
$env:ARXIV_SCRUBBER_DATA_DIR = Join-Path $env:LOCALAPPDATA "arxiv_scrubber-data"
$env:ARXIV_SCRUBBER_LOCAL_DEVELOPMENT = "true"
uv run python -m babel.messages.frontend compile -d src/arxiv_scrubber/locales -D messages
uv run --with tzdata --python 3.12 python -m arxiv_scrubber web --host 127.0.0.1 --port 8000
```

If the profile was first created in password-free local mode, its generated
password is not known. Set a password before returning to normal mode; until the
application offers a regular password-setting flow, create the profile with a
password in normal mode or keep using the local profile.

### Experimental ChatGPT subscription

The ChatGPT subscription profile is experimental and off by default. Leave
`ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION` off until the owner decides full
credential isolation. Although the runner disables Codex's shell and
local-image tools, Codex 0.172's `apply_patch` tool can use the sign-in and
shared-secret files as a read oracle. Full isolation requires an owner-approved
secret gateway, short-lived credential, or process/namespace split.

After an owner has signed in a diagnostic runner, they can run the credential
canary without printing any credential value:

```bash
ARXIV_SCRUBBER_CODEX_CANARY=1 uv run pytest -q -m owner_signin tests/test_deployment.py
```

## License

Project source is released under the [MIT License](LICENSE). The bundled [htmx 2.0.4](https://github.com/bigskysoftware/htmx/tree/v2.0.4) uses the [Zero-Clause BSD license](licenses/htmx-2.0.4.txt).
