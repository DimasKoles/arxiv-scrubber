# arxiv_scrubber

arxiv_scrubber is a self-hosted assistant for one researcher. It reads new arXiv announcements in the categories you choose, finds papers relevant to your topics and methods, and checks the strongest matches against your research claims. The result is a private daily digest with directly related work, method-related work, and evidence-backed claim verdicts.

![Example digest using recorded arXiv test data](docs/images/digest-example.svg)

## For researchers

Detailed guides: [English](docs/user-guide/en.md) · [Русский](docs/user-guide/ru.md) · [Українська](docs/user-guide/uk.md)

Quick start:

1. Install Docker Desktop (Windows or macOS) or Docker Engine with the Compose plugin (Linux).
2. Download and extract a release archive from [GitHub Releases](https://github.com/DimasKoles/arxiv-scrubber/releases).
3. Open a terminal in that folder and run `docker compose up -d --build`.
4. Open http://127.0.0.1:8000 in a browser.
5. Follow the on-screen setup, connect a model, and create your interest profile.

After setup, **Overview** is the home page: it brings together your profile, connections, schedule, latest digest, today's spending, counters and the lists behind them. **Ask about papers** answers a question in your interface language from the papers already collected: up to five papers, each with a short explanation and a passage quoted from its abstract; questions have their own daily limit inside the spending budget. **Analytics** provides local charts and tables by announce day and category, method groups with the model's reasons, and claim trends; it never loads chart data from the internet. The **?** buttons beside fields and blocks explain what each item is, why it is requested, how it is used, and give an example. The full guides explain the counting rules for paper versions and verdicts.

## For developers

### Development commands

```bash
uv sync --all-extras --dev
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

### Install and run with Docker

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

### Development only: local mode without password sign-in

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

### Experimental ChatGPT subscription

The ChatGPT subscription profile is experimental and off by default. It is not
enabled because the product's isolation for its sign-in material is still being
evaluated. Use a supported API-key connection instead unless you are explicitly
testing this profile.

After a diagnostic runner is signed in, use the credential canary without
printing any credential value:

```bash
ARXIV_SCRUBBER_CODEX_CANARY=1 uv run pytest -q -m owner_signin tests/test_deployment.py
```

## License

Project source is released under the [MIT License](LICENSE). The bundled [htmx 2.0.4](https://github.com/bigskysoftware/htmx/tree/v2.0.4) uses the [Zero-Clause BSD license](licenses/htmx-2.0.4.txt). The bundled [Apache ECharts 6.1.0](https://echarts.apache.org/) (`src/arxiv_scrubber/web/static/echarts.min.js`) uses the [Apache License 2.0](licenses/echarts-LICENSE); see also its [NOTICE](licenses/echarts-NOTICE) and the [d3 license](licenses/echarts-LICENSE-d3) for code it includes.
