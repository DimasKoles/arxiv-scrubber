FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md alembic.ini babel.cfg ./
COPY src ./src
COPY scripts ./scripts
RUN uv sync --locked --no-dev --group embed && uv run --no-sync python scripts/i18n.py compile

FROM python:3.12-slim AS app

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y tzdata-legacy \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser \
    && mkdir /data /cli-secret \
    && chown appuser:appuser /data /cli-secret

COPY --from=builder --chown=appuser:appuser /app/.venv ./.venv
COPY --from=builder --chown=appuser:appuser /app/src ./src
COPY --chown=appuser:appuser alembic.ini ./
COPY --chown=appuser:appuser docs/features/research-digest/migrations ./docs/features/research-digest/migrations

USER appuser
ENV PATH="/app/.venv/bin:${PATH}"

VOLUME ["/data"]
EXPOSE 8000
CMD ["arxiv-scrubber", "web", "--host", "0.0.0.0"]

FROM app AS cli-runner

USER root
RUN apt-get update \
    && apt-get install --no-install-recommends -y nodejs npm \
    && npm install --global @openai/codex@0.172.0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir /cli-auth \
    && chown appuser:appuser /cli-auth

USER appuser
ENV CODEX_HOME=/cli-auth
CMD ["arxiv-scrubber", "cli-runner", "--host", "0.0.0.0", "--port", "8001"]
