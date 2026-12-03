"""Background-worker command."""

from __future__ import annotations

import argparse

from arxiv_scrubber.adapters.store.migrate import wait_for_migrations
from arxiv_scrubber.config import load_config
from arxiv_scrubber.logging import configure
from arxiv_scrubber.worker.main import run


def run_worker(_: argparse.Namespace) -> int:
    """Wait for web migrations, then start the durable job worker."""
    config = load_config()
    logger = configure("worker")
    logger.info("waiting for database migrations")
    wait_for_migrations(config)
    run(config)
    return 0
