"""Command-line interface for arxiv-scrubber."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from arxiv_scrubber.adapters.store.migrate import run_migrations
from arxiv_scrubber.cli_runner.service import main as run_cli_runner
from arxiv_scrubber.config import load_config
from arxiv_scrubber.eval.command import run_evaluation
from arxiv_scrubber.web.command import run_web
from arxiv_scrubber.worker.command import run_worker

Command = Callable[[argparse.Namespace], int]


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and execute the selected subcommand."""
    parser = argparse.ArgumentParser(prog="arxiv-scrubber")
    subcommands = parser.add_subparsers(dest="command", required=True)

    web_parser = subcommands.add_parser("web", help="run the web application")
    web_parser.add_argument("--host", default="127.0.0.1")
    web_parser.add_argument("--port", type=int, default=8000)
    web_parser.set_defaults(handler=run_web)

    worker_parser = subcommands.add_parser("worker", help="run the background worker")
    worker_parser.set_defaults(handler=run_worker)

    cli_runner_parser = subcommands.add_parser("cli-runner", help="run the isolated Codex CLI service")
    cli_runner_parser.add_argument("--host", default="0.0.0.0")  # noqa: S104 - compose network is the boundary
    cli_runner_parser.add_argument("--port", type=int, default=8001)
    cli_runner_parser.set_defaults(handler=lambda args: run_cli_runner(["--host", args.host, "--port", str(args.port)]))

    migrate_parser = subcommands.add_parser("migrate", help="run database migrations")
    migrate_parser.set_defaults(handler=_run_migrations)

    evaluation_parser = subcommands.add_parser("eval", help="run model evaluation")
    evaluation_parser.add_argument(
        "--sample", type=Path, required=True, help="directory containing labelled JSON sample files"
    )
    evaluation_parser.add_argument("--models", required=True, help="comma-separated candidate model identifiers")
    evaluation_parser.add_argument("--stage", choices=("screen", "analyse", "judge"), required=True)
    evaluation_parser.add_argument("--out", type=Path, required=True, help="directory for Markdown and JSON reports")
    evaluation_parser.add_argument("--budget-usd", default="1.00", help="dedicated evaluation budget (default: 1.00)")
    evaluation_parser.add_argument(
        "--explanation-language",
        choices=("en", "uk", "ru"),
        help="ask the judge and analyse stages for explanations in this language (default: the prompts as they are)",
    )
    evaluation_parser.set_defaults(handler=run_evaluation)

    arguments = parser.parse_args(argv)
    handler: Command = arguments.handler
    return handler(arguments)


def _run_migrations(_: argparse.Namespace) -> int:
    """Run storage migrations for the configured application data directory."""
    try:
        run_migrations(load_config())
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    return 0
