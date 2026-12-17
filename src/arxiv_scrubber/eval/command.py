"""Command-line entry point for offline model evaluation."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

from arxiv_scrubber.adapters.embed import SentenceTransformerEmbedder
from arxiv_scrubber.adapters.llm import from_settings
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Setting
from arxiv_scrubber.config import load_config
from arxiv_scrubber.eval.report import write_report
from arxiv_scrubber.eval.runner import evaluate
from arxiv_scrubber.eval.sample import SampleValidationError, load_sample
from arxiv_scrubber.services.actions import action_context, close_action, open_action


def run_evaluation(arguments: argparse.Namespace) -> int:
    """Evaluate configured provider models using a labelled local sample."""
    try:
        budget_micros = _budget_micros(arguments.budget_usd)
        models = [model.strip() for model in arguments.models.split(",") if model.strip()]
        if not models:
            raise ValueError("--models must name at least one model")
        sample = load_sample(arguments.sample)
        config = load_config()
        run_migrations(config)
        sessions = session_factory(make_engine(config.data_dir / DATABASE_FILENAME))
        with sessions() as session:
            settings = session.get(Setting, 1)
            llm = from_settings(session)
            if settings is None or llm is None:
                raise RuntimeError("Configure the provider URL and API key before running evaluation.")
            embedder = None
            if arguments.stage == "screen":
                embedder = SentenceTransformerEmbedder(settings.embedding_model, cache_dir=config.data_dir / "models")
            action = open_action(session, "evaluation", "tool")
            with action_context(action.id):
                report = evaluate(
                    session,
                    sample=sample,
                    models=models,
                    stage=arguments.stage,
                    llm=llm,
                    embedder=embedder,
                    budget_micros=budget_micros,
                    day=f"eval-{datetime.now(UTC).date().isoformat()}",
                    threshold=settings.analysis_threshold,
                    reader_model=settings.model_extract or None,
                    language=arguments.explanation_language,
                )
            close_action(session, action.id, "finished")
            session.commit()
        markdown, json_path = write_report(report, arguments.out)
    except (SampleValidationError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"Wrote {markdown} and {json_path}")
    return 0


def _budget_micros(value: str) -> int:
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("--budget-usd must be a decimal amount") from error
    micros = amount * Decimal(1_000_000)
    if amount < 0 or micros != micros.to_integral_value():
        raise ValueError("--budget-usd must be a non-negative amount with at most 6 decimal places")
    return int(micros)
