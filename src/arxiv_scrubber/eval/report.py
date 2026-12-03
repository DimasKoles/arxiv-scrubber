"""Write portable offline-evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path

from arxiv_scrubber.eval.runner import EvaluationReport, ModelResult


def write_report(report: EvaluationReport, directory: Path) -> tuple[Path, Path]:
    """Write matching JSON and Markdown reports and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    data = report.as_dict()
    json_path = directory / "evaluation.json"
    markdown_path = directory / "evaluation.md"
    json_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return markdown_path, json_path


def _markdown(report: EvaluationReport) -> str:
    lines = ["# Offline model evaluation", "", f"Stage: `{report.stage}`", f"Ledger day: `{report.day}`"]
    if report.provisional:
        lines.extend(["", "**PROVISIONAL SAMPLE** — results are not a final model decision."])
    if report.partial:
        lines.extend(["", "**PARTIAL** — one or more model evaluations did not finish."])
    if report.not_evaluated:
        lines.extend(["", report.not_evaluated])
    elif report.stage == "judge":
        lines.extend(
            [
                "",
                "| Model | Calls | Cost / paper | Group precision | Relation agreement | Status |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for item in report.models:
            lines.append(
                f"| {item.model} | {item.calls} | {_money(item.cost_per_item_micros)} | "
                f"{_percentage(item.group_precision)} | {_percentage(item.relation_agreement)} | {_status(item)} |"
            )
    else:
        lines.extend(
            [
                "",
                "| Model | Calls | Cost / item | Top-10 precision | Threshold accuracy | Verdict agreement | Status |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for item in report.models:
            lines.append(
                f"| {item.model} | {item.calls} | {_money(item.cost_per_item_micros)} | "
                f"{_percentage(item.top_ten_precision)} | {_percentage(item.threshold_accuracy)} | "
                f"{_percentage(item.verdict_agreement)} | {_status(item)} |"
            )
        choice = report.cheapest_model or "none"
        lines.extend(["", f"Cheapest model meeting the quality floor: **{choice}**."])
    return "\n".join(lines) + "\n"


def _money(micros: int | None) -> str:
    return "—" if micros is None else f"${micros / 1_000_000:.6f}"


def _percentage(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _status(item: ModelResult) -> str:
    if item.unavailable:
        return "unavailable"
    return "partial" if item.partial else "complete"
