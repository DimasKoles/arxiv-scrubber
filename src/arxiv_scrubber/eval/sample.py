"""Loading and validating labelled offline-evaluation samples."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from arxiv_scrubber.domain.relevance import Group, Relation


class SampleValidationError(ValueError):
    """Raised when a labelled sample cannot be safely evaluated."""


@dataclass(frozen=True)
class Claim:
    id: int
    text: str


@dataclass(frozen=True)
class Profile:
    categories: tuple[str, ...]
    topics: tuple[str, ...]
    claims: tuple[Claim, ...]
    provisional: bool
    methods: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelevanceLabel:
    arxiv_id: str
    title: str
    abstract: str
    label: str
    relation: Relation | None = None
    group: Group | None = None


@dataclass(frozen=True)
class VerdictLabel:
    arxiv_id: str
    version: int
    claim_id: int
    expected: str
    text_file: Path | None


@dataclass(frozen=True)
class Sample:
    root: Path
    profile: Profile
    relevance: tuple[RelevanceLabel, ...]
    verdicts: tuple[VerdictLabel, ...]

    def text_for(self, label: VerdictLabel) -> str:
        """Get full text for analysis, falling back to the labelled abstract."""
        if label.text_file is not None:
            return label.text_file.read_text(encoding="utf-8")
        matching = next((item for item in self.relevance if item.arxiv_id == label.arxiv_id), None)
        if matching is None:
            raise SampleValidationError(
                f"verdict {label.arxiv_id} v{label.version} needs text_file because it is absent from relevance.jsonl"
            )
        return f"{matching.title}\n\n{matching.abstract}"


def load_sample(directory: Path) -> Sample:
    """Read the declared JSON and JSONL sample format from ``directory``."""
    root = directory.resolve()
    if not root.is_dir():
        raise SampleValidationError(f"sample directory does not exist: {directory}")
    profile_data = _json_object(root / "profile.json")
    profile = _profile(profile_data)
    relevance = tuple(
        _relevance(item, root / "relevance.jsonl", line) for line, item in _jsonl(root / "relevance.jsonl")
    )
    if not relevance:
        raise SampleValidationError("relevance.jsonl must contain at least one labelled paper")
    if len({item.arxiv_id for item in relevance}) != len(relevance):
        raise SampleValidationError("relevance.jsonl contains duplicate arxiv_id values")
    verdicts = tuple(
        _verdict(item, root, root / "verdicts.jsonl", line) for line, item in _jsonl(root / "verdicts.jsonl")
    )
    claim_ids = {claim.id for claim in profile.claims}
    for verdict in verdicts:
        if verdict.claim_id not in claim_ids:
            raise SampleValidationError(f"verdict references unknown claim_id {verdict.claim_id}")
    return Sample(root=root, profile=profile, relevance=relevance, verdicts=verdicts)


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SampleValidationError(f"required file is missing: {path.name}") from error
    except json.JSONDecodeError as error:
        raise SampleValidationError(f"{path.name} is not valid JSON") from error
    if not isinstance(value, dict):
        raise SampleValidationError(f"{path.name} must contain a JSON object")
    return value


def _jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as error:
        raise SampleValidationError(f"required file is missing: {path.name}") from error
    parsed: list[tuple[int, dict[str, Any]]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise SampleValidationError(f"{path.name}:{line_number} is not valid JSON") from error
        if not isinstance(item, dict):
            raise SampleValidationError(f"{path.name}:{line_number} must contain a JSON object")
        parsed.append((line_number, item))
    return parsed


def _profile(data: dict[str, Any]) -> Profile:
    categories = _strings(data.get("categories"), "profile.json categories")
    topics = _strings(data.get("topics"), "profile.json topics")
    provisional = data.get("provisional", False)
    if not isinstance(provisional, bool):
        raise SampleValidationError("profile.json provisional must be true or false")
    raw_claims = data.get("claims")
    if not isinstance(raw_claims, list):
        raise SampleValidationError("profile.json claims must be an array")
    claims = tuple(
        Claim(id=_integer(item.get("id"), "claim id"), text=_string(item.get("text"), "claim text"))
        for item in raw_claims
        if isinstance(item, dict)
    )
    if len(claims) != len(raw_claims) or len({claim.id for claim in claims}) != len(claims):
        raise SampleValidationError("profile.json claims must be objects with unique integer ids")
    methods = _strings(data.get("methods", []), "profile.json methods")
    return Profile(categories=categories, topics=topics, claims=claims, provisional=provisional, methods=methods)


def _relevance(data: dict[str, Any], path: Path, line: int) -> RelevanceLabel:
    label = _string(data.get("label"), f"{path.name}:{line} label")
    if label not in {"relevant", "not_relevant"}:
        raise SampleValidationError(f"{path.name}:{line} label must be relevant or not_relevant")
    relation = _optional_enum(data.get("relation"), Relation, f"{path.name}:{line} relation")
    group = _optional_enum(data.get("group"), Group, f"{path.name}:{line} group")
    if group is not None and (group is Group.NONE) == (label == "relevant"):
        raise SampleValidationError(f"{path.name}:{line} group must be direct or other exactly when label is relevant")
    return RelevanceLabel(
        arxiv_id=_string(data.get("arxiv_id"), f"{path.name}:{line} arxiv_id"),
        title=_string(data.get("title"), f"{path.name}:{line} title"),
        abstract=_string(data.get("abstract"), f"{path.name}:{line} abstract"),
        label=label,
        relation=relation,
        group=group,
    )


def _verdict(data: dict[str, Any], root: Path, path: Path, line: int) -> VerdictLabel:
    expected = _string(data.get("expected"), f"{path.name}:{line} expected")
    if expected not in {"supports", "contradicts", "extends", "unrelated"}:
        raise SampleValidationError(f"{path.name}:{line} expected has an unsupported verdict")
    text_file = data.get("text_file")
    resolved: Path | None = None
    if text_file is not None:
        if not isinstance(text_file, str) or not text_file:
            raise SampleValidationError(f"{path.name}:{line} text_file must be a non-empty string")
        resolved = (root / text_file).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise SampleValidationError(
                f"{path.name}:{line} text_file must stay inside the sample directory"
            ) from error
        if not resolved.is_file():
            raise SampleValidationError(f"{path.name}:{line} text_file does not exist")
    return VerdictLabel(
        arxiv_id=_string(data.get("arxiv_id"), f"{path.name}:{line} arxiv_id"),
        version=_integer(data.get("version"), f"{path.name}:{line} version"),
        claim_id=_integer(data.get("claim_id"), f"{path.name}:{line} claim_id"),
        expected=expected,
        text_file=resolved,
    )


def _optional_enum[E: StrEnum](value: Any, kind: type[E], field: str) -> E | None:
    if value is None:
        return None
    try:
        return kind(value)
    except ValueError as error:
        allowed = ", ".join(item.value for item in kind)
        raise SampleValidationError(f"{field} must be one of: {allowed}") from error


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SampleValidationError(f"{field} must be a non-empty string")
    return value.strip()


def _strings(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise SampleValidationError(f"{field} must be an array")
    return tuple(_string(item, field) for item in value)


def _integer(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise SampleValidationError(f"{field} must be a positive integer")
    return value
