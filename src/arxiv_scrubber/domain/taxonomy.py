"""Entries of the arXiv category taxonomy and the rules that keep fetched ones safe."""

from __future__ import annotations

import re
from dataclasses import dataclass

from arxiv_scrubber.domain.profile import is_category_code

MAX_CODE_LENGTH = 40
MAX_NAME_LENGTH = 200
MAX_GROUP_LENGTH = 100
CUSTOM_GROUP = "Other / custom"

_SPACES = re.compile(r"\s+")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class TaxonomyEntry:
    code: str
    name: str
    group: str


def _clean_text(value: str, limit: int) -> str:
    return _SPACES.sub(" ", _CONTROL.sub(" ", value)).strip()[:limit].strip()


def clean_entry(code: str, name: str, group: str) -> TaxonomyEntry | None:
    """Normalise one entry from an untrusted source; ``None`` when its code or its texts are unusable."""
    code = code.strip()
    if len(code) > MAX_CODE_LENGTH or not is_category_code(code):
        return None
    name = _clean_text(name, MAX_NAME_LENGTH)
    group = _clean_text(group, MAX_GROUP_LENGTH)
    if not name or not group:
        return None
    return TaxonomyEntry(code, name, group)
