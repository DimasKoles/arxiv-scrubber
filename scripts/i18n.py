"""Extract, update, compile, and validate gettext catalogs."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from babel.messages.catalog import Catalog
from babel.messages.pofile import read_po

ROOT = Path(__file__).parents[1]
LOCALES = ROOT / "src" / "arxiv_scrubber" / "locales"
POT = LOCALES / "messages.pot"
# Languages whose catalog must be complete before release; the others may still fall back to English.
STRICT = frozenset({"ru", "uk"})
_PLACEHOLDER = re.compile(r"%\((?P<name>[^)]+)\)[#0 +\-]*\d*(?:\.\d+)?[diouxXeEfFgGcrs]")
_TRANS_BLOCK = re.compile(r"{%\s*trans\b.*?%}.*?{%\s*endtrans\s*%}", re.DOTALL)
_JINJA = re.compile(r"{{.*?}}|{%.*?%}", re.DOTALL)
_COMMENT = re.compile(r"{#.*?#}", re.DOTALL)
_SCRIPT = re.compile(r"<(script|style)\b.*?</\1\s*>", re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")


def _pybabel(*arguments: str) -> None:
    subprocess.run(["pybabel", *arguments], cwd=ROOT, check=True)  # noqa: S603, S607 - fixed local command


def extract(output: Path = POT) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    _pybabel("extract", "-F", "babel.cfg", "-o", str(output), "src")


def update() -> None:
    extract()
    _pybabel("update", "-i", str(POT), "-d", str(LOCALES), "-D", "messages")


def compile_catalogs() -> None:
    _pybabel("compile", "-d", str(LOCALES), "-D", "messages")


_Key = tuple[str | None, str | tuple[str, ...]]


def _ids(catalog: Catalog) -> set[_Key]:
    """Gettext lookup keys: message context plus id, so ``pgettext`` entries are not masked by plain ones."""
    return {(message.context, message.id) for message in catalog if message.id}


def _sorted_ids(ids: set[_Key]) -> list[_Key]:
    return sorted(ids, key=repr)


def _describe(key: _Key) -> str:
    context, message_id = key
    return repr(message_id) if context is None else f"{message_id!r} (context {context!r})"


def check_catalogs(pot: Path = POT) -> list[str]:
    """Return catalog syntax, fuzzy, strict-completeness, missing-entry, and named-placeholder errors.

    ``pot`` is the template of source strings; strict catalogs must contain every id in it.
    """
    errors: list[str] = []
    with pot.open(encoding="utf-8") as template:
        source_ids = _ids(read_po(template))
    for path in sorted(LOCALES.glob("*/LC_MESSAGES/messages.po")):
        with path.open(encoding="utf-8") as source:
            catalog = read_po(source, locale=path.parents[1].name)
        if path.parents[1].name in STRICT:
            errors.extend(
                f"{path}: missing entry {_describe(missing)}" for missing in _sorted_ids(source_ids - _ids(catalog))
            )
        for message in catalog:
            if not message.id:
                continue
            if "fuzzy" in message.flags:
                errors.append(f"{path}: fuzzy entry {message.id!r}")
            source_strings = message.id if isinstance(message.id, tuple) else (message.id,)
            translated_strings = message.string if isinstance(message.string, tuple) else (message.string,)
            if path.parents[1].name in STRICT and not all(translated_strings):
                errors.append(f"{path}: untranslated entry {message.id!r}")
            for original, translated in zip(source_strings, translated_strings, strict=False):
                if translated and set(_PLACEHOLDER.findall(original)) != set(_PLACEHOLDER.findall(translated)):
                    errors.append(f"{path}: placeholders differ for {original!r}")
    return errors


def untranslated_text_nodes(template: Path) -> list[str]:
    """List visible literal text nodes not protected by gettext template syntax."""
    source = template.read_text(encoding="utf-8")
    source = _TRANS_BLOCK.sub("", source)
    source = _JINJA.sub("", source)
    source = _COMMENT.sub("", source)
    source = _SCRIPT.sub("", source)
    source = _TAG.sub("\n", source)
    return [" ".join(part.split()) for part in source.splitlines() if any(char.isalpha() for char in part)]


def check() -> int:
    """Check the catalogs against source strings extracted now, and the committed template against them."""
    with tempfile.TemporaryDirectory() as directory:
        fresh = Path(directory) / "messages.pot"
        extract(fresh)
        errors = check_catalogs(fresh)
        with fresh.open(encoding="utf-8") as current, POT.open(encoding="utf-8") as committed:
            stale = _ids(read_po(current)) ^ _ids(read_po(committed))
    errors.extend(
        f"{POT}: out of date, run `scripts/i18n.py update`: {_describe(entry)}" for entry in _sorted_ids(stale)
    )
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "update", "compile", "check"))
    command = parser.parse_args().command
    if command == "extract":
        extract()
    elif command == "update":
        update()
    elif command == "compile":
        compile_catalogs()
    else:
        return check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
