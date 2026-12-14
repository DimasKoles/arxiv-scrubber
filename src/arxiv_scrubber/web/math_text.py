"""Small, dependency-free formatter for the inline TeX common in arXiv metadata."""

from __future__ import annotations

import re

from markupsafe import Markup, escape

_SUBSCRIPTS = str.maketrans("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")
_SUPERSCRIPTS = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
_COMMANDS = {"\\times": "×", "\\cdot": "·", "\\pm": "±", "\\leq": "≤", "\\geq": "≥"}
_RAW_TEX_FRAGMENT = re.compile(
    r"(?:\\[A-Za-z]+|[A-Za-z]+_(?:\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9]))"
    r"(?:[A-Za-z0-9_\\{}^=+\-*/().,%]|[ \t](?=[=+\-*/]|\d))*"
)


def format_math_text(value: str) -> str:
    """Make simple ``$...$`` TeX readable without rendering untrusted HTML."""
    return re.sub(r"\$([^$]*)\$", lambda match: _format_inline(match.group(1)), value).replace("$", "")


def _format_inline(value: str) -> str:
    for command, replacement in _COMMANDS.items():
        value = value.replace(command, replacement)
    value = re.sub(r"_\{([^{}]+)\}", lambda match: match.group(1).translate(_SUBSCRIPTS), value)
    value = re.sub(r"_([A-Za-z0-9+\-=()])", lambda match: match.group(1).translate(_SUBSCRIPTS), value)
    value = re.sub(r"\^\{([^{}]+)\}", lambda match: match.group(1).translate(_SUPERSCRIPTS), value)
    return re.sub(r"\^([0-9+\-=()])", lambda match: match.group(1).translate(_SUPERSCRIPTS), value)


def format_quote_text(value: str) -> Markup:
    """Escape a source quote while making undelimited TeX fragments distinguishable.

    Quotes are compared with their source verbatim, so this function deliberately
    wraps raw TeX rather than transforming it.
    """
    parts: list[str] = []
    for index, part in enumerate(re.split(r"(\$[^$]*\$)", value)):
        if index % 2:
            parts.append(str(escape(format_math_text(part))))
        else:
            parts.append(_format_raw_tex_fragments(part))
    return Markup("".join(parts))  # noqa: S704 -- every user-provided segment above is escaped.


def _format_raw_tex_fragments(value: str) -> str:
    """Escape a non-math quote segment and wrap its raw TeX fragments."""
    parts: list[str] = []
    end = 0
    for match in _RAW_TEX_FRAGMENT.finditer(value):
        fragment = match.group().rstrip(".,;:")
        punctuation = match.group()[len(fragment) :]
        parts.extend((str(escape(value[end : match.start()])), f'<code class="tex-fragment">{escape(fragment)}</code>'))
        parts.append(str(escape(punctuation)))
        end = match.end()
    parts.append(str(escape(value[end:])))
    return "".join(parts)
