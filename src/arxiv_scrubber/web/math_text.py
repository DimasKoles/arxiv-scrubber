"""Small, dependency-free formatter for the inline TeX common in arXiv metadata."""

from __future__ import annotations

import re

_SUBSCRIPTS = str.maketrans("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")
_SUPERSCRIPTS = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
_COMMANDS = {"\\times": "×", "\\cdot": "·", "\\pm": "±", "\\leq": "≤", "\\geq": "≥"}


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
