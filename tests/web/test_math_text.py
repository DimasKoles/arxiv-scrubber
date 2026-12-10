"""Formatting scientific inline TeX for safely escaped template text."""

from arxiv_scrubber.web.math_text import format_math_text


def test_format_math_text_strips_delimiters_and_formats_simple_subscripts() -> None:
    assert format_math_text("dynamical dark energy models ($w_0w_a$CDM)") == "dynamical dark energy models (w₀wₐCDM)"


def test_format_math_text_formats_common_inline_tex() -> None:
    assert format_math_text("a 3$\\times$2-point $x^{12}$ result") == "a 3×2-point x¹² result"
