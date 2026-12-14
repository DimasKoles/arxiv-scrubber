"""Formatting scientific inline TeX for safely escaped template text."""

from arxiv_scrubber.web.math_text import format_math_text, format_quote_text


def test_format_math_text_strips_delimiters_and_formats_simple_subscripts() -> None:
    assert format_math_text("dynamical dark energy models ($w_0w_a$CDM)") == "dynamical dark energy models (w₀wₐCDM)"


def test_format_math_text_formats_common_inline_tex() -> None:
    assert format_math_text("a 3$\\times$2-point $x^{12}$ result") == "a 3×2-point x¹² result"


def test_format_quote_text_marks_undelimited_tex_without_changing_its_text() -> None:
    quote = r"The threshold is p_{\text{th}} = 0.962(3)%."

    assert str(format_quote_text(quote)) == (
        'The threshold is <code class="tex-fragment">p_{\\text{th}} = 0.962(3)%</code>.'
    )


def test_format_quote_text_keeps_delimited_tex_readable() -> None:
    quote = r"A $\times$ B and $x^{12}$."

    assert str(format_quote_text(quote)) == "A × B and x¹²."


def test_format_quote_text_escapes_untrusted_text_around_tex() -> None:
    quote = r"<script>\varepsilon_{\mathrm{L}}\propto\Lambda^{-(d+1)/2}</script>"

    assert str(format_quote_text(quote)) == (
        '&lt;script&gt;<code class="tex-fragment">\\varepsilon_{\\mathrm{L}}\\propto\\Lambda^{-(d+1)/2}</code>'
        "&lt;/script&gt;"
    )
