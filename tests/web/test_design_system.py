"""Presentation guardrails for the shared web design system."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
STATIC = ROOT / "src/arxiv_scrubber/web/static"
TEMPLATES = ROOT / "src/arxiv_scrubber/web/templates"
STYLESHEET = STATIC / "app.css"


def _block(css: str, selector: str) -> str:
    match = re.search(rf"{selector}\s*\{{(?P<body>.*?)\}}", css, re.DOTALL)
    assert match, f"missing token block: {selector}"
    return match.group("body")


def _tokens(block: str) -> dict[str, str]:
    return dict(re.findall(r"(--[\w-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;", block))


def _luminance(value: str) -> float:
    channels = [int(value[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4 for channel in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(first: str, second: str) -> float:
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def test_stylesheet_uses_colour_tokens_outside_the_token_blocks() -> None:
    css = STYLESHEET.read_text()
    light = _block(css, ":root")
    dark = _block(css, r"@media \(prefers-color-scheme: dark\)\s*\{\s*:root")
    remainder = css.replace(light, "").replace(dark, "")

    assert "#" not in remainder


def test_declared_text_and_ui_pairs_meet_contrast_in_both_schemes() -> None:
    css = STYLESHEET.read_text()
    schemes = (
        _tokens(_block(css, ":root")),
        _tokens(_block(css, r"@media \(prefers-color-scheme: dark\)\s*\{\s*:root")),
    )

    for tokens in schemes:
        assert _contrast(tokens["--color-text"], tokens["--color-canvas"]) >= 4.5
        assert _contrast(tokens["--color-text"], tokens["--color-surface"]) >= 4.5
        assert _contrast(tokens["--color-link"], tokens["--color-canvas"]) >= 4.5
        assert _contrast(tokens["--color-on-primary"], tokens["--color-primary"]) >= 4.5
        assert _contrast(tokens["--color-on-danger"], tokens["--color-danger"]) >= 4.5
        assert _contrast(tokens["--color-focus"], tokens["--color-canvas"]) >= 3
        assert _contrast(tokens["--color-border"], tokens["--color-surface"]) >= 3


def test_checkbox_has_a_24_pixel_interactive_target() -> None:
    css = STYLESHEET.read_text()
    match = re.search(r'^input\[type="checkbox"\]\s*\{(?P<body>.*?)\}', css, re.MULTILINE | re.DOTALL)
    assert match, "missing checkbox sizing rule"
    checkbox = match.group("body")

    assert "width: 1.5rem" in checkbox
    assert "min-height: 1.5rem" in checkbox


def test_narrow_nav_toggle_is_visually_hidden_but_keyboard_focusable() -> None:
    css = STYLESHEET.read_text()
    match = re.search(
        r"@media \(max-width: 767px\) \{(?P<body>.*?)\n\}",
        css,
        re.DOTALL,
    )
    assert match, "missing narrow-navigation media query"
    mobile = match.group("body")

    assert ".nav-toggle { display: block;" in mobile
    assert "clip-path: inset(50%);" in mobile
    assert ".nav-toggle:focus-visible + .nav-summary" in mobile


def test_medium_navigation_wraps_before_the_mobile_menu_breakpoint() -> None:
    css = STYLESHEET.read_text()

    assert "@media (min-width: 768px) and (max-width: 1199px)" in css
    assert ".top-nav { flex-wrap: wrap; }" in css
    assert ".nav-content { flex: 0 0 100%; flex-wrap: wrap; }" in css
    assert ".language-switcher { flex: 0 0 100%; margin-left: 0; }" in css


def test_templates_and_static_assets_do_not_request_external_assets() -> None:
    files = [*TEMPLATES.rglob("*.html"), *(path for path in STATIC.rglob("*") if path.is_file())]
    forbidden = re.compile(r"(?:src\s*=|@import\s+(?:url\()?|url\()[\"']?https?://", re.IGNORECASE)

    assert all(not forbidden.search(path.read_text(errors="ignore")) for path in files)


def test_group_a_pages_have_a_page_hook_and_matching_styles() -> None:
    """Keep the group-A restyle attached to named, token-driven page sections."""
    page_hooks = {
        "setup": "setup",
        "signin": "signin",
        "home": "home",
        "profile": "profile",
        "claims": "claims",
        "imports": "imports",
        "imports_result": "imports",
        "imports_status": "imports",
        "drafts": "drafts",
        "drafts_detail": "drafts",
        "drafts_status": "drafts",
        "feedback": "feedback",
        "settings": "settings",
        "schedule": "schedule",
        "status": "status",
    }
    css = STYLESHEET.read_text()

    for template, hook in page_hooks.items():
        html = (TEMPLATES / f"{template}.html").read_text()
        assert f"page-{hook}" in html
        assert f"/* {hook.title()} page */" in css


def test_group_b_pages_have_a_page_hook_and_matching_styles() -> None:
    """Keep the group-B restyle attached to named, token-driven page sections."""
    page_hooks = {
        "digest": "digest",
        "digest_status": "digest",
        "analysis_status": "paper",
        "paper": "paper",
        "search": "search",
        "search_result": "search",
        "search_status": "search",
        "review/start": "review",
        "review/estimate": "review",
        "review/estimate_status": "review",
        "review/status": "review",
        "review/result": "review",
        "connections": "connections",
        "connection_new": "connections",
        "connections_roles": "connections",
    }
    css = STYLESHEET.read_text()

    for template, hook in page_hooks.items():
        html = (TEMPLATES / f"{template}.html").read_text()
        assert f"page-{hook}" in html
        assert f"/* {hook.title()} page */" in css


def test_group_b_narrow_layout_stacks_the_connection_table() -> None:
    css = STYLESHEET.read_text()
    html = (TEMPLATES / "connections" / "_list.html").read_text()

    assert "attr(data-label)" in css
    assert html.count('data-label="{{') == 5


def test_component_rules_define_flat_cards_and_button_hierarchy() -> None:
    """Forms keep one surface; button roles remain visually distinct."""
    css = STYLESHEET.read_text()

    assert ".form-card fieldset" in css
    assert "border: 0" in _block(css, r"\.form-card fieldset")
    for selector in (".button-primary", ".button-secondary", ".button-link"):
        assert selector in css


def test_feedback_question_fills_row_despite_paragraph_max_width() -> None:
    css = STYLESHEET.read_text(encoding="utf-8")
    block = _block(css, r"\.feedback-question")

    assert "flex-basis: 100%" in block
    assert "max-width: none" in block
