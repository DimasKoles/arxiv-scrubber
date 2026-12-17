"""Own static files carry content hashes, so deployments refresh cached assets."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from arxiv_scrubber.web.templating import static_asset_url


def test_dialog_focus_script_handles_connection_and_spend_dialogs(signed_in: TestClient) -> None:
    script = signed_in.get("/static/dialog_focus.js").text

    assert 'target.id === "popup" || target.id === "popup-box"' in script
    assert 'getElementById("connection-dialog")' in script
    assert 'getElementById("popup-title")' in script
    assert 'querySelector(".spend-confirmation")' in script


def test_own_scripts_and_styles_are_content_hashed(signed_in: TestClient) -> None:
    page = signed_in.get("/profile").text

    for asset in (
        "app.css",
        "field_help.js",
        "notice.js",
        "category_picker.js",
        "dialog_focus.js",
        "htmx.min.js",
    ):
        assert re.search(rf'/static/{re.escape(asset)}\?v=[0-9a-f]+"', page), asset
    unversioned = re.findall(r'"/static/(?:app\.css|[a-z_]+\.js)"', page)
    assert unversioned == []
    assert signed_in.get(re.search(r"/static/field_help\.js\?v=[0-9a-f]+", page).group()).status_code == 200


def test_static_asset_url_changes_when_content_changes(tmp_path: Path) -> None:
    asset = tmp_path / "app.css"
    asset.write_text("body { color: red; }", encoding="utf-8")
    first_url = static_asset_url("app.css", static_dir=tmp_path)

    asset.write_text("body { color: blue; }", encoding="utf-8")

    assert static_asset_url("app.css", static_dir=tmp_path) != first_url
