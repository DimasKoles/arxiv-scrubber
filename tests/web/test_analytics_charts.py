"""Analytics charts: vendored ECharts with an integrity hash, embedded data blocks, no break-out of untrusted text."""

from __future__ import annotations

import hashlib
import json
import re
from base64 import b64encode
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Paper
from tests.services.test_overview import _claim, _paper, _screening, _verdict
from tests.web.test_analytics import EMPTY_TEXT, _day, _seed_claim, _seed_field

STATIC = Path(__file__).resolve().parents[2] / "src" / "arxiv_scrubber" / "web" / "static"
PAYLOAD = "</script><img src=x onerror=alert(1)>"
DATA_BLOCK = re.compile(r'<script type="application/json" id="(chart-data-[^"]+)">(.*?)</script>', re.S)


def _blocks(html: str) -> dict[str, dict[str, object]]:
    return {name: json.loads(body) for name, body in DATA_BLOCK.findall(html)}


def test_page_loads_only_local_scripts_and_echarts_with_its_integrity_hash(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_field(sessions)

    page = signed_in.get("/analytics").text

    sources = [source.split("?v=")[0] for source in re.findall(r'<script src="([^"]+)"', page)]
    assert sources and all(source.startswith("/static/") for source in sources)
    assert "/static/echarts.min.js" in sources and "/static/analytics.js" in sources
    assert not re.search(r'(?:src|href)="(?:https?:)?//', page)
    digest = b64encode(hashlib.sha384((STATIC / "echarts.min.js").read_bytes()).digest()).decode()
    assert re.search(
        rf'<script src="/static/echarts.min.js\?v=[0-9a-f]+" integrity="sha384-{re.escape(digest)}"',
        page,
    )
    assert signed_in.get("/static/echarts.min.js").status_code == 200
    assert signed_in.get("/static/analytics.js").status_code == 200


def test_echarts_is_loaded_on_the_analytics_page_only(signed_in: TestClient) -> None:
    assert "echarts" not in signed_in.get("/").text
    assert "echarts" not in signed_in.get("/analytics/body").text


def test_licence_and_notice_of_the_vendored_script_are_kept() -> None:
    licences = Path(__file__).resolve().parents[2] / "licenses"

    assert "Apache License" in (licences / "echarts-LICENSE").read_text()
    assert "Apache ECharts" in (licences / "echarts-NOTICE").read_text()


def test_every_chart_embeds_its_table_numbers_as_a_json_block_and_keeps_the_table(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_field(sessions)
    _seed_claim(sessions)

    page = signed_in.get("/analytics").text

    blocks = _blocks(page)
    assert set(blocks) == {
        "chart-data-field-days",
        "chart-data-field-categories",
        "chart-data-top-categories",
        next(name for name in blocks if name.startswith("chart-data-claim-")),
    }
    assert page.count('<table class="chart-table">') == len(blocks)
    days = blocks["chart-data-field-days"]
    assert days["points"] == ["2026-03-02", "2026-03-03", "2026-03-09"]
    assert days["series"] == ["Screened", "Directly related", "Related otherwise"]
    assert days["values"] == [[2, 1, 0], [3, 3, 0], [2, 0, 2]]
    assert days["links"][0][0] == "/overview/list/screened?period_start=2026-03-02&period_end=2026-03-02"
    assert days["links"][0][2] is None
    assert blocks["chart-data-top-categories"]["shape"] == "horizontal"
    claim = next(block for name, block in blocks.items() if name.startswith("chart-data-claim-"))
    assert claim["shape"] == "stacked" and claim["points"] == ["2026-03-03"] and claim["values"] == [[1, 1, 1]]


def test_titles_and_claims_with_markup_neither_break_out_of_the_json_block_nor_reach_the_charts(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_field(sessions)
    with sessions.begin() as session:
        claim = _claim(session, f"Claim {PAYLOAD}")
        paper = _paper(session, "2603.0200")
        _screening(session, paper, announcement_id=_day(session, "2026-03-03"), status="analysed")
        _verdict(session, paper, claim, "supports")
        session.get(Paper, paper.id).title = f"Title {PAYLOAD}"  # type: ignore[union-attr]

    page = signed_in.get("/analytics").text

    assert "<img src=x" not in page and "<img" not in page
    assert page.count("&lt;/script&gt;&lt;img src=x onerror=alert(1)&gt;") >= 2
    blocks = _blocks(page)
    assert len(blocks) == 4
    assert "Title" not in json.dumps(blocks) and "onerror" not in json.dumps(blocks)
    assert page.count("<script") == page.count("</script>")
    assert "Title 2603.0001" not in json.dumps(blocks)


def test_empty_views_have_no_chart_container_or_data_block(signed_in: TestClient) -> None:
    page = signed_in.get("/analytics").text

    assert EMPTY_TEXT in page
    assert "chart-canvas" not in page and "application/json" not in page


def test_script_reads_the_block_as_data_and_follows_only_local_links() -> None:
    script = (STATIC / "analytics.js").read_text()

    assert "JSON.parse(block.textContent)" in script
    assert "echarts.format.encodeHTML" in script
    assert "aria: { enabled: true, decal: { show: true } }" in script
    assert "--color-primary" in script and "getComputedStyle" in script
    assert "eval(" not in script and "innerHTML" not in script
