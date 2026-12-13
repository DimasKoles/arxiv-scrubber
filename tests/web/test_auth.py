"""Authorization (AC-17), setup, sign-in throttling and CSRF for the web foundation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import ProfileCategory, Researcher, Setting, SigninAttempt

from .web_helpers import PASSWORD, complete_setup, csrf_from

PUBLIC = {
    ("GET", "/signin"),
    ("POST", "/signin"),
    ("GET", "/setup"),
    ("POST", "/setup"),
    ("POST", "/language"),
    ("GET", "/healthz"),
}
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _registered(client: TestClient) -> list[tuple[str, str]]:
    """Every (method, path) the app registers, with path parameters replaced by 1."""
    return [
        (method, "/".join("1" if part.startswith("{") else part for part in route.path.split("/")))
        for route in client.app.routes  # type: ignore[attr-defined]
        if isinstance(route, APIRoute)
        for method in sorted(route.methods - {"HEAD", "OPTIONS"})
    ]


def test_visitor_is_redirected_from_every_non_public_route(client: TestClient) -> None:
    complete_setup(client)
    client.cookies.clear()
    checked = 0
    for method, path in _registered(client):
        if (method, path) in PUBLIC:
            continue
        response = client.request(method, path)
        assert response.status_code == 303, (method, path)
        assert response.headers["location"].startswith("/signin"), (method, path)
        checked += 1
    assert checked >= 2  # "/" and "/signout" at least


def test_local_development_mode_opens_existing_profile_and_deep_links(
    config: object, sessions: sessionmaker[Session]
) -> None:
    """A loopback-only opt-in skips the sign-in form without losing profile data."""
    from arxiv_scrubber.config import AppConfig
    from arxiv_scrubber.web.app import create_app

    assert isinstance(config, AppConfig)
    config.local_development = True
    setup_client = TestClient(
        create_app(config, session_factory=sessions), follow_redirects=False, base_url="http://127.0.0.1"
    )
    complete_setup(setup_client)
    setup_client.cookies.clear()
    client = TestClient(
        create_app(config, session_factory=sessions),
        follow_redirects=False,
        client=("127.0.0.1", 50100),
        base_url="http://127.0.0.1",
    )

    response = client.get("/papers/1")

    assert response.status_code == 404  # authenticated route, not a sign-in redirect
    assert client.get("/").status_code == 200
    assert "Local development mode" in client.get("/").text


def test_local_development_mode_rejects_non_loopback_clients(config: object, sessions: sessionmaker[Session]) -> None:
    """The opt-in flag is insufficient when the direct peer is reachable over a network."""
    from arxiv_scrubber.config import AppConfig
    from arxiv_scrubber.web.app import create_app

    assert isinstance(config, AppConfig)
    config.local_development = True
    setup_client = TestClient(
        create_app(config, session_factory=sessions), follow_redirects=False, base_url="http://127.0.0.1"
    )
    complete_setup(setup_client)
    setup_client.cookies.clear()
    client = TestClient(
        create_app(config, session_factory=sessions),
        follow_redirects=False,
        client=("192.0.2.20", 50100),
        base_url="http://127.0.0.1",
    )

    response = client.get("/profile")

    assert response.status_code == 303
    assert response.headers["location"].startswith("/signin")


def test_local_development_setup_does_not_require_a_password(config: object, sessions: sessionmaker[Session]) -> None:
    """An empty local database can be configured without a reusable password."""
    from arxiv_scrubber.config import AppConfig
    from arxiv_scrubber.web.app import create_app

    assert isinstance(config, AppConfig)
    config.local_development = True
    client = TestClient(
        create_app(config, session_factory=sessions),
        follow_redirects=False,
        client=("127.0.0.1", 50100),
        base_url="http://127.0.0.1",
    )
    token = csrf_from(client, "/setup")

    response = client.post(
        "/setup",
        data={
            "csrf_token": token,
            "username": "researcher",
            "provider_base_url": "https://api.example.test/v1",
            "categories[]": "astro-ph.CO",
        },
    )

    assert response.status_code == 303
    assert client.get("/").status_code == 200
    local_session = client.cookies.get("session")
    assert local_session is not None
    with sessions() as session:
        researcher = session.get(Researcher, 1)
        assert researcher is not None
        assert researcher.password_hash.startswith("$argon2")

    config.local_development = False
    normal_client = TestClient(create_app(config, session_factory=sessions), follow_redirects=False)
    normal_client.cookies.set("session", local_session)
    assert normal_client.get("/").status_code == 303


def test_local_session_cookie_cannot_cross_the_local_boundary_or_mode(
    config: object, sessions: sessionmaker[Session]
) -> None:
    """A local automatic session is not a password-authenticated session."""
    from arxiv_scrubber.config import AppConfig
    from arxiv_scrubber.web.app import create_app

    assert isinstance(config, AppConfig)
    password_client = TestClient(create_app(config, session_factory=sessions), follow_redirects=False)
    complete_setup(password_client)
    password_session = password_client.cookies.get("session")
    assert password_session is not None

    config.local_development = True
    local_client = TestClient(
        create_app(config, session_factory=sessions),
        follow_redirects=False,
        client=("127.0.0.1", 50100),
        base_url="http://127.0.0.1",
    )
    assert local_client.get("/").status_code == 200
    local_session = local_client.cookies.get("session")
    assert local_session is not None

    network_client = TestClient(
        create_app(config, session_factory=sessions),
        follow_redirects=False,
        client=("192.0.2.20", 50100),
        base_url="http://127.0.0.1",
    )
    network_client.cookies.set("session", local_session)
    response = network_client.get("/", headers={"X-Forwarded-For": "127.0.0.1"})
    assert response.status_code == 303
    assert response.headers["location"].startswith("/signin")

    config.local_development = False
    normal_client = TestClient(create_app(config, session_factory=sessions), follow_redirects=False)
    normal_client.cookies.set("session", local_session)
    assert normal_client.get("/").status_code == 303
    normal_client.cookies.clear()
    normal_client.cookies.set("session", password_session)
    assert normal_client.get("/").status_code == 200


def test_local_development_rejects_nonlocal_hosts(config: object, sessions: sessionmaker[Session]) -> None:
    """Loopback peers must also use a loopback Host header in local mode."""
    from arxiv_scrubber.config import AppConfig
    from arxiv_scrubber.web.app import create_app

    assert isinstance(config, AppConfig)
    config.local_development = True
    client = TestClient(
        create_app(config, session_factory=sessions),
        follow_redirects=False,
        client=("127.0.0.1", 50100),
        base_url="http://127.0.0.1",
    )

    assert client.get("/setup", headers={"Host": "evil.example"}).status_code == 400
    for host in ("localhost", "127.0.0.1", "[::1]"):
        assert client.get("/setup", headers={"Host": host}).status_code == 200


def test_unknown_paths_do_not_reveal_existence_to_a_visitor(account: TestClient) -> None:
    existing = account.get("/papers/1")
    missing = account.get("/no/such/page")
    assert existing.status_code == missing.status_code == 303
    assert existing.headers["location"].startswith("/signin")
    assert missing.headers["location"].startswith("/signin")
    assert account.get("/docs").status_code == 303
    assert account.get("/openapi.json").status_code == 303


def test_htmx_request_without_session_gets_hx_redirect(account: TestClient) -> None:
    response = account.get("/papers/1", headers={"HX-Request": "true"})
    assert response.headers["HX-Redirect"] == "/signin"
    assert "location" not in response.headers


def test_before_setup_protected_pages_redirect_straight_to_setup(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 303
    assert response.headers["location"] == "/setup"
    htmx = client.get("/", headers={"HX-Request": "true"})
    assert htmx.headers["HX-Redirect"] == "/setup"
    assert "location" not in htmx.headers


def test_visitor_sees_only_signin_content(account: TestClient) -> None:
    response = account.get("/", follow_redirects=True)
    assert response.url.path == "/signin"
    assert "Sign in" in response.text
    assert "Digest" not in response.text  # no navigation to private pages


def test_public_routes_are_open_to_a_visitor(account: TestClient) -> None:
    assert account.get("/healthz").text == "ok"
    assert account.get("/signin").status_code == 200
    assert account.get("/static/app.css").status_code == 200
    assert account.get("/static/htmx.min.js").status_code == 200


def test_setup_creates_the_account_once_then_404(client: TestClient, sessions: sessionmaker[Session]) -> None:
    complete_setup(client)

    with sessions() as session:
        researcher = session.get(Researcher, 1)
        assert researcher is not None
        assert researcher.username == "researcher"
        assert researcher.password_hash.startswith("$argon2")
        assert PASSWORD not in researcher.password_hash
        assert session.scalars(select(ProfileCategory.category)).all() == ["astro-ph.CO"]
        setting = session.get(Setting, 1)
        assert setting is not None
        assert setting.provider_base_url is None
        assert setting.daily_budget_micros == 2_000_000
    assert client.get("/").status_code == 200  # signed in by setup
    client.cookies.clear()
    assert client.get("/setup").status_code == 404
    assert client.post("/setup", data={"username": "other"}).status_code == 404
    token = csrf_from(client, "/signin")
    assert client.post("/setup", data={"csrf_token": token, "username": "other"}).status_code == 404
    with sessions() as session:
        researcher = session.get(Researcher, 1)
        assert researcher is not None
        assert researcher.username == "researcher"


def test_setup_does_not_store_legacy_default_models(client: TestClient, sessions: sessionmaker[Session]) -> None:
    complete_setup(client)

    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        assert (settings.model_screen, settings.model_analyse, settings.model_extract) == (None, None, None)


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"password_confirm": "different password!"}, "password_confirm"),
        ({"password": "short", "password_confirm": "short"}, "password"),
        ({"categories[]": ""}, "categories"),
        ({"username": "  "}, "username"),
    ],
)
def test_setup_validation_re_renders_with_422_and_saves_nothing(
    client: TestClient, sessions: sessionmaker[Session], changes: dict[str, str], field: str
) -> None:
    token = csrf_from(client, "/setup")
    data = {
        "csrf_token": token,
        "username": "researcher",
        "password": PASSWORD,
        "password_confirm": PASSWORD,
        "categories[]": "astro-ph.CO",
    } | changes
    response = client.post("/setup", data=data)
    assert response.status_code == 422
    assert f'id="{field}-error"' in response.text or field == "categories"
    assert "sk-secret-key" not in response.text
    assert PASSWORD not in response.text
    with sessions() as session:
        assert session.get(Researcher, 1) is None


def test_signin_succeeds_and_signout_ends_the_session(account: TestClient) -> None:
    token = csrf_from(account, "/signin")
    response = account.post("/signin", data={"csrf_token": token, "username": "researcher", "password": PASSWORD})
    assert response.status_code == 303
    assert response.headers["location"] == "/"
    assert account.get("/").status_code == 200

    out = account.post("/signout", data={"csrf_token": csrf_from(account, "/")})
    assert out.headers["location"] == "/signin"
    assert account.get("/").status_code == 303


def test_signin_honours_only_local_next_targets(account: TestClient) -> None:
    token = csrf_from(account, "/signin")
    response = account.post(
        "/signin",
        data={"csrf_token": token, "username": "researcher", "password": PASSWORD, "next": "//evil.example"},
    )
    assert response.headers["location"] == "/"


@pytest.mark.parametrize(("username", "password"), [("researcher", "wrong"), ("someone", PASSWORD)])
def test_failed_signin_is_generic_and_recorded(
    account: TestClient, sessions: sessionmaker[Session], username: str, password: str
) -> None:
    token = csrf_from(account, "/signin")
    response = account.post("/signin", data={"csrf_token": token, "username": username, "password": password})
    assert response.status_code == 401
    assert "Sign-in failed." in response.text
    assert account.get("/").status_code == 303
    with sessions() as session:
        assert [a.success for a in session.scalars(select(SigninAttempt))] == [0]


def _add_failures(sessions: sessionmaker[Session], count: int, seconds_ago: int) -> None:
    stamp = (datetime.now(UTC) - timedelta(seconds=seconds_ago)).strftime(TIME_FORMAT)
    with sessions.begin() as session:
        session.add_all(SigninAttempt(attempted_at=stamp, success=0) for _ in range(count))


def test_signin_is_throttled_after_five_failures_without_checking_the_password(
    account: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add_failures(sessions, 5, seconds_ago=0)
    token = csrf_from(account, "/signin")
    response = account.post("/signin", data={"csrf_token": token, "username": "researcher", "password": PASSWORD})
    assert response.status_code == 429
    assert "Too many attempts, try again in" in response.text
    assert account.get("/").status_code == 303  # correct password was not accepted


def test_signin_is_evaluated_again_once_the_wait_is_over(account: TestClient, sessions: sessionmaker[Session]) -> None:
    _add_failures(sessions, 5, seconds_ago=30)  # wait is 5 s
    token = csrf_from(account, "/signin")
    response = account.post("/signin", data={"csrf_token": token, "username": "researcher", "password": PASSWORD})
    assert response.status_code == 303


def test_throttle_delay_grows_and_failures_expire_after_fifteen_minutes(
    account: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add_failures(sessions, 7, seconds_ago=10)  # wait is 20 s
    token = csrf_from(account, "/signin")
    data = {"csrf_token": token, "username": "researcher", "password": PASSWORD}
    assert account.post("/signin", data=data).status_code == 429

    with sessions.begin() as session:
        for attempt in session.scalars(select(SigninAttempt)):
            attempt.attempted_at = (datetime.now(UTC) - timedelta(minutes=16)).strftime(TIME_FORMAT)
    assert account.post("/signin", data=data).status_code == 303


def test_post_without_a_valid_csrf_token_is_forbidden(signed_in: TestClient) -> None:
    assert signed_in.post("/signout").status_code == 403
    assert signed_in.post("/signout", data={"csrf_token": "wrong"}).status_code == 403
    assert signed_in.get("/").status_code == 200  # still signed in

    visitor_token = csrf_from(signed_in, "/")
    ok = signed_in.post("/signout", headers={"X-CSRF-Token": visitor_token})
    assert ok.status_code == 303


def test_setup_requires_csrf_token(client: TestClient) -> None:
    assert client.post("/setup", data={"username": "researcher"}).status_code == 403


def test_signin_requires_csrf_token(account: TestClient) -> None:
    response = account.post("/signin", data={"username": "researcher", "password": PASSWORD})
    assert response.status_code == 403


def test_signed_in_home_renders_navigation_without_secrets(signed_in: TestClient) -> None:
    page = signed_in.get("/").text
    for label in (
        "Digest",
        "Papers by period",
        "Profile",
        "Claims",
        "Drafts",
        "Ranking quality",
        "Settings",
        "Status",
        "Sign out",
    ):
        assert label in page
    assert "sk-secret-key" not in page


def test_language_switcher_uses_language_names(signed_in: TestClient) -> None:
    page = signed_in.get("/").text

    assert ">English<" in page
    assert ">Українська<" in page
    assert ">Русский<" in page


def _setup_without_password(client: TestClient) -> TestClient:
    token = csrf_from(client, "/setup")
    data = {"csrf_token": token, "username": "researcher", "categories[]": "astro-ph.CO"}
    response = client.post("/setup", data=data)
    assert response.status_code == 303
    return client


def test_localhost_setup_without_password_opens_the_app_without_sign_in(
    config: object, sessions: sessionmaker[Session]
) -> None:
    from arxiv_scrubber.config import AppConfig
    from arxiv_scrubber.web.app import create_app

    assert isinstance(config, AppConfig)
    app = create_app(config, session_factory=sessions)
    local = TestClient(app, base_url="http://127.0.0.1:8000", follow_redirects=False)
    assert "optional" in local.get("/setup").text
    _setup_without_password(local)
    with sessions() as session:
        researcher = session.get(Researcher, 1)
        assert researcher is not None
        assert researcher.password_hash == ""

    page = local.get("/profile")
    assert page.status_code == 200
    assert 'action="/signout"' not in page.text

    fresh = TestClient(app, base_url="http://localhost:8000", follow_redirects=False)
    assert fresh.get("/profile").status_code == 200
    response = fresh.get("/signin?next=/profile")
    assert response.status_code == 303
    assert response.headers["location"] == "/profile"


def test_passwordless_account_is_closed_to_other_host_names(config: object, sessions: sessionmaker[Session]) -> None:
    """A DNS-rebinding page reaches the app under a foreign Host name and must not get a session."""
    from arxiv_scrubber.config import AppConfig
    from arxiv_scrubber.web.app import create_app

    assert isinstance(config, AppConfig)
    app = create_app(config, session_factory=sessions)
    local = _setup_without_password(TestClient(app, base_url="http://127.0.0.1:8000", follow_redirects=False))
    stolen = local.cookies.get("session")
    assert stolen is not None

    foreign = TestClient(app, base_url="http://attacker.example", follow_redirects=False)
    response = foreign.get("/profile")
    assert response.status_code == 303
    assert response.headers["location"].startswith("/signin")
    foreign.cookies.set("session", stolen)
    assert foreign.get("/profile").status_code == 303
    foreign.cookies.clear()
    signin = foreign.get("/signin")
    assert signin.status_code == 200
    assert "no password" in signin.text
    token = csrf_from(foreign, "/signin")
    attempt = foreign.post("/signin", data={"csrf_token": token, "username": "researcher", "password": ""})
    assert attempt.status_code == 401


def test_setup_requires_a_password_on_a_non_local_host_name(
    client: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(client, "/setup")
    response = client.post(
        "/setup", data={"csrf_token": token, "username": "researcher", "categories[]": "astro-ph.CO"}
    )
    assert response.status_code == 422
    assert 'id="password-error"' in response.text
    with sessions() as session:
        assert session.get(Researcher, 1) is None
