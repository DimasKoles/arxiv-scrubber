"""Web-server command."""

from __future__ import annotations

import argparse
from ipaddress import ip_address

import uvicorn

from arxiv_scrubber.config import load_config
from arxiv_scrubber.logging import configure


def run_web(arguments: argparse.Namespace) -> int:
    """Run the ASGI application with Uvicorn."""
    config = load_config()
    if config.local_development and not ip_address(arguments.host).is_loopback:
        raise ValueError("local_development requires the web server to bind to a loopback address")
    configure("web")
    uvicorn.run(
        "arxiv_scrubber.web.app:create_app_from_environment",
        factory=True,
        host=arguments.host,
        port=arguments.port,
        proxy_headers=not config.local_development,
        access_log=False,
    )
    return 0
