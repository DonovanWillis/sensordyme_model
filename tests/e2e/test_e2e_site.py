"""site/index.html journeys: a real static server, headless Chromium.

The public page is one self-contained file. What is asserted: it runs without
errors, fetches nothing from any other origin (no CDN, font host or tracker),
its intro can be skipped, every in-page link lands somewhere, and the basics a
screen reader relies on are present.
"""

from __future__ import annotations

import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest
from e2e_a11y import UNNAMED_CONTROLS_JS
from e2e_support import REPO

expect = pytest.importorskip("playwright.sync_api").expect


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args) -> None:  # noqa: A002 - the base class name
        pass


@pytest.fixture(scope="module")
def site_url():
    handler = functools.partial(_QuietHandler, directory=str(REPO / "site"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="e2e-site")
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_the_site_runs_self_contained_and_without_errors(page, site_url, console_errors):
    origins = set()
    page.on("request", lambda r: origins.add(urlsplit(r.url).netloc) if urlsplit(r.url).scheme in ("http", "https")
            else None)
    response = page.goto(site_url + "/")
    assert response.status == 200
    expect(page).to_have_title("SensorDyme — Driver-Attention Instrument")

    # The intro locks scrolling until it finishes or is skipped.
    page.click("#introSkip")
    expect(page.locator("html")).not_to_have_class("locked", timeout=5_000)
    expect(page.locator("#intro")).to_be_hidden(timeout=5_000)

    # Scroll the whole page so every scroll-driven scene draws at least once.
    height = page.evaluate("() => document.documentElement.scrollHeight")
    for _ in range(0, height, 600):
        page.mouse.wheel(0, 600)
    page.wait_for_timeout(500)
    assert page.evaluate("() => window.scrollY") > 0

    assert origins == {urlsplit(site_url).netloc}, f"requests left the page's own origin: {origins}"
    assert console_errors == []


def test_site_in_page_links_and_accessibility_basics(page, site_url):
    page.goto(site_url + "/")
    page.click("#introSkip")
    assert page.get_attribute("html", "lang") == "en", "no document language for screen readers (WCAG 3.1.1)"
    targets = page.eval_on_selector_all("a[href^='#']", "els => els.map(e => e.getAttribute('href'))")
    assert targets, "the page has no in-page navigation"
    missing = [t for t in targets if t != "#" and page.locator(f"[id='{t[1:]}']").count() != 1]
    assert missing == [], f"links to nowhere: {missing}"
    assert page.evaluate(UNNAMED_CONTROLS_JS) == []
