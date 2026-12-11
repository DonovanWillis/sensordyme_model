"""Device dashboard journeys: simulated device, real server, headless Chromium.

The page under test is core/dashboard.py's `_PAGE`, served by the real runtime
of a SIMULATED device (tests/e2e/sim_device.py). Every assertion is about what
the page shows or sends, cross-checked against the device's own API.
"""

from __future__ import annotations

import re
import time
from urllib.parse import quote, urlsplit

import pytest
from e2e_a11y import CONTRAST_JS, UNNAMED_CONTROLS_JS
from e2e_support import Device, free_port, http_json, http_status

expect = pytest.importorskip("playwright.sync_api").expect

LIVE_TIMEOUT_MS = 20_000


def _open(page, device, token: str | None = "default"):
    token = device.token if token == "default" else token
    url = f"{device.url}/" + (f"?token={quote(token, safe='')}" if token is not None else "")
    return page.goto(url)


def _mode_button(page, title: str):
    return page.locator("#modes button", has_text=title)


@pytest.fixture(scope="module")
def general_device(e2e_root, backend):
    """Role `general` (no preset floor, so the mode buttons can change module),
    with its cloud backend UNREACHABLE from boot: the local dashboard must not
    depend on the cloud (local-first)."""
    dead_cloud = f"http://127.0.0.1:{free_port()}"
    device = Device(e2e_root, backend, index=1, role="general", scenario="attentive",
                    backend_url=dead_cloud).start()
    yield device
    device.stop()


@pytest.fixture
def open_bind_server():
    """The real DashboardServer with NO token, configured as on a LAN bind.

    `_network_reachable` is set by hand instead of binding 0.0.0.0, so the test
    never opens a port to the network (or trips the macOS firewall prompt). The
    gate under test reads exactly that flag at request time."""
    from core.dashboard import DashboardServer

    server = DashboardServer(host="127.0.0.1", port=0, token=None, module_name="driver_attention")
    server._network_reachable = True
    url = server.start()
    yield url.replace("localhost", "127.0.0.1")
    server.close()


# ----------------------------------------------------------------------------- auth: fail closed
def test_unauthenticated_browser_is_refused_and_told_why(page, driver_device):
    statuses: dict[str, int] = {}
    page.on("response", lambda r: statuses.setdefault(urlsplit(r.url).path, r.status))

    _open(page, driver_device, token=None)
    expect(page.locator("#sub")).to_contain_text("device token required", timeout=LIVE_TIMEOUT_MS)
    page.wait_for_timeout(1500)  # several polls
    assert statuses.get("/api/state") == 401
    assert statuses.get("/stream") == 401
    # Nothing from the device reached the page.
    expect(page.locator("#uptime")).to_have_text("0:00")
    expect(page.locator("#modecard")).to_be_hidden()
    expect(page.locator("#timeline")).to_contain_text("no events yet")

    _open(page, driver_device, token="not-the-device-token")
    expect(page.locator("#sub")).to_contain_text("device token required", timeout=LIVE_TIMEOUT_MS)
    expect(page.locator("#uptime")).to_have_text("0:00")

    # The same refusals without a browser, and the M6 rule: a token in the URL
    # never authorises a write.
    for path in ("/api/state", "/api/events", "/api/presets", "/api/health", "/stream"):
        assert http_status(driver_device.url + path) == 401, path
    body = b'{"preset": "driver_safety"}'
    status = http_status(f"{driver_device.url}/api/preset?token={quote(driver_device.token)}", method="POST",
                         body=body, headers={"Content-Type": "application/json"})
    assert status == 401


def test_a_network_bind_with_no_token_configured_refuses_everyone(page, open_bind_server):
    _open_url = open_bind_server
    page.goto(_open_url + "/?token=anything")
    expect(page.locator("#sub")).to_contain_text("device token required", timeout=LIVE_TIMEOUT_MS)
    for path in ("/api/state", "/api/presets", "/stream"):
        assert http_status(_open_url + path) == 401
        assert http_status(_open_url + path, headers={"X-Device-Token": "anything"}) == 401
        assert http_status(_open_url + path, headers={"X-Device-Token": ""}) == 401


# ----------------------------------------------------------------------------- login + live status
def test_login_with_token_renders_live_status_and_video(page, driver_device, console_errors):
    _open(page, driver_device)
    module = driver_device.api("/api/state")["module"]
    expect(page.locator("#sub")).to_have_text(f"{module} · live", timeout=LIVE_TIMEOUT_MS)

    # The session clock is the device's, and it moves.
    first = page.locator("#uptime").inner_text()
    page.wait_for_timeout(2500)
    second = page.locator("#uptime").inner_text()
    assert first != second, "uptime did not advance: the page is not polling the device"
    assert int(second.split(":")[-1]) + 60 * int(second.split(":")[-2]) >= 1

    # The MJPEG stream decodes into real frames from the simulated camera.
    page.wait_for_function("() => document.getElementById('cam').naturalWidth > 0", timeout=LIVE_TIMEOUT_MS)
    width = page.evaluate("() => document.getElementById('cam').naturalWidth")
    assert width == 640
    risk = driver_device.api("/api/state")["risk"]
    assert risk, "the device has sampled no risk yet"
    expect(page.locator("#risknow")).to_have_text(re.compile(r"^\d{1,3}%$"))
    assert page.locator("#statusText").inner_text() in ("Monitoring", "Activity in progress")
    assert console_errors == []


def test_a_simulated_event_reaches_the_timeline(page, driver_device, console_errors):
    _open(page, driver_device)
    # The drowsy scenario closes the (simulated) eyes after calibration.
    row = page.locator("#timeline li", has_text="drowsiness").first
    expect(row).to_be_visible(timeout=90_000)
    expect(row.locator(".dot")).to_have_class("dot loud")
    expect(row.locator(".sig")).to_contain_text("eyes closed")
    expect(page.locator("#counts .chip", has_text="drowsiness")).to_be_visible()
    assert int(page.locator("#total").inner_text()) >= 1

    # The page shows what the device recorded: the same event, marked simulated.
    events = driver_device.api("/api/events?limit=100")["events"]
    drowsy = [e for e in events if e["type"] == "drowsiness"]
    assert drowsy and all(e["simulated"] is True for e in drowsy)
    assert console_errors == []


# ----------------------------------------------------------------------------- modes
def test_a_refused_mode_switch_is_reported_and_changes_nothing(page, driver_device, console_errors):
    _open(page, driver_device)
    expect(page.locator("#modecard")).to_be_visible(timeout=LIVE_TIMEOUT_MS)
    expect(_mode_button(page, "Driver Safety")).to_have_attribute("aria-pressed", "true")
    expect(_mode_button(page, "Elderly Monitoring")).to_have_attribute("aria-pressed", "false")

    _mode_button(page, "Elderly Monitoring").click()
    # The device's own reason, from its 409, not silence.
    expect(page.locator("#modeMsg")).to_contain_text("role is 'driver_safety'", timeout=LIVE_TIMEOUT_MS)
    expect(page.locator("#modeMsg")).to_have_attribute("role", "status")  # announced, not just painted
    page.wait_for_timeout(1500)
    expect(_mode_button(page, "Driver Safety")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#sub")).to_have_text("driver_attention · live")
    assert driver_device.api("/api/presets")["active"].startswith("driver_safety")
    assert driver_device.api("/api/state")["module"] == "driver_attention"
    failures = page.evaluate(CONTRAST_JS)
    assert failures == [], f"the refusal message is hard to read: {failures}"
    # Chromium itself logs every 4xx fetch; the device's 409 is the only one allowed.
    assert console_errors == [
        "console.error: Failed to load resource: the server responded with a status of 409 (Conflict)"]


def test_mode_switch_persists_across_reload_outage_and_restart(page, general_device):
    """Cloud unreachable throughout (local-first). Switch mode in the page; it
    holds across a reload; the page says so when the device goes away and
    recovers by itself when the device comes back with the mode it had."""
    _open(page, general_device)
    expect(page.locator("#sub")).to_have_text("driver_attention · live", timeout=LIVE_TIMEOUT_MS)
    expect(page.locator("#modecard")).to_be_visible()

    _mode_button(page, "Elderly Monitoring").click()
    expect(_mode_button(page, "Elderly Monitoring")).to_have_attribute("aria-pressed", "true", timeout=30_000)
    expect(page.locator("#sub")).to_contain_text("fall_detection", timeout=LIVE_TIMEOUT_MS)
    assert general_device.api("/api/presets")["active"] == "elderly_monitoring"
    assert http_json(f"{general_device.url}/api/health", general_device.auth)["components"][
        "cloud_uplink"]["state"] != "ok", "the cloud was meant to be unreachable for this device"

    page.reload()
    expect(_mode_button(page, "Elderly Monitoring")).to_have_attribute("aria-pressed", "true",
                                                                        timeout=LIVE_TIMEOUT_MS)
    expect(_mode_button(page, "Driver Safety")).to_have_attribute("aria-pressed", "false")

    # The device stops: the page must not keep presenting a live device.
    general_device.stop()
    expect(page.locator("#sub")).to_have_text("reconnecting…", timeout=10_000)
    frozen = page.locator("#uptime").inner_text()
    page.wait_for_timeout(1500)
    assert page.locator("#uptime").inner_text() == frozen

    # It comes back (same state dir: a reboot). No reload: the page recovers.
    general_device.start()
    expect(page.locator("#sub")).to_have_text("fall_detection · live", timeout=30_000)
    expect(_mode_button(page, "Elderly Monitoring")).to_have_attribute("aria-pressed", "true", timeout=15_000)
    assert general_device.api("/api/presets")["active"] == "elderly_monitoring"


# ----------------------------------------------------------------------------- secrets
def test_the_token_is_not_rendered_into_html_urls_or_api_bodies(page, driver_device):
    token = driver_device.token

    def seen(text: str) -> bool:
        return token in text or quote(token, safe="") in text

    # Every check below first lands in a plain bool: a failing assert then prints
    # `assert not True`, never the URL or page that holds the token.
    requests = []
    page.on("request", requests.append)

    response = _open(page, driver_device)
    leaked = seen(response.text())
    assert not leaked, "the served page contains the token"
    assert response.headers.get("referrer-policy") == "no-referrer"
    expect(page.locator("#sub")).to_contain_text("· live", timeout=LIVE_TIMEOUT_MS)
    page.wait_for_function("() => document.getElementById('cam').naturalWidth > 0", timeout=LIVE_TIMEOUT_MS)

    # Out of the address bar (and so out of history, bookmarks and screenshots).
    leaked = seen(page.url)
    assert not leaked, "the token stayed in the address bar"

    # In the DOM the token is only where an <img> forces it: the stream URL.
    dom = page.evaluate("""() => { const c = document.documentElement.cloneNode(true);
        c.querySelector('#cam').removeAttribute('src'); return c.outerHTML; }""")
    leaked = seen(dom)
    assert not leaked, "the token is rendered into the page's HTML"
    in_stream_url = seen(page.get_attribute("#cam", "src") or "")
    assert in_stream_url, "the stream URL should carry the token (an <img> cannot send a header)"

    # On the wire: /api calls carry it in a header only; only GET /stream (and
    # the operator's own navigation) have it in a URL.
    api = [r for r in requests if urlsplit(r.url).path.startswith("/api/")]
    assert api, "the page made no API calls"
    for r in api:
        path = urlsplit(r.url).path
        leaked = seen(r.url)
        assert not leaked, f"{path}: token in the URL"
        header_ok = r.headers.get("x-device-token") == token
        assert header_ok, f"{path}: token not sent as X-Device-Token"
    carriers = sorted({(r.method, urlsplit(r.url).path) for r in requests if seen(r.url)})
    assert carriers == [("GET", "/"), ("GET", "/stream")], carriers
    navigations = [r for r in requests if seen(r.url) and urlsplit(r.url).path == "/"]
    assert len(navigations) == 1 and navigations[0] is requests[0], "only the opening navigation may carry it"

    # The device never echoes it back.
    for path in ("/api/state", "/api/presets", "/api/health", "/api/events?limit=50"):
        leaked = seen(str(driver_device.api(path)))
        assert not leaked, path

    # A reload of the cleaned URL still works: the tab keeps the token, not the URL.
    page.reload()
    expect(page.locator("#sub")).to_contain_text("· live", timeout=LIVE_TIMEOUT_MS)
    leaked = seen(page.url)
    assert not leaked


# ----------------------------------------------------------------------------- accessibility
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_accessibility_basics(page, driver_device, scheme):
    page.emulate_media(color_scheme=scheme)
    _open(page, driver_device)
    expect(page.locator("#sub")).to_contain_text("· live", timeout=LIVE_TIMEOUT_MS)
    expect(page.locator("#modecard")).to_be_visible(timeout=LIVE_TIMEOUT_MS)
    page.wait_for_timeout(500)

    assert page.get_attribute("html", "lang") == "en"
    assert page.title().strip()
    assert (page.get_attribute("#cam", "alt") or "").strip()
    assert page.evaluate(UNNAMED_CONTROLS_JS) == []
    pressed = page.eval_on_selector_all("#modes button", "els => els.map(e => e.getAttribute('aria-pressed'))")
    assert pressed and set(pressed) <= {"true", "false"} and pressed.count("true") == 1
    failures = page.evaluate(CONTRAST_JS)
    assert failures == [], f"text below WCAG AA contrast ({scheme}): {failures}"


def test_no_console_errors_across_a_session(page, driver_device, console_errors):
    _open(page, driver_device)
    expect(page.locator("#sub")).to_contain_text("· live", timeout=LIVE_TIMEOUT_MS)
    expect(page.locator("#modecard")).to_be_visible(timeout=LIVE_TIMEOUT_MS)
    page.wait_for_function("() => document.getElementById('cam').naturalWidth > 0", timeout=LIVE_TIMEOUT_MS)
    _mode_button(page, "Driver Safety").click()  # the active mode: a no-op switch
    page.wait_for_timeout(2000)
    page.reload()
    expect(page.locator("#sub")).to_contain_text("· live", timeout=LIVE_TIMEOUT_MS)
    page.wait_for_timeout(1000)
    assert console_errors == []
    # Sanity: the probe would have seen one.
    page.evaluate("() => console.error('probe')")
    time.sleep(0.2)
    assert console_errors == ["console.error: probe"]
