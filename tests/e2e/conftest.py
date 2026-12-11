"""Browser acceptance tier: simulated device, real server, headless Chromium.

Every journey here drives a real browser (Playwright, headless Chromium)
against a real, locally started server:

  * the device's local dashboard (core/dashboard.py, served by the real runtime
    in services/runtime.py) on a SIMULATED device -- sim/ camera and scripted
    perception, never real footage -- started by tests/e2e/sim_device.py;
  * the real backend (cloud/app.py via `python -m sim.backend`, throwaway data)
    the device reports to;
  * site/index.html, served as static files.

OPT-IN. These tests are collected with the rest of tests/ but SKIPPED unless
the run selects them with `-m e2e` (`make test-e2e`), and skipped as well when
Playwright or its Chromium is not installed, so `make test` / CI's `test` job
are unaffected either way. Install with:

    uv pip install -r requirements-e2e.txt && python -m playwright install --only-shell chromium

SD_E2E_REQUIRE=1 turns "cannot run here" into an error instead of a skip (CI).
SD_E2E_KEEP=1 keeps the temp directory with the device/backend logs.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import pytest
from e2e_support import Backend, Device

E2E_DIR = Path(__file__).resolve().parent

#: Generous: a device boots in ~5-15 s on a laptop, and a journey that restarts
#: one pays that twice. pytest.ini's 60 s is for unit tests.
E2E_TIMEOUT_S = 240


# ----------------------------------------------------------------------------- opt-in + skips
def pytest_configure(config) -> None:
    # Registered here, not in pytest.ini, so this tier is self-contained.
    config.addinivalue_line("markers", "e2e: browser acceptance journeys (Playwright); run with `make test-e2e`")


def _playwright_problem() -> Optional[str]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return "playwright is not installed (pip install -r requirements-e2e.txt)"
    try:
        import pytest_playwright  # noqa: F401
    except ImportError:
        return "pytest-playwright is not installed (pip install -r requirements-e2e.txt)"
    try:
        # The real check: can a headless Chromium start here?
        with sync_playwright() as p:
            p.chromium.launch(headless=True).close()
    except Exception as exc:  # noqa: BLE001 - any launch failure means "cannot run here"
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        return (f"headless Chromium for Playwright cannot start ({first}); "
                "run: python -m playwright install --only-shell chromium")
    return None


def pytest_collection_modifyitems(config, items) -> None:
    mine = [item for item in items if Path(str(item.fspath)).resolve().is_relative_to(E2E_DIR)]
    if not mine:
        return
    expr = config.getoption("markexpr", "") or ""
    selected = "e2e" in expr and "not e2e" not in expr
    problem = None if not selected else _playwright_problem()
    if problem and os.environ.get("SD_E2E_REQUIRE") == "1":
        # CI sets this: a job that exists to run these must not go green by skipping them all.
        raise pytest.UsageError(f"SD_E2E_REQUIRE=1 but the e2e tier cannot run: {problem}")
    for item in mine:
        item.add_marker(pytest.mark.e2e)
        item.add_marker(pytest.mark.timeout(E2E_TIMEOUT_S))
        if not selected:
            item.add_marker(pytest.mark.skip(reason="browser acceptance tier: run with `make test-e2e` (-m e2e)"))
        elif problem:
            item.add_marker(pytest.mark.skip(reason=problem))


@pytest.fixture(scope="session")
def e2e_root():
    root = Path(tempfile.mkdtemp(prefix="sensordyme-e2e-"))
    yield root
    if os.environ.get("SD_E2E_KEEP") != "1":
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="session")
def backend(e2e_root):
    server = Backend(e2e_root).start()
    yield server
    server.stop()


@pytest.fixture(scope="session")
def driver_device(e2e_root, backend):
    """The shipped configuration: role driver_safety, the drowsy scenario (it
    raises a simulated drowsiness alert shortly after calibration)."""
    device = Device(e2e_root, backend, index=0, scenario="drowsy").start()
    yield device
    device.stop()


# ----------------------------------------------------------------------------- browser
@pytest.fixture
def console_errors(page):
    """Every console error and uncaught page exception for this page."""
    errors: list[str] = []
    page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)
    page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
    return errors
