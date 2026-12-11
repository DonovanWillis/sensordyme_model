"""Servers for the browser acceptance tier (tests/e2e/): the real backend and a
SIMULATED device, each a real process on a free loopback port."""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
E2E_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------- helpers
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_status(url: str, headers: Optional[dict] = None, method: str = "GET", body: Optional[bytes] = None,
                timeout: float = 5.0) -> int:
    request = urllib.request.Request(url, data=body, headers=headers or {}, method=method)  # noqa: S310 - loopback
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - loopback test URL
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def http_json(url: str, headers: Optional[dict] = None, timeout: float = 5.0) -> dict:
    request = urllib.request.Request(url, headers=headers or {})  # noqa: S310 - loopback
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - loopback test URL
        return json.loads(response.read())


def wait_until(check, timeout_s: float, what: str, interval_s: float = 0.25):
    deadline = time.monotonic() + timeout_s
    last_exc: Optional[BaseException] = None
    while time.monotonic() < deadline:
        try:
            value = check()
            if value:
                return value
        except Exception as exc:  # noqa: BLE001 - retried until the deadline
            last_exc = exc
        time.sleep(interval_s)
    raise AssertionError(f"timed out after {timeout_s:.0f}s waiting for {what}" +
                         (f" (last error: {last_exc})" if last_exc else ""))


def _child_env() -> dict:
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", SENSORDYME_MDNS="0", QT_QPA_PLATFORM="offscreen",
               SDL_AUDIODRIVER="dummy", MPLBACKEND="Agg")
    return env


def _stop(process: Optional[subprocess.Popen], timeout_s: float = 20.0) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


# ----------------------------------------------------------------------------- servers
class Backend:
    """The real backend (cloud/app.py) via `python -m sim.backend`, throwaway data."""

    def __init__(self, root: Path, devices: int = 3) -> None:
        self.root = root
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.data_dir = root / "backend"
        self.log = root / "backend.log"
        self.devices = devices
        self.process: Optional[subprocess.Popen] = None

    @property
    def factory(self) -> Path:
        return self.data_dir / "factory.json"

    def start(self) -> "Backend":
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as log:
            process = subprocess.Popen(  # noqa: S603 - our own module, fixed argv
                [sys.executable, "-m", "sim.backend", "--host", "127.0.0.1", "--port", str(self.port),
                 "--data-dir", str(self.data_dir), "--devices", str(self.devices)],
                cwd=str(REPO), env=_child_env(), stdout=log, stderr=subprocess.STDOUT,
            )
        self.process = process
        wait_until(lambda: _alive(process, self.log) and http_status(f"{self.url}/v1/health") == 200,
                   60, "the backend to answer /v1/health")
        wait_until(self.factory.exists, 10, "factory.json")
        return self

    def stop(self) -> None:
        _stop(self.process)


class Device:
    """One SIMULATED device process: the real runtime and its dashboard."""

    def __init__(self, root: Path, backend: Backend, *, index: int, role: Optional[str] = None,
                 scenario: str = "attentive", backend_url: Optional[str] = None) -> None:
        self.state_dir = root / f"device{index}"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.index = index
        self.role = role
        self.scenario = scenario
        self.backend_url = backend_url
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log = root / f"device{index}.log"
        self.process: Optional[subprocess.Popen] = None
        # A fresh random token per device, written where VirtualDevice reads it.
        # Never printed, never in a URL the tests log.
        token_file = self.state_dir / "dashboard_token"
        if not token_file.exists():
            token_file.write_text(secrets.token_urlsafe(18))
        self.token = token_file.read_text().strip()

    @property
    def auth(self) -> dict:
        return {"X-Device-Token": self.token}

    def start(self) -> "Device":
        argv = [sys.executable, str(E2E_DIR / "sim_device.py"), "--state-dir", str(self.state_dir),
                "--dashboard-port", str(self.port), "--factory", str(self.backend.factory),
                "--device-index", str(self.index), "--scenario", self.scenario]
        if self.role:
            argv += ["--role", self.role]
        if self.backend_url:
            argv += ["--backend", self.backend_url]
        with self.log.open("ab") as log:
            process = subprocess.Popen(argv, cwd=str(REPO), env=_child_env(),  # noqa: S603 - fixed argv
                                       stdout=log, stderr=subprocess.STDOUT)
        self.process = process
        wait_until(lambda: _alive(process, self.log) and
                   http_status(f"{self.url}/api/state", self.auth, timeout=2) == 200,
                   90, "the simulated device's dashboard")
        return self

    def stop(self) -> None:
        _stop(self.process)
        # The dashboard socket is closed with the process.
        wait_until(lambda: _closed(self.port), 15, "the dashboard port to close")

    def api(self, path: str) -> dict:
        return http_json(f"{self.url}{path}", self.auth)


def _alive(process: subprocess.Popen, log: Path) -> bool:
    """True while `process` runs; an exit is an error with the tail of its log."""
    if process.poll() is not None:
        raise RuntimeError(f"{log.stem} process exited ({process.returncode}); see {log}:\n"
                           f"{log.read_text(errors='replace')[-3000:]}")
    return True


def _closed(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) != 0
