"""Scenario controller for the iOS UI tests (ios/UITests, scripts/sim/ios_uitest.sh).

    python scripts/sim/uitest_control.py --work DIR [--app-port 8787] [--backend-port 8797] [--control-port 8790]

Runs the real backend (sim.backend, throwaway data in DIR) and one virtual
SensorDyme (sim.virtual_device), and puts a small HTTP proxy in front of the
backend on --app-port, the address a Simulator build uses by default
(http://localhost:8787). The device reports to the backend directly, so a fault
injected at the proxy is something only the app sees, exactly like a phone that
loses the server while the device keeps working.

The UI tests drive scenarios through the control port (127.0.0.1 only):

    POST /fresh?claimed=1|0[&tag=T]   EVERY TEST STARTS HERE (ios/UITests/Stack.swift fresh()):
                                      a brand-new world. The device and backend are stopped and
                                      their data deleted; a new backend (new database and JWT secret,
                                      empty rate limiters, no events/rules/zones/drafts) starts with
                                      a NEW account (uitest-<n>@sensordyme.local) and a newly
                                      provisioned device with a new identity; proxy faults are off.
                                      claimed=1 (the default) claims the device for the account;
                                      claimed=0 leaves it unclaimed (the discovery journey pairs it).
                                      Answers once the device has reported to the new backend, so no
                                      test starts against a device that is still booting (~20 s).
                                      dashboard=1 (M12) also serves the device's local API on 127.0.0.1:8899
                                      WITH a dashboard token (sim/device.py), so the app's sd-local-v1
                                      session is what lets it in, never "being on loopback".
                                      scenario=NAME (M13, default attentive) starts the new device
                                      with that sim/scenario.py scenario, e.g. showcase (presentation
                                      mode's repeating, simulated distraction demo).
    POST /backend/stop                M12: stop the backend process (the device loses it too) and close the
                                      app's address: "the MacBook backend is OFF". Only /fresh restarts it.
    GET  /device/local                M12: the device's own /api/state policy.protection and how many
                                      phones it trusts, read with its token (what the DEVICE says).
    GET  /state                       mode, device process, scenario, claim code, current account
    GET  /session                     a fresh login for the current account (token, email) for -orynSession
    POST /mode?m=MODE[&path=/v1/...]  what the proxy does with app requests under `path` (default: every
                                      /v1/ request except /v1/health):
                                        pass     forward
                                        down     stop listening (server down; `path` ignored)
                                        garbage  200 with invalid JSON
                                        html     200 with a web page (a Wi-Fi sign-in page)
                                        empty    200 with an empty body
                                        error500 500 {"detail": "database is locked"}
                                        gateway  502 with a reverse proxy's HTML error page
                                        freeze   replay the last good GET /v1/devices reply (stale
                                                 telemetry: online=true, last_seen frozen); other paths pass
    GET  /app/alert-decisions         M14: every alert-sound decision the app (DEBUG build) made, read from
                                      its Simulator data container (AlertDecisionJournal in
                                      ios/Sources/Notifications.swift): {"decisions": [...]}. The sound
                                      cannot be observed from a UI test; this is the app's own record.
    POST /app/alert-decisions/clear   M14: delete that record (a journey starts from none)
    POST /device/stop                 kill the virtual device process (it goes offline)
    POST /device/start?scenario=NAME  (re)start it with a scenario from sim/scenario.py
    POST /claim                       claim the device for the demo account (what "Add device" does)
    POST /protection?action=stop|resume
    POST /health?freeze=1|0           freeze the device's health sample while it keeps polling (SIGUSR1 to
                                      sim.virtual_device: the link stays live, the monitoring evidence
                                      goes stale after the backend's 30 s), or let samples flow again.
                                      Answers once the device has acknowledged it in device.log.
    --- Pairing -> backend binding (docs/PAIRING_BACKEND_BINDING.md, docs/E2E_PAIRING_MATRIX.md) ---
    Every stack backend has a FIXED, distinct backend id (BACKEND_A_ID, BACKEND_B_ID), written to its
    data directory before it starts, so `/v1/health` names it and a test (and proxy.log) can tell which
    backend answered. The app is launched with `-orynBackendAllow <A>,<B>` (Stack.swift), so its
    discovery can never adopt a backend outside the stack (e.g. a real one on the same Mac).
    POST /fresh?...&ble=1             the new device is NOT started: a virtual Bluetooth peripheral
                                      (sim.ble_peripheral, the device's real provisioning + proof-of-
                                      possession code) listens on 127.0.0.1:--ble-port instead and starts
                                      the device runtime (reporting to backend A) once Wi-Fi is joined.
                                      The app reaches it with `-orynSimulatedBLE 127.0.0.1:<port>`.
    GET  /ble/label                   the printed label: device id, setup code, QR text (throwaway).
    POST /ble/stop | /ble/start       interrupt pairing (the peripheral powers off) / power it on again
                                      with the same identity and setup code.
    POST /backend/restart[?rotate_secret=1]
                                      stop backend A and start it again on the SAME data (same id,
                                      accounts, sessions, device rows, port). The proxy stays up.
                                      rotate_secret=1: with a new JWT secret, so every session it
                                      issued is now invalid (scenario 15).
    POST /backend-b/start[?mdns=1]    a second real backend (own port --backend-b-port, own data, id
                                      BACKEND_B_ID) with the SAME email/password as the current account
                                      (so a token from A is a stranger to B). mdns=1 publishes it as
                                      _sensordyme-api._tcp (bound to 0.0.0.0 so the Simulator can reach
                                      the advertised LAN address): discovery is exercised for real.
    POST /backend-b/stop
    POST /device/ip-change            restart the device (same identity, same backend) with its local
                                      API on --local-alt-port instead of 8899: its address changed.
    GET  /proxy/requests?since=N      every app request the proxy saw after sequence N, each with the
                                      backend id that answered it ({"requests": [...], "next": M}).
    POST /session/revoke?token=T      revoke that session on backend A (POST /v1/logout with it).
    POST /reset                       (manual use) server answering, custom rules off, plain driver_safety
                                      mode, device running "attentive", protection resumed. Keeps the
                                      account, pairing and event history; the tests use /fresh.

Every request is answered with JSON. Nothing leaves the machine; no camera is used.

Rendering the phone's camera-privacy behaviour (M8.4, owner Decision C): by
default the virtual device runs with no local feed (--no-dashboard), which is
what the journeys need. `--device-dashboard-port N` serves its feed on N (the
app reaches it over loopback), and `--no-local-camera-while-stopped` sets
`dashboard.local_camera_while_stopped: false`, so a stopped device shows the
app what a phone NOT on the device's own network sees ("Camera off") rather
than the local view ("Local view -- not monitoring"). Both are for renders;
the test runner passes neither.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[2]
DEMO_EMAIL = "demo@sensordyme.local"
DEMO_PASSWORD = "sensordyme-demo"  # noqa: S105 - the throwaway sim.backend demo account
GARBAGE = b'{"devices": [ this is not JSON'
PORTAL = b"<!DOCTYPE html><html><head><title>Sign in to Wi-Fi</title></head><body>Accept terms</body></html>"
GATEWAY = (b"<html><head><title>502 Bad Gateway</title></head><body><center><h1>502 Bad Gateway</h1></center>"
           b"<hr><center>nginx</center></body></html>")
MODES = ("pass", "down", "garbage", "html", "empty", "error500", "gateway", "freeze")
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "content-encoding"}
# The controller signs the demo account in once per app launch (see session()),
# far more often than the backend's per-address login limit (10 per 5 minutes)
# allows from 127.0.0.1. The backend under test is told to key its rate limits
# on this header (SENSORDYME_CLIENT_IP_HEADER, cloud/app.py _client_ip), the
# controller's own logins carry a distinct value each, and the proxy strips it
# from the app's requests, whose limits are unchanged (keyed on 127.0.0.1).
CONTROLLER_CLIENT_HEADER = "X-UITest-Controller"
#: M12: the virtual device's local API (feed, /api/local/*) when a test asks for it
#: (POST /fresh?dashboard=1). Loopback only, and always with a dashboard token.
LOCAL_PORT = 8899
#: The stack's backend ids (cloud/mdns.py backend_id format, "bk_" + 12 hex).
#: Fixed and distinct, so "which backend answered" is a fact in every log line
#: and the app's allowlist (-orynBackendAllow) can name them before they start.
#: "7e57" reads "test": never the id of a real backend.
BACKEND_A_ID = "bk_7e57a0000001"
BACKEND_B_ID = "bk_7e57b0000002"
BLE_PORT = 8791
BACKEND_B_PORT = 8798
LOCAL_ALT_PORT = 8900


def _wait_health(url: str, expect_id: str, log: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"backend exited ({process.returncode}); see {log}")
        try:
            with urllib.request.urlopen(f"{url}/v1/health", timeout=2) as r:  # noqa: S310 - loopback
                answered = json.loads(r.read() or b"{}").get("id")
            if answered != expect_id:
                raise SystemExit(f"the backend at {url} says id {answered!r}, not {expect_id!r}")
            return
        except OSError:
            time.sleep(0.3)
    raise SystemExit(f"backend did not come up; see {log}")


class Stack:
    def __init__(self, work: Path, backend_port: int, python: str, dashboard_port: int | None = None,
                 local_camera_while_stopped: bool = True, backend_b_port: int = BACKEND_B_PORT,
                 ble_port: int = BLE_PORT, local_alt_port: int = LOCAL_ALT_PORT) -> None:
        self.work, self.python = work, python
        self.backend_id = BACKEND_A_ID
        self.backend_b_port, self.ble_port, self.local_alt_port = backend_b_port, ble_port, local_alt_port
        self.backend_b: subprocess.Popen | None = None
        self.backend_b_mdns = False
        self.ble: subprocess.Popen | None = None
        #: The device's local API port when it serves one (LOCAL_PORT, or the
        #: alternate one after POST /device/ip-change).
        self.local_port = LOCAL_PORT
        #: Every app request through the proxy: (seq, time, method, path, status, mode, backend id).
        self.requests: list[dict] = []
        self.requests_lock = threading.Lock()
        #: Render options (module docstring): the device's own feed, and whether a
        #: stopped device still shows it on the local network.
        self.dashboard_port = dashboard_port
        self.local_camera_while_stopped = local_camera_while_stopped
        #: M12: this test's device serves its local API on LOCAL_PORT (POST /fresh?dashboard=1).
        self.local_dashboard = False
        # The account the tests sign in with. /fresh replaces it with a new one.
        self.email, self.password = DEMO_EMAIL, DEMO_PASSWORD
        self.generation = 0
        self.backend_url = f"http://127.0.0.1:{backend_port}"
        self.backend_port = backend_port
        self.mode = "pass"
        self.fault_path = "/v1/"
        # The last good GET /v1/devices reply the app received (for "freeze").
        self.last_devices: bytes | None = None
        self.scenario: str | None = None
        self.health_frozen = False
        self.backend: subprocess.Popen | None = None
        self.device: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self._token: str | None = None

    # ------------------------------------------------------------------ processes
    def _env(self) -> dict[str, str]:
        return {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(REPO),
                "SENSORDYME_CLIENT_IP_HEADER": CONTROLLER_CLIENT_HEADER}

    def start_backend(self) -> None:
        data = self.work / "backend"
        data.mkdir(parents=True, exist_ok=True)
        # The fixed id, before the backend's first /v1/health could mint a random one.
        (data / ".backend_id").write_text(BACKEND_A_ID + "\n")
        log = open(self.work / "backend.log", "ab")  # noqa: SIM115 - lives as long as the process
        self.backend = subprocess.Popen(
            [self.python, "-m", "sim.backend", "--port", str(self.backend_port), "--data-dir",
             str(data), "--email", self.email, "--password", self.password],
            cwd=REPO, env=self._env(), stdout=log, stderr=subprocess.STDOUT)
        _wait_health(self.backend_url, BACKEND_A_ID, self.work / "backend.log", self.backend)

    def restart_backend(self, rotate_secret: bool = False) -> None:
        """POST /backend/restart: the same backend (data, id, port) after a restart.
        rotate_secret: with a new JWT signing secret, so every session it issued
        is invalid (scenario 15: the server can no longer vouch for the token)."""
        self.stop_backend()
        if rotate_secret:
            (self.work / "backend" / ".jwt_secret").unlink(missing_ok=True)
            self._token = None
        self.start_backend()

    # ------------------------------------------------------------------ backend B
    @property
    def backend_b_url(self) -> str:
        return f"http://127.0.0.1:{self.backend_b_port}"

    def start_backend_b(self, mdns: bool = False) -> None:
        self.stop_backend_b()
        data = self.work / "backend_b"
        data.mkdir(parents=True, exist_ok=True)
        (data / ".backend_id").write_text(BACKEND_B_ID + "\n")
        env = self._env()
        if mdns:
            env["SENSORDYME_PORT"] = str(self.backend_b_port)  # what cloud/mdns.py announces
        log = open(self.work / "backend_b.log", "ab")  # noqa: SIM115
        # Advertised over mDNS, it must answer at the LAN address it announces;
        # otherwise loopback only, like backend A.
        host = "0.0.0.0" if mdns else "127.0.0.1"  # noqa: S104 - opt-in, throwaway data
        self.backend_b = subprocess.Popen(
            [self.python, "-m", "sim.backend", "--host", host, "--port", str(self.backend_b_port),
             "--data-dir", str(data), "--email", self.email, "--password", self.password,
             *(["--mdns"] if mdns else [])],
            cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.backend_b_mdns = mdns
        _wait_health(self.backend_b_url, BACKEND_B_ID, self.work / "backend_b.log", self.backend_b)

    def stop_backend_b(self) -> None:
        _terminate(self.backend_b)
        self.backend_b = None
        self.backend_b_mdns = False

    # ------------------------------------------------------------------ Bluetooth peripheral
    def start_ble(self) -> None:
        """The unpaired device's Bluetooth side; it starts the device runtime on join."""
        self.stop_ble()
        log_path = self.work / "ble.log"
        # The log is appended to across tests: only THIS start's ready line counts.
        offset = log_path.stat().st_size if log_path.exists() else 0
        log = open(log_path, "ab")  # noqa: SIM115
        self.ble = subprocess.Popen(
            [self.python, "-m", "sim.ble_peripheral", "--port", str(self.ble_port), "--state-dir",
             str(self.work / "device"), "--factory", str(self.work / "backend" / "factory.json"),
             "--start-device", "--backend", self.backend_url, "--scenario", "attentive"],
            cwd=REPO, env=self._env(), stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if self.ble.poll() is not None:
                raise ValueError("the Bluetooth peripheral exited; see ble.log")
            with open(log_path, "rb") as f:
                f.seek(offset)
                ready = b"SIMBLE READY" in f.read()
            if ready and (self.work / "device" / "identity.json").exists():
                return
            time.sleep(0.2)
        raise ValueError("the Bluetooth peripheral did not start within 30 s; see ble.log")

    def stop_ble(self) -> None:
        # Its SIGTERM handler also stops the device runtime it started.
        _terminate(self.ble)
        self.ble = None

    def ble_label(self) -> dict:
        state = self.work / "device"
        code = (state / "ble_setup_code").read_text().strip()
        identity = json.loads((state / "identity.json").read_text())
        device_id = identity.get("hardware_id") or identity.get("device_id")
        return {"device_id": device_id, "setup_code": code, "qr": f"SDSETUP:1:{device_id}:{code}",
                "port": self.ble_port}

    # ------------------------------------------------------------------ proxy record
    def record_request(self, method: str, path: str, status: int, answered_id: str | None) -> dict:
        with self.requests_lock:
            entry = {"seq": len(self.requests) + 1, "time": time.time(), "method": method, "path": path,
                     "status": status, "mode": self.mode,
                     # The backend the proxy forwards to (always A); for /v1/health,
                     # the id that backend itself put in its answer.
                     "backend_id": answered_id or (self.backend_id if self.backend else None)}
            self.requests.append(entry)
        return entry

    def factory(self) -> dict:
        return json.loads((self.work / "backend" / "factory.json").read_text())

    def start_device(self, scenario: str) -> None:
        with self.lock:
            self._stop_device_locked()
            log = open(self.work / "device.log", "ab")  # noqa: SIM115
            port = self.dashboard_port or (self.local_port if self.local_dashboard else None)
            # With a port the virtual device ALWAYS has a dashboard token
            # (sim/device.py `dashboard_token`): on loopback with no token the
            # dashboard would let everything in, and a local-access journey
            # would prove nothing about the phone's own credential.
            feed = ["--dashboard-port", str(port)] if port else ["--no-dashboard"]
            device_args = ["--backend", self.backend_url, "--factory", str(self.work / "backend" / "factory.json"),
                           "--state-dir", str(self.work / "device"), "--scenario", scenario, *feed]
            if self.local_camera_while_stopped:
                command = [self.python, "-m", "sim.virtual_device", *device_args]
            else:
                # The device's own config with dashboard.local_camera_while_stopped
                # off; sim/ is unchanged (sim.device.VirtualDevice.config wrapped).
                command = [self.python, "-c", _NO_LOCAL_CAMERA_WHILE_STOPPED, *device_args]
            self.device = subprocess.Popen(command, cwd=REPO, env=self._env(), stdout=log,
                                           stderr=subprocess.STDOUT)
            self.scenario = scenario
            self.health_frozen = False  # a new process starts unfrozen

    def _stop_device_locked(self) -> None:
        if self.device and self.device.poll() is None:
            self.device.terminate()
            try:
                self.device.wait(10)
            except subprocess.TimeoutExpired:
                self.device.kill()
        self.device = None
        self.scenario = None

    def stop_device(self) -> None:
        with self.lock:
            self._stop_device_locked()

    def set_health_frozen(self, frozen: bool) -> None:
        """POST /health: signal the device and wait for its acknowledgement."""
        log = self.work / "device.log"
        marker = b"FAULT health frozen" if frozen else b"FAULT health cleared"
        with self.lock:
            if not (self.device and self.device.poll() is None):
                raise ValueError("the device is not running")
            offset = log.stat().st_size
            self.device.send_signal(signal.SIGUSR1 if frozen else signal.SIGUSR2)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with open(log, "rb") as f:
                f.seek(offset)
                if marker in f.read():
                    self.health_frozen = frozen
                    return
            time.sleep(0.2)
        raise ValueError(f"the device did not acknowledge health freeze={frozen} within 10 s; see device.log")

    def stop_backend(self) -> None:
        _terminate(self.backend)
        self.backend = None

    def close(self) -> None:
        self.stop_ble()
        self.stop_device()
        self.stop_backend()
        self.stop_backend_b()

    def change_device_address(self) -> None:
        """POST /device/ip-change: the same device (identity, backend, pairing) comes
        back with its local API at another address (port); its uplink is unchanged."""
        if not self.local_dashboard:
            raise ValueError("the device serves no local API in this test (fresh with dashboard=1)")
        scenario = self.scenario or "attentive"
        self.local_port = self.local_alt_port if self.local_port == LOCAL_PORT else LOCAL_PORT
        self.start_device(scenario)

    def local_api(self, path: str) -> tuple[int, object]:
        """GET the device's own local API with its dashboard token (M12 journeys).

        The controller's view of what the DEVICE says, independent of the app:
        e.g. that a stop sent from the app over the local path was applied and
        recorded as `by: local_app`."""
        port = self.dashboard_port or self.local_port
        token = (self.work / "device" / "dashboard_token").read_text().strip()
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                         headers={"X-Device-Token": token})
        try:
            with urllib.request.urlopen(request, timeout=5) as r:  # noqa: S310 - loopback
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"null")

    def fresh(self, claimed: bool, tag: str, dashboard: bool = False, scenario: str = "attentive",
              ble: bool = False) -> dict:
        """A new world for one test (POST /fresh in the module docstring).

        Nothing a previous test did can reach the next one: the backend's whole
        data directory (database, JWT secret, factory file) and the device's
        state directory are deleted, and the backend's in-memory rate limiters
        go with its process. The account is new, so the app's own per-account
        reset (AppState.claimLocalState: paired camera, announced alerts, SMS
        number) runs on the next signed-in launch too. The logs are appended
        to, with a marker per test."""
        self.generation += 1
        self.email = f"uitest-{self.generation}@sensordyme.local"
        for name in ("backend.log", "device.log", "proxy.log", "backend_b.log", "ble.log"):
            with open(self.work / name, "a") as f:
                f.write(f"\n===== fresh #{self.generation} for {tag or '?'} "
                        f"({time.strftime('%H:%M:%S')}), account {self.email} =====\n")
        self.stop_ble()
        self.stop_device()
        self.stop_backend()
        self.stop_backend_b()
        for name in ("backend", "device", "backend_b"):
            shutil.rmtree(self.work / name, ignore_errors=True)
        self._token = None
        self.last_devices = None
        self.local_dashboard = dashboard
        self.local_port = LOCAL_PORT
        self.start_backend()
        if ble:
            # Not powered on as an installed device: an unpaired one in its box,
            # reachable over (simulated) Bluetooth only. It reports once it has Wi-Fi.
            if claimed:
                raise ValueError("ble=1 is an unpaired device: use claimed=0")
            self.start_ble()
            return self.state()
        self.start_device(scenario)
        if claimed:
            status, answer = self.api("POST", "/v1/devices/claim",
                                      {"claim_code": self.factory()["devices"][0]["claim_code"]})
            if status != 200:
                raise ValueError(f"claim failed ({status}): {answer}")
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and not self.device_reported():
            if not (self.device and self.device.poll() is None):
                raise ValueError("the virtual device exited while starting; see device.log")
            time.sleep(0.5)
        if not self.device_reported():
            raise ValueError("the virtual device did not report to the new backend within 90 s")
        # A claimed device is handed over READY (calibrated, protecting), the state
        # the journeys and the audit start from: a screen audited while the device
        # was still calibrating shows other text than one audited after, and the
        # audit's findings then depended on how fast the previous test finished.
        while claimed and time.monotonic() < deadline and not self.device_ready():
            time.sleep(0.5)
        if claimed and not self.device_ready():
            raise ValueError("the claimed device did not report ready within 90 s; see device.log")
        return self.state()

    def device_ready(self) -> bool:
        status, answer = self.api("GET", "/v1/devices")
        devices = answer.get("devices") if status == 200 and isinstance(answer, dict) else None
        state = (devices[0].get("status") or {}) if devices else {}
        return (bool(devices and devices[0].get("online")) and state.get("monitoring_state") == "ready"
                and state.get("protection") == "protecting")

    def device_reported(self) -> bool:
        """Whether the device has reported to the current backend yet. Read from the
        throwaway database, so it works for an unclaimed device as well."""
        db = self.work / "backend" / "sensordyme.db"
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
            try:
                row = conn.execute("SELECT MAX(last_seen) FROM devices").fetchone()
            finally:
                conn.close()
        except sqlite3.Error:
            return False
        return bool(row and row[0])

    # ------------------------------------------------------------------ backend API
    def api(self, method: str, path: str, body: dict | None = None, auth: bool = True) -> tuple[int, object]:
        self._calls = getattr(self, "_calls", 0) + 1
        headers = {"Content-Type": "application/json", CONTROLLER_CLIENT_HEADER: f"uitest-controller-{self._calls}"}
        if auth:
            headers["Authorization"] = f"Bearer {self.token()}"
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(f"{self.backend_url}{path}", data=data, method=method, headers=headers)  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=10) as r:  # noqa: S310
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"null")

    def api_with_token(self, method: str, path: str, token: str) -> tuple[int, object]:
        request = urllib.request.Request(f"{self.backend_url}{path}", data=b"{}", method=method,  # noqa: S310
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(request, timeout=10) as r:  # noqa: S310 - loopback
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            return e.code, None

    def token(self) -> str:
        if self._token is None:
            status, answer = self.api("POST", "/v1/login", {"email": self.email, "password": self.password},
                                      auth=False)
            token = answer.get("token") if isinstance(answer, dict) else None
            if not isinstance(token, str) or not token:
                # Not a KeyError/TypeError from deep inside a request, and never a
                # None token that would go out as "Authorization: Bearer None".
                raise RuntimeError(f"demo login failed: HTTP {status}, {answer!r}")
            self._token = token
        return self._token

    def device_id(self) -> int | None:
        status, answer = self.api("GET", "/v1/devices")
        devices = answer.get("devices") if isinstance(answer, dict) else None
        return devices[0]["id"] if status == 200 and devices else None

    def reset_device(self, device_id: int) -> None:
        """Undo what a journey may have left behind. On an additive role, choosing the
        mode again does not turn custom rules off, so each rule is disabled the way the
        app's switch does it (PATCH .../rules/{id})."""
        status, answer = self.api("GET", f"/v1/devices/{device_id}/rules")
        rules = answer.get("rules", []) if status == 200 and isinstance(answer, dict) else []
        for rule in rules:
            if rule.get("enabled"):
                self.api("PATCH", f"/v1/devices/{device_id}/rules/{rule['id']}", {"enabled": False})
        self.api("POST", f"/v1/devices/{device_id}/preset", {"preset": "driver_safety"})
        self.api("POST", f"/v1/devices/{device_id}/protection", {"action": "resume"})

    def session(self) -> dict:
        # A fresh token per app launch: the app's -orynSignOut revokes the token it
        # held, so one shared token would be revoked by the next launch.
        status, answer = self.api("POST", "/v1/login", {"email": self.email, "password": self.password}, auth=False)
        token = answer.get("token") if isinstance(answer, dict) else None
        if not token:
            # Said, not a crashed request: the test then launched the app with an
            # empty session and failed far from the cause.
            raise ValueError(f"demo login failed ({status}): {answer}")
        return {"token": token, "email": self.email}

    def state(self) -> dict:
        try:
            device_id = self.device_id()
        except OSError:  # the backend was stopped (POST /backend/stop)
            device_id = None
        events = 0
        if device_id is not None:
            # The backend's largest page: a count capped at 50 stopped growing, and a
            # journey waiting for "more events than before" then waited in vain.
            status, answer = self.api("GET", f"/v1/devices/{device_id}/events?limit=1000")
            events = len(answer.get("events", [])) if status == 200 and isinstance(answer, dict) else 0
        return {"mode": self.mode, "fault_path": self.fault_path, "scenario": self.scenario,
                "backend_running": bool(self.backend and self.backend.poll() is None),
                "backend_id": self.backend_id, "backend_ids": [BACKEND_A_ID, BACKEND_B_ID],
                "backend_b_running": bool(self.backend_b and self.backend_b.poll() is None),
                "backend_b_id": BACKEND_B_ID, "backend_b_url": self.backend_b_url,
                "backend_b_mdns": self.backend_b_mdns,
                "ble_running": bool(self.ble and self.ble.poll() is None), "ble_port": self.ble_port,
                "local_port": self.local_port, "device_reported": self.device_reported(),
                "local_dashboard": self.local_dashboard,
                "device_running": bool(self.device and self.device.poll() is None),
                "claim_code": self.factory()["devices"][0]["claim_code"],
                "email": self.email, "password": self.password, "device_id": device_id, "events": events,
                "generation": self.generation, "health_frozen": self.health_frozen}


def _terminate(process: subprocess.Popen | None) -> None:
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(10)


class AppPort:
    """The address the app talks to. "down" closes the listening socket, so the app
    sees what a stopped server looks like (connection refused), not a 5xx."""

    def __init__(self, port: int, stack: Stack) -> None:
        self.port, self.stack = port, stack
        self.server: ThreadingHTTPServer | None = None
        self.lock = threading.Lock()

    def up(self) -> None:
        with self.lock:
            if self.server is None:
                self.server = ThreadingHTTPServer(("127.0.0.1", self.port), proxy_handler(self.stack))
                self.server.daemon_threads = True
                threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def down(self) -> None:
        with self.lock:
            if self.server is not None:
                self.server.shutdown()
                self.server.server_close()
                self.server = None


def proxy_handler(stack: Stack):
    class Proxy(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # quiet; the backend logs requests
            pass

        def _forward(self) -> None:
            if stack.mode == "down":
                # Closing the listening socket refuses NEW connections; a kept-alive
                # one would still be served. Drop it unanswered, as a dead server would.
                self.close_connection = True
                with contextlib.suppress(OSError):
                    self.connection.shutdown(socket.SHUT_RDWR)
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            faulted = self.path.startswith(stack.fault_path) and not self.path.startswith("/v1/health")
            is_devices = self.command == "GET" and urlparse(self.path).path == "/v1/devices"
            if faulted and stack.mode in ("garbage", "html", "empty", "error500", "gateway"):
                self._send(*{
                    "garbage": (200, GARBAGE, "application/json"),
                    "html": (200, PORTAL, "text/html"),
                    "empty": (200, b"", "application/json"),
                    "error500": (500, b'{"detail": "database is locked"}', "application/json"),
                    "gateway": (502, GATEWAY, "text/html"),
                }[stack.mode])
                return
            if faulted and stack.mode == "freeze" and is_devices and stack.last_devices is not None:
                self._send(200, stack.last_devices, "application/json")
                return
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in HOP_HEADERS and k.lower() != CONTROLLER_CLIENT_HEADER.lower()}
            request = urllib.request.Request(f"{stack.backend_url}{self.path}", data=body,  # noqa: S310
                                             method=self.command, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=30) as r:  # noqa: S310
                    payload = r.read()
                    if is_devices and r.status == 200:
                        stack.last_devices = payload
                    self._send(r.status, payload, r.headers.get("Content-Type"), r.headers.items())
            except urllib.error.HTTPError as e:
                self._send(e.code, e.read(), e.headers.get("Content-Type"), e.headers.items())
            except OSError:
                self._send(502, b'{"detail": "backend unreachable"}', "application/json")

        def _send(self, status: int, payload: bytes, ctype: str | None, extra=()) -> None:
            # Every app request and its answer, for telling "the app never sent it"
            # from "the backend or device dropped it" when a tap seems to do nothing,
            # and WHICH backend answered (its id; for /v1/health, the id in the reply).
            path = urlparse(self.path).path
            answered = None
            if path == "/v1/health":
                try:
                    answered = json.loads(payload or b"{}").get("id")
                except (ValueError, AttributeError):
                    answered = None
            entry = stack.record_request(self.command, path, status, answered)
            with open(stack.work / "proxy.log", "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} #{entry['seq']} {self.command} {path} -> {status} "
                        f"[{stack.mode}] backend={entry['backend_id']}\n")
            self.send_response(status)
            for k, v in extra:
                if k.lower() not in HOP_HEADERS and k.lower() != "content-type":
                    self.send_header(k, v)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _forward  # noqa: N815

    return Proxy


#: The app's bundle id and its DEBUG alert-decision journal, relative to its
#: Simulator data container (AlertDecisionJournal.url).
APP_BUNDLE_ID = "com.sensordyme.app"
APP_ALERT_JOURNAL = "Library/Caches/alert-decisions.jsonl"


def app_alert_journal(simulator: str) -> Path:
    """The app's alert-decision journal in the Simulator (ValueError if the app is not installed)."""
    found = subprocess.run(["xcrun", "simctl", "get_app_container", simulator, APP_BUNDLE_ID, "data"],
                           capture_output=True, text=True, timeout=30, check=False)
    if found.returncode != 0 or not found.stdout.strip():
        raise ValueError(f"the app's data container was not found: {found.stderr.strip()[:200]}")
    return Path(found.stdout.strip()) / APP_ALERT_JOURNAL


def control_handler(stack: Stack, app_port: AppPort, stop: threading.Event, simulator: str = "booted"):
    scenario_lock = threading.Lock()

    class Control(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args) -> None:
            with open(stack.work / "control.log", "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {fmt % args}\n")

        def _reply(self, status: int, payload: object) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            # One request per connection: a reused idle connection that this
            # server had already closed reached the test as -1005.
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/state":
                with scenario_lock:
                    answer = stack.state()
                self._reply(200, answer)
            elif path == "/session":
                try:
                    with scenario_lock:
                        answer = stack.session()
                    self._reply(200, answer)
                except ValueError as e:
                    self._reply(503, {"error": str(e)})
            elif path == "/device/local":
                # M12: what the device itself reports (its local API, with its token).
                try:
                    status, state = stack.local_api("/api/state")
                    _, clients = stack.local_api("/api/local/clients")
                    # M13.1: the mode the device itself reports running.
                    _, presets = stack.local_api("/api/presets")
                except (OSError, ValueError) as e:
                    self._reply(503, {"error": str(e)})
                    return
                policy = state.get("policy", {}) if isinstance(state, dict) else {}
                self._reply(200, {"status": status, "protection": policy.get("protection"),
                                  "clients": len((clients or {}).get("clients", [])) if isinstance(clients, dict)
                                  else 0,
                                  "preset": presets.get("active") if isinstance(presets, dict) else None})
            elif path == "/ble/label":
                try:
                    self._reply(200, stack.ble_label())
                except (OSError, ValueError) as e:
                    self._reply(503, {"error": str(e)})
            elif path == "/proxy/requests":
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                since = int(q.get("since", "0") or 0)
                with stack.requests_lock:
                    rows = [r for r in stack.requests if r["seq"] > since]
                    last = len(stack.requests)
                self._reply(200, {"requests": rows, "next": last})
            elif path == "/app/alert-decisions":
                try:
                    journal = app_alert_journal(simulator)
                    lines = journal.read_text().splitlines() if journal.exists() else []
                except (OSError, ValueError, subprocess.SubprocessError) as e:
                    self._reply(503, {"error": str(e)})
                    return
                self._reply(200, {"decisions": [json.loads(line) for line in lines if line.strip()]})
            else:
                self._reply(404, {"error": "unknown"})

        def do_POST(self) -> None:
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                # One scenario change at a time: a request arriving while /fresh
                # is replacing the backend would act on half a world.
                with scenario_lock:
                    answer = self._act(url.path, q)
                self._reply(200, answer)
            except (ValueError, KeyError, RuntimeError) as e:
                self._reply(400, {"error": str(e)})

        def _act(self, path: str, q: dict[str, str]) -> object:
            if path == "/fresh":
                stack.mode = "pass"
                stack.fault_path = "/v1/"
                app_port.up()
                return stack.fresh(claimed=q.get("claimed", "1") != "0", tag=q.get("tag", ""),
                                   dashboard=q.get("dashboard") == "1", scenario=q.get("scenario", "attentive"),
                                   ble=q.get("ble") == "1")
            if path == "/app/alert-decisions/clear":
                app_alert_journal(simulator).unlink(missing_ok=True)
                return {"cleared": True}
            if path == "/backend/stop":
                # M12: the MacBook backend OFF. The process is stopped (the device
                # loses it too) and the app's address stops listening. Only /fresh
                # brings a backend back.
                stack.stop_backend()
                app_port.down()
                stack.mode = "down"
                return {"backend_running": False}
            if path == "/backend/restart":
                stack.restart_backend(rotate_secret=q.get("rotate_secret") == "1")
                if stack.mode == "down":
                    stack.mode = "pass"
                app_port.up()
                return stack.state()
            if path == "/backend-b/start":
                stack.start_backend_b(mdns=q.get("mdns") == "1")
                return stack.state()
            if path == "/backend-b/stop":
                stack.stop_backend_b()
                return stack.state()
            if path == "/ble/start":
                stack.start_ble()
                return stack.state()
            if path == "/ble/stop":
                stack.stop_ble()
                return stack.state()
            if path == "/session/revoke":
                # Scenario 15: the session the app holds is revoked on the backend
                # (POST /v1/logout with that token), as an expiry or a sign-out
                # elsewhere would. The token comes from GET /session (loopback only).
                token = q.get("token", "")
                if not token:
                    raise ValueError("token is required")
                status, _ = stack.api_with_token("POST", "/v1/logout", token)
                return {"revoked": status == 200, "status": status}
            if path == "/device/ip-change":
                stack.change_device_address()
                return stack.state()
            if path == "/mode":
                if q.get("m") not in MODES:
                    raise ValueError(f"m must be one of {', '.join(MODES)}")
                stack.mode = q["m"]
                stack.fault_path = q.get("path", "/v1/")
                app_port.down() if stack.mode == "down" else app_port.up()
            elif path == "/device/stop":
                stack.stop_device()
            elif path == "/device/start":
                stack.start_device(q.get("scenario", "attentive"))
            elif path == "/claim":
                code = stack.factory()["devices"][0]["claim_code"]
                return dict(zip(("status", "answer"), stack.api("POST", "/v1/devices/claim", {"claim_code": code}),
                                strict=True))
            elif path == "/health":
                if q.get("freeze") not in ("0", "1"):
                    raise ValueError("freeze must be 1 or 0")
                stack.set_health_frozen(q["freeze"] == "1")
            elif path == "/protection":
                action = q.get("action")
                if action not in ("stop", "resume") or stack.device_id() is None:
                    raise ValueError("action must be stop or resume, on a claimed device")
                body = {"action": action, **({"confirm": True} if action == "stop" else {})}
                status, answer = stack.api("POST", f"/v1/devices/{stack.device_id()}/protection", body)
                return {"status": status, "answer": answer}
            elif path == "/reset":
                stack.mode = "pass"
                stack.fault_path = "/v1/"
                app_port.up()
                if not (stack.device and stack.device.poll() is None and stack.scenario == "attentive"):
                    stack.start_device("attentive")
                device_id = stack.device_id()
                if device_id is not None:
                    stack.reset_device(device_id)
            elif path == "/shutdown":
                stop.set()
            else:
                raise KeyError(f"unknown action {path}")
            return stack.state()

    return Control


#: Runs sim.virtual_device with `dashboard.local_camera_while_stopped: false`
#: (render option; see the module docstring).
_NO_LOCAL_CAMERA_WHILE_STOPPED = """
import sys
import sim.device as device
import sim.virtual_device as virtual_device

_config = device.VirtualDevice.config

def config(self):
    data = _config(self)
    data["dashboard"] = {**data.get("dashboard", {}), "local_camera_while_stopped": False}
    return data

device.VirtualDevice.config = config
sys.exit(virtual_device.main(sys.argv[1:]))
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--app-port", type=int, default=8787)
    parser.add_argument("--backend-port", type=int, default=8797)
    parser.add_argument("--control-port", type=int, default=8790)
    parser.add_argument("--python", default=sys.executable, help="interpreter with the device + backend requirements")
    parser.add_argument("--claimed", action="store_true", help="claim the device for the demo account at start")
    parser.add_argument("--device-dashboard-port", type=int, default=None,
                        help="serve the virtual device's own feed on this port (renders; default: none)")
    parser.add_argument("--backend-b-port", type=int, default=BACKEND_B_PORT,
                        help="the second backend (POST /backend-b/start)")
    parser.add_argument("--ble-port", type=int, default=BLE_PORT,
                        help="the virtual Bluetooth peripheral (POST /fresh?ble=1)")
    parser.add_argument("--local-alt-port", type=int, default=LOCAL_ALT_PORT,
                        help="the device's local API after POST /device/ip-change")
    parser.add_argument("--simulator", default="booted",
                        help="the Simulator the app runs in (for GET /app/alert-decisions; default: booted)")
    parser.add_argument("--no-local-camera-while-stopped", action="store_true",
                        help="dashboard.local_camera_while_stopped: false on the virtual device (renders)")
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)

    stack = Stack(args.work, args.backend_port, args.python, dashboard_port=args.device_dashboard_port,
                  local_camera_while_stopped=not args.no_local_camera_while_stopped,
                  backend_b_port=args.backend_b_port, ble_port=args.ble_port, local_alt_port=args.local_alt_port)
    stop = threading.Event()
    app_port = AppPort(args.app_port, stack)
    control = ThreadingHTTPServer(("127.0.0.1", args.control_port), control_handler(stack, app_port, stop, args.simulator))
    control.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    serving = False
    try:
        stack.start_backend()
        stack.start_device("attentive")
        if args.claimed:
            stack.api("POST", "/v1/devices/claim", {"claim_code": stack.factory()["devices"][0]["claim_code"]})
        app_port.up()
        threading.Thread(target=control.serve_forever, daemon=True).start()
        serving = True
        print(f"uitest_control: app proxy :{args.app_port} -> backend :{args.backend_port}; "
              f"control :{args.control_port}", flush=True)
        stop.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if serving:
            control.shutdown()
        app_port.down()
        stack.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
