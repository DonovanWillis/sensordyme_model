"""Customer journey: pairing -> backend binding -> claim, against REAL backends.

Tier (a) of docs/E2E_PAIRING_MATRIX.md. Nothing about the backend is mocked:

  * two real backends (cloud/app.py via `python -m sim.backend`, uvicorn, each on
    its own ephemeral loopback port, its own throwaway database and JWT secret,
    and a FIXED, distinct backend id written before it starts), with the SAME
    account email and password on both -- the dangerous case for "which
    backend": a token from A must mean nothing to B;
  * the device's real Bluetooth provisioning and proof-of-possession code
    (`python -m sim.ble_peripheral`, simulated radio over loopback TCP), which
    starts the virtual device runtime (`sim.virtual_device`, the real
    services/runtime.py with a SIMULATED camera) against backend A once it has
    joined Wi-Fi;
  * the phone side is sim/ble_central.py (the same wire protocol the app's DEBUG
    simulated transport speaks) plus plain HTTP to the backends, as the app does.

Contract steps that are not implemented yet (docs/PAIRING_BACKEND_BINDING.md
§3-§5: the device's backend binding file, the BLE `backend?`/`attest` requests,
/v1/claims/*) are detected by what the code under test offers and reported as
XFAIL with the reason -- never skipped silently, and a hard assertion as soon as
the feature exists. Scenario numbers (S1..S25) are the matrix rows.

Slow on purpose (real processes, a device that boots in ~10-20 s): ~3-4 min.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from services import ble_pop as pop
from services.ble_gatt import CHAR_AUTH_UUID, CHAR_DEVICE_INFO_UUID, CHAR_STATUS_UUID
from sim.ble_central import Central, LinkError, PopClient

REPO = Path(__file__).resolve().parent.parent
BACKEND_A_ID = "bk_7e57a0000001"  # the same fixed ids as scripts/sim/uitest_control.py
BACKEND_B_ID = "bk_7e57b0000002"
EMAIL = "qa-pairing@sensordyme.local"
PASSWORD = "qa-pairing-throwaway"
OTHER_EMAIL = "qa-other@sensordyme.local"
LAB_SSID, LAB_PSK = "SensorDyme Lab", "correct-horse-battery"  # sim.ble_peripheral DEFAULT_NETWORKS

#: Opt-in, like the browser tier (tests/e2e): real processes, ~4 min, so not part
#: of the unit run. SD_E2E_PAIRING=1 runs it; SD_E2E_KEEP=1 keeps its logs.
pytestmark = [
    pytest.mark.timeout(300),
    pytest.mark.skipif(os.environ.get("SD_E2E_PAIRING") != "1",
                       reason="real-backend pairing tier (docs/E2E_PAIRING_MATRIX.md): run with SD_E2E_PAIRING=1"),
]


# ----------------------------------------------------------------------------- processes
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env() -> dict:
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO), SENSORDYME_MDNS="0",
               QT_QPA_PLATFORM="offscreen", SDL_AUDIODRIVER="dummy", MPLBACKEND="Agg",
               # Each test client sends its own value, so the backend's per-address
               # login/claim limiters (keyed on 127.0.0.1) do not throttle the suite.
               SENSORDYME_CLIENT_IP_HEADER="X-QA-Client")
    return env


def _stop(process: Optional[subprocess.Popen]) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(10)


def _wait(check, timeout_s: float, what: str, interval_s: float = 0.3):
    deadline = time.monotonic() + timeout_s
    last: Optional[BaseException] = None
    while time.monotonic() < deadline:
        try:
            value = check()
            if value:
                return value
        except Exception as exc:  # noqa: BLE001 - retried until the deadline
            last = exc
        time.sleep(interval_s)
    raise AssertionError(f"timed out after {timeout_s:.0f}s waiting for {what}" + (f" ({last})" if last else ""))


_calls = 0


def http(method: str, url: str, body: Optional[dict] = None, token: Optional[str] = None,
         timeout: float = 10.0) -> tuple[int, object]:
    """One request as the app makes it; (status, parsed JSON or None)."""
    global _calls
    _calls += 1
    headers = {"Content-Type": "application/json", "X-QA-Client": f"qa-{_calls}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else (b"{}" if method == "POST" else None)
    request = urllib.request.Request(url, data=data, method=method, headers=headers)  # noqa: S310 - loopback
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:  # noqa: S310
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, (json.loads(raw) if raw else None)
        except ValueError:
            return e.code, None


class Backend:
    """A real backend process on a free port, with a fixed backend id."""

    def __init__(self, root: Path, name: str, backend_id: str) -> None:
        self.name, self.backend_id = name, backend_id
        self.data = root / name
        self.log = root / f"{name}.log"
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.process: Optional[subprocess.Popen] = None

    @property
    def factory(self) -> dict:
        return json.loads((self.data / "factory.json").read_text())

    def start(self) -> "Backend":
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / ".backend_id").write_text(self.backend_id + "\n")
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(  # noqa: S603 - our own module, fixed argv
                [sys.executable, "-m", "sim.backend", "--port", str(self.port), "--data-dir", str(self.data),
                 "--email", EMAIL, "--password", PASSWORD, "--devices", "3"],
                cwd=REPO, env=_env(), stdout=log, stderr=subprocess.STDOUT)
        _wait(lambda: self._alive() and self.health()[0] == 200, 60, f"backend {self.name} /v1/health")
        return self

    def _alive(self) -> bool:
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError(f"backend {self.name} exited; {self.log.read_text(errors='replace')[-2000:]}")
        return True

    def stop(self) -> None:
        _stop(self.process)
        self.process = None

    def health(self) -> tuple[int, object]:
        return http("GET", f"{self.url}/v1/health", timeout=2)

    def login(self, email: str = EMAIL) -> str:
        status, answer = http("POST", f"{self.url}/v1/login", {"email": email, "password": PASSWORD})
        assert status == 200 and isinstance(answer, dict), (status, answer)
        return answer["token"]

    def devices(self, token: str) -> list[dict]:
        status, answer = http("GET", f"{self.url}/v1/devices", token=token)
        assert status == 200, (status, answer)
        return answer["devices"]

    def db_row(self, hardware_id: str) -> Optional[dict]:
        """The device row as the backend stores it (read-only), for a device not yet claimed."""
        conn = sqlite3.connect(f"file:{self.data / 'sensordyme.db'}?mode=ro", uri=True, timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute("SELECT * FROM devices WHERE hardware_id = ?", (hardware_id,)).fetchone()
        finally:
            conn.close()
        return dict(row) if row else None


class Peripheral:
    """The unpaired device in its box: sim.ble_peripheral, which powers the device
    runtime on (against `backend`) once Wi-Fi is joined."""

    def __init__(self, root: Path, backend: Backend, index: int = 0, auth: str = "pop") -> None:
        self.state = root / f"device{index}"
        self.state.mkdir(parents=True, exist_ok=True)
        self.log = root / f"ble{index}.log"
        self.backend, self.index, self.auth = backend, index, auth
        self.process: Optional[subprocess.Popen] = None
        self.port = 0
        # sim.ble_peripheral reads the FIRST factory device; give each peripheral its own.
        entry = backend.factory["devices"][index]
        self.factory_file = root / f"factory{index}.json"
        self.factory_file.write_text(json.dumps({"devices": [entry]}))
        self.claim_code, self.device_key = entry["claim_code"], entry["device_key"]

    def start(self) -> "Peripheral":
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(  # noqa: S603 - our own module, fixed argv
                [sys.executable, "-m", "sim.ble_peripheral", "--port", "0", "--state-dir", str(self.state),
                 "--factory", str(self.factory_file), "--start-device", "--backend", self.backend.url,
                 "--auth", self.auth, "--join-delay", "0.5"],
                cwd=REPO, env=_env(), stdout=log, stderr=subprocess.STDOUT)

        def ready() -> int:
            if self.process.poll() is not None:
                raise RuntimeError(f"peripheral exited: {self.log.read_text(errors='replace')[-2000:]}")
            for line in self.log.read_text(errors="replace").splitlines():
                if line.startswith("SIMBLE READY port="):
                    return int(line.split("port=")[1].split()[0])
            return 0

        self.port = _wait(ready, 30, "the Bluetooth peripheral")
        return self

    def stop(self) -> None:
        _stop(self.process)  # its SIGTERM handler also stops the runtime it started
        self.process = None

    @property
    def device_id(self) -> str:
        return json.loads((self.state / "identity.json").read_text())["hardware_id"]

    @property
    def setup_code(self) -> str:
        return pop.load_setup_code(str(self.state / "ble_setup_code"))

    def central(self) -> Central:
        central = Central("127.0.0.1", self.port, timeout_s=15)
        central.scan()
        central.connect()
        central.subscribe(CHAR_AUTH_UUID)
        central.subscribe(CHAR_STATUS_UUID)
        return central


def bind_request(client: PopClient, request: dict) -> dict:
    """docs/PAIRING_BACKEND_BINDING.md §4 over the proven session. XFAIL while the
    device does not offer it (no sealed bind messages in services/ble_pop.py)."""
    if not hasattr(pop, "seal_bind_request"):
        pytest.xfail("NOT IMPLEMENTED (contract §4): the device has no BLE backend?/attest "
                     "(services/ble_pop.py: no seal_bind_request)")
    client.bind_n = getattr(client, "bind_n", 0) + 1
    iv = os.urandom(12)
    sealed = pop.seal_bind_request(client.keys, {"n": client.bind_n, **request}, iv)
    reply = client.exchange({"op": "bind", "iv": pop.b64e(iv), "ct": pop.b64e(sealed)})
    if reply.get("op") != "bound":
        return reply
    opened = pop.open_bind_response(client.keys, base64.b64decode(reply["iv"]), base64.b64decode(reply["ct"]))
    assert opened is not None, "the device's sealed answer authenticates"
    assert opened.get("n") == client.bind_n, "the answer is to THIS request"
    return opened


def claims_implemented(backend: Backend, token: str) -> dict:
    status, answer = http("POST", f"{backend.url}/v1/claims/challenge", token=token)
    if status in (404, 405):
        pytest.xfail("NOT IMPLEMENTED (contract §5): the backend has no POST /v1/claims/challenge")
    assert status == 200 and isinstance(answer, dict), (status, answer)
    return answer


def contract_tag(device_key: str, device_id: str, challenge: str) -> tuple[str, str]:
    """(kid, tag) by the contract's formula (§4.2), from the device key the factory
    flashed: what a genuine device computes. Used where the device's own attest
    is not reachable (a device id the test chooses, a forged tag)."""
    try:
        from core.command_auth import DeviceKey, claim_tag
    except ImportError:
        pytest.xfail("NOT IMPLEMENTED (contract §4.2): core.command_auth has no claim_tag")
    key = DeviceKey(device_key)
    return key.kid, claim_tag(key, device_id, challenge)


# ----------------------------------------------------------------------------- the world
@pytest.fixture(scope="module")
def world():
    root = Path(tempfile.mkdtemp(prefix="sd-e2e-pairing-"))
    a = Backend(root, "backend_a", BACKEND_A_ID).start()
    b = Backend(root, "backend_b", BACKEND_B_ID).start()
    device = Peripheral(root, a, index=0).start()
    state = {"root": root, "a": a, "b": b, "device": device}
    try:
        yield state
    finally:
        device.stop()
        for extra in state.get("extra", []):
            with contextlib.suppress(Exception):
                extra.stop()
        a.stop()
        b.stop()
        if os.environ.get("SD_E2E_KEEP") != "1":
            shutil.rmtree(root, ignore_errors=True)


# ----------------------------------------------------------------------------- S1, S7(backend side), S9
def test_s1_fresh_account_has_no_device(world):
    token = world["a"].login()
    assert world["a"].devices(token) == [], "a fresh account starts with no device"


def test_s9_s20_backends_have_distinct_ids_and_a_session_is_per_backend(world):
    a, b = world["a"], world["b"]
    sa, ha = a.health()
    sb, hb = b.health()
    assert sa == sb == 200
    assert ha["service"] == hb["service"] == "sensordyme-cloud"
    assert (ha["id"], hb["id"]) == (BACKEND_A_ID, BACKEND_B_ID), "each backend says which one it is"
    token_a = a.login()
    assert http("GET", f"{a.url}/v1/devices", token=token_a)[0] == 200, "the session works where it was made"
    # Same email and password on B: A's token is still a stranger there (S20).
    status, _ = http("GET", f"{b.url}/v1/devices", token=token_a)
    assert status == 401, "another backend refuses a token it did not issue"


# ----------------------------------------------------------------------------- S2-S6, S19 (code), S24
def test_s2_s3_discover_and_select_the_unpaired_device(world):
    device: Peripheral = world["device"]
    central = Central("127.0.0.1", device.port, timeout_s=15)
    try:
        adv = central.scan()
        assert adv["advertising"] is True
        assert adv["id"], "the advertisement carries an identifier"
        central.connect()
        info = central.read_json(CHAR_DEVICE_INFO_UUID)
        assert info.get("device_id", info.get("id")) == device.device_id, "the selected device says which it is"
        # S25: nothing on the air before proof names a backend secret.
        text = json.dumps(info)
        assert device.device_key not in text and device.claim_code not in text
    finally:
        central.close()


def test_s19_wrong_setup_code_is_refused_and_nothing_is_sent(world):
    device: Peripheral = world["device"]
    central = device.central()
    try:
        reply = PopClient(central, "ZZZZ-ZZZZ-ZZZZ", device.device_id).prove()
        assert reply.get("op") == "error", f"a wrong code is refused: {reply}"
    finally:
        central.close()


@pytest.mark.xfail(not hasattr(pop.PopAuthenticator, "disconnected"), strict=True, reason=(
    "KNOWN DEFECT D2 (docs/E2E_PAIRING_MATRIX.md): after a proof, a dropped Bluetooth link leaves the "
    "device in PROVEN; every new hello is refused 'busy: setup is proven' until proven_ttl_s (120 s) "
    "expires -- services/ble_pop.py has no link-loss reset"))
def test_s24_interrupted_pairing_then_retry(world):
    """Proven, then the link drops before Wi-Fi is sent (app killed, phone out
    of range); the customer tries again straight away and pairs."""
    a: Backend = world["a"]
    device = Peripheral(world["root"], a, index=1).start()
    world.setdefault("extra", []).append(device)
    central = device.central()
    assert PopClient(central, device.setup_code, device.device_id).prove().get("op") == "proven"
    central.disconnect()  # the phone walked away / the app was killed
    central.close()
    retry = device.central()
    try:
        client = PopClient(retry, device.setup_code, device.device_id)
        reply = client.prove()
        assert reply.get("op") == "proven", f"the retry proves again: {reply}"
    finally:
        retry.close()


def test_s4_s5_s6_pair_send_wifi_and_device_reports_to_its_backend(world):
    device: Peripheral = world["device"]
    a: Backend = world["a"]
    central = device.central()
    try:
        client = PopClient(central, device.setup_code, device.device_id)
        assert client.prove().get("op") == "proven", "S4: mutual proof of the setup code"
        world["pop"] = client  # kept for the bind requests below (same proven session)
        world["central"] = central
        assert client.send_credentials(LAB_SSID, LAB_PSK).get("op") == "accepted", "S5: Wi-Fi accepted"
        status = central.wait_status(lambda s: s.get("state") == "online", 30)
        assert status["ssid"] == LAB_SSID, "S6: joined the network it was given"
    except BaseException:
        central.close()
        raise
    # S6: the device runtime starts and reports to backend A with its own key.
    row = _wait(lambda: (r := a.db_row(device.device_id)) and r.get("last_seen") and r, 120,
                "the device to report to backend A")
    assert row["owner_id"] is None, "reporting does not put it on anyone's account"
    assert world["b"].db_row(device.device_id) is None, "backend B never heard of it"


# ----------------------------------------------------------------------------- S7 (device side)
def test_s7_device_records_which_backend_it_reports_to(world):
    """Contract §3: after an authenticated exchange the device records its
    backend's id in data/backend_binding.json (0600)."""
    device: Peripheral = world["device"]
    sources = "".join(p.read_text(errors="ignore") for p in (REPO / "services").glob("*.py")) + \
        "".join(p.read_text(errors="ignore") for p in (REPO / "core").glob("*.py"))
    if "backend_binding" not in sources:
        pytest.xfail("NOT IMPLEMENTED (contract §3): the device does not record data/backend_binding.json")
    found = _wait(lambda: next(iter(device.state.rglob("backend_binding.json")), None), 60,
                  "the device's backend binding file")
    binding = json.loads(found.read_text())
    assert binding["v"] == 1 and binding["id"] == BACKEND_A_ID and binding["url"] == world["a"].url
    assert found.stat().st_mode & 0o077 == 0, "0600"


def test_s7_device_tells_the_phone_its_backend_over_ble(world):
    """Contract §4.1: `backend?` inside the proven session names backend A, by id."""
    client = world.get("pop")
    if client is None:
        pytest.fail("the pairing test did not leave a proven session")
    answer = bind_request(client, {"t": "backend?"})
    assert answer.get("t") == "backend", answer
    assert answer["device_id"] == world["device"].device_id
    assert answer["url"] == world["a"].url, "the device's own backend, not one the phone found"
    # The id may be null until the device has had an authenticated exchange (§4.1).
    if answer.get("backend_id") is not None:
        assert answer["backend_id"] == BACKEND_A_ID
    status, health = http("GET", f"{answer['url']}/v1/health")
    assert status == 200 and health["id"] == BACKEND_A_ID, "the phone verifies the id at that URL"


# ----------------------------------------------------------------------------- S8, S10, S11, S23, S25
def test_s8_s25_automatic_claim_with_device_attestation(world):
    """Contract §4.2 + §5: challenge -> BLE attest -> /v1/claims/attested. No
    claim code, no backend token or URL typed: the device vouches."""
    a: Backend = world["a"]
    token = a.login()
    challenge = claims_implemented(a, token)["challenge"]
    client = world.get("pop")
    if client is None:
        pytest.fail("the pairing test did not leave a proven session")
    attestation = bind_request(client, {"t": "attest", "challenge": challenge})
    assert attestation.get("t") == "attestation", attestation
    body = {k: attestation[k] for k in ("device_id", "kid", "challenge", "tag")}
    status, answer = http("POST", f"{a.url}/v1/claims/attested", body, token=token)
    assert status == 200 and answer.get("claimed") is True, (status, answer)
    world["claimed_by_attest"] = True
    # S23: the same device, the same account, again -> idempotent.
    again = claims_implemented(a, token)["challenge"]
    attestation = bind_request(client, {"t": "attest", "challenge": again})
    body = {k: attestation[k] for k in ("device_id", "kid", "challenge", "tag")}
    status, answer = http("POST", f"{a.url}/v1/claims/attested", body, token=token)
    assert status == 200 and answer.get("already_owned") is True, (status, answer)
    # The challenge is single use: replaying the same body is refused.
    status, answer = http("POST", f"{a.url}/v1/claims/attested", body, token=token)
    assert status == 400, ("challenge_invalid", status, answer)


def test_s10_s11_s23_claimed_device_is_the_right_one_with_status(world):
    """The device is on the account (by attestation if available, else by the
    printed claim code -- today's path), it is THIS device, online, with status;
    claiming again with the code is idempotent (S23)."""
    a: Backend = world["a"]
    device: Peripheral = world["device"]
    token = a.login()
    if not world.get("claimed_by_attest"):
        status, answer = http("POST", f"{a.url}/v1/devices/claim", {"claim_code": device.claim_code}, token=token)
        assert status == 200, (status, answer)
    status, answer = http("POST", f"{a.url}/v1/devices/claim", {"claim_code": device.claim_code}, token=token)
    assert status == 200, f"S23: the owner claiming again is not an error: {status} {answer}"
    rows = a.devices(token)
    assert len(rows) == 1, rows
    row = rows[0]
    assert row.get("hardware_id") == device.device_id, "S10: the device on the account is the one paired"
    _wait(lambda: a.devices(token)[0].get("online"), 60, "the device online")
    row = _wait(lambda: (r := a.devices(token)[0]).get("status") and r, 60, "the device's status")
    assert row["status"].get("monitoring_state"), f"S11: status reported: {row['status']}"
    world["device_row_id"] = row["id"]
    assert world["b"].devices(world["b"].login()) == [], "S20: B's account with the same email has no device"


def test_s8_attested_claim_refusals(world):
    """§5 refusals: forged tag 403, unknown device 404, another owner 409."""
    a: Backend = world["a"]
    device: Peripheral = world["device"]
    token = a.login()
    challenge = claims_implemented(a, token)["challenge"]
    kid, tag = contract_tag(device.device_key, device.device_id, challenge)
    forged = ("0" if tag[0] != "0" else "1") + tag[1:]
    status, answer = http("POST", f"{a.url}/v1/claims/attested",
                          {"device_id": device.device_id, "kid": kid, "challenge": challenge, "tag": forged},
                          token=token)
    assert status == 403, ("attestation_invalid", status, answer)
    challenge = claims_implemented(a, token)["challenge"]
    status, answer = http("POST", f"{a.url}/v1/claims/attested",
                          {"device_id": "SD-SIM-00000000", "kid": kid, "challenge": challenge, "tag": tag},
                          token=token)
    assert status == 404, ("device_unknown", status, answer)
    # Another account, a genuine attestation for a device already owned -> 409.
    http("POST", f"{a.url}/v1/signup", {"email": OTHER_EMAIL, "password": PASSWORD})
    other = a.login(OTHER_EMAIL)
    challenge = claims_implemented(a, other)["challenge"]
    kid, tag = contract_tag(device.device_key, device.device_id, challenge)
    status, answer = http("POST", f"{a.url}/v1/claims/attested",
                          {"device_id": device.device_id, "kid": kid, "challenge": challenge, "tag": tag},
                          token=other)
    assert status == 409 and "owned_elsewhere" in json.dumps(answer), (status, answer)
    assert device.device_key not in json.dumps(answer) and EMAIL not in json.dumps(answer), "no detail about who"


# ----------------------------------------------------------------------------- S12, S20
def test_s12_s20_events_come_from_the_devices_backend_only(world):
    a, b = world["a"], world["b"]
    token = a.login()
    device_id = world.get("device_row_id") or a.devices(token)[0]["id"]
    status, answer = http("GET", f"{a.url}/v1/devices/{device_id}/events?limit=50", token=token)
    assert status == 200 and isinstance(answer.get("events"), list), (status, answer)
    # The same path at B, with B's own session for the same email: not this device.
    status, _ = http("GET", f"{b.url}/v1/devices/{device_id}/events?limit=50", token=b.login())
    assert status in (403, 404), f"B has no such device for this account: {status}"


# ----------------------------------------------------------------------------- S15
def test_s15_revoked_session_is_refused_and_a_new_one_works(world):
    a: Backend = world["a"]
    token = a.login()
    assert http("POST", f"{a.url}/v1/logout", token=token)[0] == 200
    assert http("GET", f"{a.url}/v1/devices", token=token)[0] == 401, "the revoked token is refused"
    assert http("GET", f"{a.url}/v1/devices", token=a.login())[0] == 200, "signing in again recovers"


# ----------------------------------------------------------------------------- S16, S21
def test_s16_s21_backend_unavailable_then_restarted_same_identity(world):
    a: Backend = world["a"]
    token = a.login()
    before = a.db_row(world["device"].device_id)["last_seen"]
    a.stop()
    # S21: unreachable is a connection failure, never an auth answer.
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(f"{a.url}/v1/health", timeout=2)  # noqa: S310 - loopback
    time.sleep(5)  # the device keeps running and retrying meanwhile
    a.start()  # S16: same data, same port
    assert a.health()[1]["id"] == BACKEND_A_ID, "the same backend came back"
    assert http("GET", f"{a.url}/v1/devices", token=token)[0] == 200, "a session survives a restart"
    _wait(lambda: a.db_row(world["device"].device_id)["last_seen"] > before + 5, 90,
          "the device to report to the restarted backend")


# ----------------------------------------------------------------------------- S17, S18
def test_s17_device_address_change_keeps_identity_and_account(world):
    """The device comes back from somewhere else on the network (here: its
    runtime restarts with its local API on another port). The backend keeps
    ONE row for it, on the same account, and it is online again."""
    a: Backend = world["a"]
    device: Peripheral = world["device"]
    token = a.login()
    row_id = world.get("device_row_id") or a.devices(token)[0]["id"]
    device.stop()  # also stops the runtime the peripheral started
    port = _free_port()
    log = (world["root"] / "device_moved.log").open("ab")
    moved = subprocess.Popen(  # noqa: S603 - our own module, fixed argv
        [sys.executable, "-m", "sim.virtual_device", "--backend", a.url, "--state-dir", str(device.state),
         "--dashboard-port", str(port), "--log-level", "warning"],
        cwd=REPO, env=_env(), stdout=log, stderr=subprocess.STDOUT)
    world.setdefault("extra", []).append(type("P", (), {"stop": lambda self: _stop(moved)})())
    world["moved"] = moved
    t0 = time.time()
    _wait(lambda: a.db_row(device.device_id)["last_seen"] > t0, 120, "the moved device to report")
    rows = a.devices(token)
    assert [r["id"] for r in rows] == [row_id], f"still one device, the same row: {rows}"
    assert rows[0].get("hardware_id") == device.device_id


def test_s18_wifi_drop_goes_offline_then_recovers(world):
    a: Backend = world["a"]
    token = a.login()
    moved = world.get("moved")
    if moved is None:
        pytest.fail("needs the device from the S17 test")
    _stop(moved)  # the device loses its network
    _wait(lambda: not a.devices(token)[0].get("online"), 90, "the backend to say offline")
    device: Peripheral = world["device"]
    log = (world["root"] / "device_back.log").open("ab")
    back = subprocess.Popen(  # noqa: S603 - our own module, fixed argv
        [sys.executable, "-m", "sim.virtual_device", "--backend", a.url, "--state-dir", str(device.state),
         "--no-dashboard", "--log-level", "warning"],
        cwd=REPO, env=_env(), stdout=log, stderr=subprocess.STDOUT)
    world["extra"].append(type("P", (), {"stop": lambda self: _stop(back)})())
    _wait(lambda: a.devices(token)[0].get("online"), 120, "online again")


# ----------------------------------------------------------------------------- S19 (device key)
def test_s19_unknown_device_key_is_refused_by_the_backend(world):
    a: Backend = world["a"]
    request = urllib.request.Request(  # noqa: S310 - loopback
        f"{a.url}/v1/ingest", data=json.dumps({"events": []}).encode(), method="POST",
        headers={"Content-Type": "application/json", "X-Device-Key": "dk_" + secrets.token_hex(24)})
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=5)  # noqa: S310
    assert refused.value.code in (401, 403), refused.value.code


def test_s25_legacy_device_gets_no_bind_messages(world):
    """§4: `auth: legacy` devices get neither message (they keep the typed code)."""
    if not hasattr(pop, "seal_bind_request"):
        pytest.xfail("NOT IMPLEMENTED (contract §4): no BLE bind messages on the device yet")
    a: Backend = world["a"]
    legacy = Peripheral(world["root"], a, index=2, auth="legacy").start()
    world["extra"].append(legacy) if "extra" in world else world.setdefault("extra", [legacy])
    central = Central("127.0.0.1", legacy.port, timeout_s=15)
    try:
        central.scan()
        central.connect()
        if CHAR_AUTH_UUID not in central.characteristics:
            return  # no proof-of-possession channel at all: nothing to send `bind` on
        central.subscribe(CHAR_AUTH_UUID)
        reply = PopClient(central, legacy.setup_code, legacy.device_id).exchange(
            {"op": "bind", "iv": pop.b64e(os.urandom(12)), "ct": pop.b64e(os.urandom(32))})
        assert reply.get("op") == "error", reply
    except LinkError:
        pass  # a legacy device may not even expose the auth characteristic's bind op
    finally:
        central.close()
