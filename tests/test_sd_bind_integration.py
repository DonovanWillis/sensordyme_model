"""sd-bind-v1 + sd-claim-v1 end to end against two REAL backends.

Two `uvicorn cloud.app:app` processes on free ephemeral ports, each with its own
temp database, secret and backend id (mDNS off). The real CloudUplink binds a
device to backend A over HTTP; the device's PopAuthenticator answers a phone
(Python, built from the protocol primitives) that proves the setup code, asks
`backend?`, checks A's /v1/health id, gets a challenge from A, obtains an
attestation over the PoP session and claims on A. The same attestation is
refused on B, and on A for a different account.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("uvicorn")
pytest.importorskip("requests")

import requests
from sd_bind_support import PhoneBind

from core import command_auth as a
from core.uplink import CloudUplink
from services import ble_pop as pop
from services.runtime import _backend_info

REPO = Path(__file__).resolve().parent.parent
KEY = "dk_" + "3c" * 24
HW = "SD-5E6F7A8B"
CODE = "ABCD-EFGH-JKMN"
#: Ports other tools on this machine use; never taken here.
_RESERVED = set(range(8787, 8800)) | {8899}


def _free_port() -> int:
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in _RESERVED:
            return port
    raise RuntimeError("no free port")


class Backend:
    def __init__(self, root: Path, backend_id: str) -> None:
        root.mkdir(parents=True)
        self.db = root / "sensordyme.db"
        (root / ".backend_id").write_text(backend_id + "\n")
        self.id, self.port = backend_id, _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("SENSORDYME_")}
        env.update({
            "SENSORDYME_DB": str(self.db), "SENSORDYME_JWT_SECRET_FILE": str(root / ".jwt_secret"),
            "SENSORDYME_BACKEND_ID_FILE": str(root / ".backend_id"), "SENSORDYME_MDNS": "0",
            "SENSORDYME_AI_PROVIDER": "unavailable", "SENSORDYME_DEVICE_AUTH": "permissive",
        })
        self.log = open(root / "server.log", "wb")  # noqa: SIM115 - closed in stop()
        self.proc = subprocess.Popen(  # noqa: S603 - this interpreter, fixed arguments
            [sys.executable, "-m", "uvicorn", "cloud.app:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"],
            cwd=str(REPO), env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 30
        while True:
            try:
                if requests.get(f"{self.url}/v1/health", timeout=1).json()["id"] == backend_id:
                    break
            except (requests.RequestException, ValueError, KeyError):
                pass
            if self.proc.poll() is not None or time.monotonic() > deadline:
                self.stop()
                raise RuntimeError(f"backend did not start: {(root / 'server.log').read_text()[-2000:]}")
            time.sleep(0.1)

    def add_device(self) -> int:
        with sqlite3.connect(self.db, timeout=10) as conn:
            cur = conn.execute("INSERT INTO devices (name, claim_code, device_key, created_at) VALUES (?, ?, ?, ?)",
                               ("Unit", "ZZ-" + self.id[-4:], KEY, time.time()))
            return cur.lastrowid

    def owner(self, device_id: int):
        with sqlite3.connect(self.db, timeout=10) as conn:
            return conn.execute("SELECT owner_id FROM devices WHERE id = ?", (device_id,)).fetchone()[0]

    def user(self, email: str) -> dict:
        r = requests.post(f"{self.url}/v1/signup", json={"email": email, "password": "password1"}, timeout=10)
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['token']}"}

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)
        self.log.close()


@pytest.fixture
def backends(tmp_path):
    started = []
    try:
        started.append(Backend(tmp_path / "a", "bk_aaaaaaaaaaaa"))
        started.append(Backend(tmp_path / "b", "bk_bbbbbbbbbbbb"))
        yield started
    finally:
        for backend in started:
            backend.stop()


def test_pairing_binds_to_the_devices_backend_and_claims_only_there(backends, tmp_path):
    backend_a, backend_b = backends
    device_a, device_b = backend_a.add_device(), backend_b.add_device()  # B knows the same device key too

    # The device reports to A: the real uplink, real HTTP, a nonce-bearing request.
    uplink = CloudUplink({"base_url": backend_a.url, "device_key": KEY, "poll_interval_s": 0,
                          "binding_path": str(tmp_path / "device" / "backend_binding.json")})
    uplink.set_health({"device_id": HW})
    uplink.sync_once()
    assert uplink.connected
    binding = json.loads((tmp_path / "device" / "backend_binding.json").read_text())
    assert binding["id"] == backend_a.id and binding["url"] == backend_a.url

    # The device's PoP half, wired the way services/runtime.py wires it.
    auth = pop.PopAuthenticator(device_id=HW, setup_code=CODE)
    auth.backend_info = lambda: _backend_info(uplink, backend_a.url)
    auth.cloud_key = lambda: KEY
    auth.start()

    # The phone proves the setup code...
    na = os.urandom(16)
    challenge_msg = json.loads(auth.handle(json.dumps({"op": "hello", "v": 1, "na": pop.b64e(na)}).encode())
                               .encode())
    keys = pop.session_keys(pop.derive_code_key(pop.normalize_setup_code(CODE), HW), HW, na,
                            pop._b64d(challenge_msg["nd"], 16))
    proven = json.loads(auth.handle(json.dumps({"op": "proof", "tag": pop.b64e(pop.app_proof(keys))}).encode())
                        .encode())
    assert proven["op"] == "proven" and pop._b64d(proven["tag"], 32) == pop.device_proof(keys)
    phone = PhoneBind(keys)

    # ...asks which backend the device belongs to, and checks it is that backend.
    backend = phone.ask(auth, {"t": "backend?"})
    assert backend["url"] == backend_a.url and backend["backend_id"] == backend_a.id
    assert backend["device_id"] == HW and backend["kid"] == a.key_id(KEY)
    assert requests.get(f"{backend['url']}/v1/health", timeout=5).json()["id"] == backend["backend_id"]
    assert requests.get(f"{backend_b.url}/v1/health", timeout=5).json()["id"] != backend["backend_id"]

    # Signed in to A: a challenge from A, an attestation from the device over PoP.
    alice_a = backend_a.user("alice@example.com")
    challenge = requests.post(f"{backend_a.url}/v1/claims/challenge", headers=alice_a, timeout=10).json()["challenge"]
    attestation = phone.ask(auth, {"t": "attest", "challenge": challenge})
    assert attestation["t"] == "attestation"
    body = {k: attestation[k] for k in ("device_id", "kid", "challenge", "tag")}

    # The same attestation is worthless on B (same account name, same device key)...
    alice_b = backend_b.user("alice@example.com")
    r = requests.post(f"{backend_b.url}/v1/claims/attested", json=body, headers=alice_b, timeout=10)
    assert r.status_code == 400 and r.json()["code"] == "challenge_invalid"
    assert backend_b.owner(device_b) is None
    # ...and on A for anyone but the account that asked for the challenge.
    bob_a = backend_a.user("bob@example.com")
    r = requests.post(f"{backend_a.url}/v1/claims/attested", json=body, headers=bob_a, timeout=10)
    assert r.status_code == 400 and r.json()["code"] == "challenge_invalid"
    assert backend_a.owner(device_a) is None

    r = requests.post(f"{backend_a.url}/v1/claims/attested", json=body, headers=alice_a, timeout=10)
    assert r.status_code == 200, r.text
    assert r.json() == {"device_id": device_a, "claimed": True}
    devices = requests.get(f"{backend_a.url}/v1/devices", headers=alice_a, timeout=10).json()
    listed = devices["devices"] if isinstance(devices, dict) else devices
    assert [d["id"] for d in listed] == [device_a]
    # Replayed after success: spent.
    r = requests.post(f"{backend_a.url}/v1/claims/attested", json=body, headers=alice_a, timeout=10)
    assert r.status_code == 400 and r.json()["code"] == "challenge_invalid"
    # Bob, with his own challenge and a fresh attestation: owned elsewhere, named nobody.
    challenge = requests.post(f"{backend_a.url}/v1/claims/challenge", headers=bob_a, timeout=10).json()["challenge"]
    attestation = phone.ask(auth, {"t": "attest", "challenge": challenge})
    r = requests.post(f"{backend_a.url}/v1/claims/attested",
                      json={k: attestation[k] for k in ("device_id", "kid", "challenge", "tag")},
                      headers=bob_a, timeout=10)
    assert r.status_code == 409 and r.json()["code"] == "owned_elsewhere" and "alice" not in r.text
