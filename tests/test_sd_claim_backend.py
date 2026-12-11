"""sd-claim-v1 backend: /v1/claims/challenge and /v1/claims/attested (docs/PAIRING_BACKEND_BINDING.md §5),
and the signed backend id in /v1/ingest (§4.4)."""

from __future__ import annotations

import importlib
import json
import sys
import time
import types

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from core import command_auth as a

KEY = "dk_" + "66" * 24
OLD_KEY = "dk_" + "55" * 24
HW = "SD-0A1B2C3D"


def _load(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSORDYME_AI_PROVIDER", "unavailable")
    monkeypatch.setenv("SENSORDYME_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("SENSORDYME_JWT_SECRET_FILE", str(tmp_path / ".jwt_secret"))
    monkeypatch.setenv("SENSORDYME_BACKEND_ID_FILE", str(tmp_path / ".backend_id"))
    monkeypatch.setenv("SENSORDYME_MDNS", "0")
    monkeypatch.delenv("SENSORDYME_JWT_SECRET", raising=False)
    for mod in ("cloud.app", "cloud", "cloud.ratelimit", "cloud.mdns"):
        sys.modules.pop(mod, None)
    app = importlib.import_module("cloud.app")
    app.gate.reset()
    return app


@pytest.fixture
def backend(tmp_path, monkeypatch):
    app = _load(tmp_path, monkeypatch)
    client = TestClient(app.app, raise_server_exceptions=False)
    with app.db() as conn:
        cur = conn.execute("INSERT INTO devices (name, claim_code, device_key, created_at, hardware_id)"
                           " VALUES (?, ?, ?, ?, ?)", ("Unit", "AA-BB-CC", KEY, time.time(), HW))
        device_id = cur.lastrowid

    def user(email):
        r = client.post("/v1/signup", json={"email": email, "password": "password1"})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['token']}"}

    return types.SimpleNamespace(app=app, client=client, user=user, device_id=device_id)


def _challenge(backend, auth) -> str:
    r = backend.client.post("/v1/claims/challenge", headers=auth)
    assert r.status_code == 200, r.text
    body = r.json()
    assert a.is_claim_challenge(body["challenge"])
    assert 0 < body["expires_at"] - time.time() <= 300 + 1
    return body["challenge"]


def _attest(challenge, key=KEY, hw=HW) -> dict:
    k = a.DeviceKey(key)
    return {"device_id": hw, "kid": k.kid, "challenge": challenge, "tag": a.claim_tag(k, hw, challenge)}


def _claim(backend, auth, body):
    return backend.client.post("/v1/claims/attested", json=body, headers=auth)


def _owner(backend):
    with backend.app.db() as conn:
        return conn.execute("SELECT owner_id FROM devices WHERE id = ?", (backend.device_id,)).fetchone()[0]


def test_session_required(backend):
    assert backend.client.post("/v1/claims/challenge").status_code == 401
    assert backend.client.post("/v1/claims/attested", json=_attest("ab" * 32)).status_code == 401


def test_claim_then_idempotent_reclaim(backend):
    alice = backend.user("alice@example.com")
    r = _claim(backend, alice, _attest(_challenge(backend, alice)))
    assert r.status_code == 200 and r.json() == {"device_id": backend.device_id, "claimed": True}
    assert _owner(backend) is not None
    with backend.app.db() as conn:
        camera = json.loads(conn.execute("SELECT camera_mode FROM devices").fetchone()[0])
    assert camera["camera_only"] is False, "a new owner never inherits camera access"
    again = _claim(backend, alice, _attest(_challenge(backend, alice)))
    assert again.status_code == 200
    assert again.json() == {"device_id": backend.device_id, "claimed": False, "already_owned": True}
    devices = backend.client.get("/v1/devices", headers=alice).json()
    assert [d["id"] for d in (devices["devices"] if isinstance(devices, dict) else devices)] == [backend.device_id]


def test_owned_elsewhere_names_nobody(backend):
    alice, bob = backend.user("alice@example.com"), backend.user("bob@example.com")
    assert _claim(backend, alice, _attest(_challenge(backend, alice))).status_code == 200
    r = _claim(backend, bob, _attest(_challenge(backend, bob)))
    assert r.status_code == 409 and r.json()["code"] == "owned_elsewhere"
    assert "alice" not in r.text and str(_owner(backend)) not in json.dumps(r.json().get("detail"))


def test_challenge_is_single_use(backend):
    alice = backend.user("alice@example.com")
    body = _attest(_challenge(backend, alice))
    assert _claim(backend, alice, body).status_code == 200
    r = _claim(backend, alice, body)
    assert r.status_code == 400 and r.json()["code"] == "challenge_invalid"


def test_a_refused_attempt_still_spends_the_challenge(backend):
    alice = backend.user("alice@example.com")
    challenge = _challenge(backend, alice)
    bad = {**_attest(challenge), "tag": "00" * 32}
    assert _claim(backend, alice, bad).json()["code"] == "attestation_invalid"
    r = _claim(backend, alice, _attest(challenge))
    assert r.status_code == 400 and r.json()["code"] == "challenge_invalid"
    assert _owner(backend) is None


def test_challenge_expiry(backend, monkeypatch):
    alice = backend.user("alice@example.com")
    challenge = _challenge(backend, alice)
    real = time.time
    monkeypatch.setattr(backend.app.time, "time", lambda: real() + backend.app.CLAIM_CHALLENGE_TTL_S + 1)
    r = _claim(backend, alice, _attest(challenge))
    assert r.status_code == 400 and r.json()["code"] == "challenge_invalid"


def test_challenge_of_another_user(backend):
    alice, mallory = backend.user("alice@example.com"), backend.user("mallory@example.com")
    attestation = _attest(_challenge(backend, alice))
    r = _claim(backend, mallory, attestation)
    assert r.status_code == 400 and r.json()["code"] == "challenge_invalid"
    assert _claim(backend, alice, attestation).status_code == 200, "not spent by someone else's attempt"


def test_unknown_challenge(backend):
    alice = backend.user("alice@example.com")
    for challenge in ("ab" * 32, "not hex", "AB" * 32):
        r = _claim(backend, alice, _attest("ab" * 32) | {"challenge": challenge})
        assert r.status_code == 400 and r.json()["code"] == "challenge_invalid"


def test_wrong_tag(backend):
    alice = backend.user("alice@example.com")
    challenge = _challenge(backend, alice)
    other = a.claim_tag(a.DeviceKey("dk_" + "99" * 24), HW, challenge)
    r = _claim(backend, alice, {**_attest(challenge), "tag": other})
    assert r.status_code == 403 and r.json()["code"] == "attestation_invalid"
    assert _owner(backend) is None


def test_wrong_device_id_for_kid(backend):
    alice = backend.user("alice@example.com")
    for hw, kid_key in (("SD-FFFFFFFF", KEY), (HW, "dk_" + "99" * 24), ("kid:" + "0" * 16, KEY)):
        challenge = _challenge(backend, alice)
        body = {**_attest(challenge, key=kid_key), "device_id": hw}
        r = _claim(backend, alice, body)
        assert r.status_code == 404 and r.json()["code"] == "device_unknown", (hw, r.text)
    assert _owner(backend) is None


def test_a_device_that_has_not_reported_yet_is_claimed_by_its_attestation(backend):
    # The phone claims right after the join, usually before the new device's
    # first report has filled in hardware_id (found by the first-time-pairing
    # E2E: 404 device_unknown on every brand-new unit). The tag is the device's
    # own signature over the id, so the row is found by kid and the id recorded.
    with backend.app.db() as conn:
        conn.execute("UPDATE devices SET hardware_id = NULL")
    alice = backend.user("alice@example.com")
    r = _claim(backend, alice, _attest(_challenge(backend, alice)))
    assert r.status_code == 200 and r.json()["claimed"] is True, r.text
    with backend.app.db() as conn:
        assert conn.execute("SELECT hardware_id FROM devices").fetchone()[0] == HW


def test_a_not_yet_reported_device_still_needs_its_own_key(backend):
    with backend.app.db() as conn:
        conn.execute("UPDATE devices SET hardware_id = NULL")
    alice = backend.user("alice@example.com")
    challenge = _challenge(backend, alice)
    forged = a.claim_tag(a.DeviceKey("dk_" + "99" * 24), HW, challenge)
    r = _claim(backend, alice, {**_attest(challenge), "tag": forged})
    assert r.status_code == 403 and r.json()["code"] == "attestation_invalid"
    assert _owner(backend) is None


def test_rotated_previous_key_is_accepted(backend):
    with backend.app.db() as conn:
        conn.execute("UPDATE devices SET device_key = ?, previous_device_key = ?, auth_kid = NULL,"
                     " previous_auth_kid = NULL", ("dk_" + "44" * 24, KEY))
    alice = backend.user("alice@example.com")
    r = _claim(backend, alice, _attest(_challenge(backend, alice), key=KEY))
    assert r.status_code == 200 and r.json()["claimed"] is True


def test_revoked_device_is_unknown(backend):
    with backend.app.db() as conn:
        conn.execute("UPDATE devices SET auth_revoked_at = ?", (time.time(),))
    alice = backend.user("alice@example.com")
    assert _claim(backend, alice, _attest(_challenge(backend, alice))).json()["code"] == "device_unknown"


def test_at_most_five_open_challenges_per_user(backend):
    alice = backend.user("alice@example.com")
    challenges = [_challenge(backend, alice) for _ in range(6)]
    with backend.app.db() as conn:
        open_ = {r[0] for r in conn.execute("SELECT challenge FROM claim_challenges WHERE user_id = ?",
                                            (1,)).fetchall()}
    assert open_ == set(challenges[1:])
    assert _claim(backend, alice, _attest(challenges[0])).json()["code"] == "challenge_invalid"
    assert _claim(backend, alice, _attest(challenges[-1])).status_code == 200


def test_rate_limit_is_shared_with_typed_claims(backend):
    alice = backend.user("alice@example.com")
    for _ in range(10):
        backend.client.post("/v1/devices/claim", json={"claim_code": "nope"}, headers=alice)
    r = _claim(backend, alice, _attest(_challenge(backend, alice)))
    assert r.status_code == 429
    backend.app.CLAIM_LIMITER.reset()
    backend.app.CLAIM_FAILURE_LIMITER.reset()
    assert _claim(backend, alice, _attest(_challenge(backend, alice))).status_code == 200


def test_the_typed_claim_still_works(backend):
    alice = backend.user("alice@example.com")
    r = backend.client.post("/v1/devices/claim", json={"claim_code": "AA-BB-CC"}, headers=alice)
    assert r.status_code == 200 and r.json()["device_id"] == backend.device_id


def test_the_challenge_table_is_added_to_an_old_database(tmp_path, monkeypatch):
    import sqlite3

    db = tmp_path / "test.db"
    with sqlite3.connect(db) as conn:  # an older schema: no claim_challenges
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT UNIQUE, pw_hash TEXT, salt TEXT,"
                     " created_at REAL)")
    app = _load(tmp_path, monkeypatch)
    with app.db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM claim_challenges").fetchone()[0] == 0
    app.init_db()  # idempotent


# ------------------------------------------------------------------ signed backend id in /v1/ingest
def test_ingest_signs_the_backend_id_for_the_requests_nonce(backend):
    backend_id = backend.app.mdns.backend_id()
    nonce = a.new_nonce()
    r = backend.client.post("/v1/ingest", json={"events": []}, headers={"X-Device-Key": KEY, "X-SD-Nonce": nonce})
    body = r.json()
    assert body["backend_id"] == backend_id
    keyring = a.Keyring(a.DeviceKey(KEY))
    assert a.verify_backend_id(keyring, body["backend_auth"], request_nonce=nonce) == backend_id
    signed_body = json.dumps({"events": []}).encode()
    nonce = a.new_nonce()
    header = a.sign_request(a.DeviceKey(KEY), "POST", "/v1/ingest", signed_body, nonce=nonce)
    r = backend.client.post("/v1/ingest", content=signed_body,
                            headers={"X-SD-Auth": header, "Content-Type": "application/json"})
    assert a.verify_backend_id(keyring, r.json()["backend_auth"], request_nonce=nonce) == backend_id


def test_a_legacy_ingest_response_is_unchanged(backend):
    r = backend.client.post("/v1/ingest", json={"events": []}, headers={"X-Device-Key": KEY})
    assert set(r.json()) == {"ok", "stored", "command"}
