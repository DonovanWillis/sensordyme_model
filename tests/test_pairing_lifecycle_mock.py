"""Pairing and sign-in lifecycle, the gaps the M8/M12 suites leave (docs/LOCAL_ACCESS.md).

MOCK: no real BLE radio or iPhone. The phone is sim/local_client.py (the same
sd-local-v1 contract the iOS LocalDeviceClient speaks); the device side is the
real core/local_auth.LocalAuthority behind the real core/dashboard
DashboardServer; the account side is the real cloud/app.py under TestClient.
"BLE enrolment" is `authority.enroll(..., "ble")`, which is what
services/ble_pop.py calls once a PoP session is proven (tests/test_m12_ble_enroll.py).

Gap table, scenario -> where it is covered (only the NEW rows are in this file):

  discover               tests/test_m12_local_access.py::test_hello_gives_a_challenge_...,
                         tests/test_cloud_mdns.py, tests/test_m8_onboarding_peripheral.py
                         (advertising), tests/test_ble_scan_cache.py
  proof-of-possession    tests/test_ble_pop.py, tests/test_m8_onboarding_crosslang.py,
                         tests/test_m12_ble_enroll.py
  session renewal        account: tests/test_phase1_cloud_auth.py::test_refresh_*
                         local: NEW test_a_local_session_renews_on_a_fresh_challenge_without_enrolling_again
  reconnect              BLE lockout across reconnects: tests/test_ble_pop.py
                         device restart: NEW test_after_a_device_restart_the_phone_reconnects_...
                         new LAN address: NEW test_a_phone_that_changes_address_opens_a_new_session_...
  revocation             tests/test_m12_local_access.py::test_revoking_a_phone_...,
                         tests/test_m12_local_access_backend.py, tests/test_m12_local_e2e.py,
                         tests/test_phase1_cloud_auth.py (logout)
  ownership transfer     backend relays a revoke: tests/test_m12_local_access_backend.py::
                         test_a_new_owner_does_not_inherit_the_previous_owners_phones (SQL un-own,
                         stops at the relayed command)
                         NEW test_ownership_transfer_through_account_deletion_end_to_end (real
                         delete + claim, applied on the device, old phone and old JWT cut off)
  recovery               NEW test_a_lost_phone_is_replaced_through_the_account_in_one_signed_command
                         NEW test_the_new_owners_own_bluetooth_phone_is_revoked_by_the_claim_and_
                             recovers_through_the_account (see the note on that test)
  legacy-token migration enrol with the token: tests/test_m12_local_access.py::
                         test_the_legacy_token_still_opens_everything_and_can_enrol_a_phone
                         NEW test_a_phone_migrated_from_the_legacy_token_keeps_working_once_the_token_is_removed
                         device bearer -> signed: tests/test_command_auth_backend.py
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from types import SimpleNamespace

import pytest

from core import command_auth as a
from core import local_auth as la
from core.dashboard import DashboardServer
from sim.local_client import LocalPhone, PhoneKey

DEVICE = "SD-5E5E5E5E"


def _signed_session_header(authority: la.LocalAuthority, key: PhoneKey, nonce: str = "cd" * 16):
    challenge = authority.issue_challenge()
    body = json.dumps({"nonce": nonce}).encode()
    message = la.request_message(authority.device_id, key.client_id, challenge, "POST", "/api/local/session", body)
    return la.format_header(key.client_id, challenge, key.sign(message)), body


def _session_owner(authority: la.LocalAuthority, session: str, peer: str):
    client = authority.check_session(session, peer)
    return None if client is None else client.client_id


def _open(authority: la.LocalAuthority, key: PhoneKey, peer: str) -> str:
    header, body = _signed_session_header(authority, key)
    return authority.open_session(header, "/api/local/session", body, peer)["session"]


# ------------------------------------------------------------------ session renewal (local)
def test_a_local_session_renews_on_a_fresh_challenge_without_enrolling_again(tmp_path):
    now = [10_000.0]
    store = la.ClientStore(tmp_path / "clients.json")
    authority = la.LocalAuthority(DEVICE, la.DeviceIdentity.generate(), store, clock=lambda: now[0])
    key = PhoneKey()
    authority.enroll(la.b64u(key.public_key), "Owner", "ble")
    first = _open(authority, key, "192.0.2.5")

    # The app renews shortly before the end: a second session, the first still valid until its own expiry.
    now[0] += la.SESSION_TTL_S - 30
    second = _open(authority, key, "192.0.2.5")
    assert second != first
    assert _session_owner(authority, first, "192.0.2.5") == key.client_id
    now[0] += 31
    assert authority.check_session(first, "192.0.2.5") is None
    assert _session_owner(authority, second, "192.0.2.5") == key.client_id

    # Both lapsed (the phone was away): still enrolled, a new session needs nothing but a signature.
    now[0] += la.SESSION_TTL_S + 1
    assert authority.check_session(second, "192.0.2.5") is None
    third = _open(authority, key, "192.0.2.5")
    assert authority.check_session(third, "192.0.2.5") is not None
    assert set(la.ClientStore(tmp_path / "clients.json").clients) == {key.client_id}


# ------------------------------------------------------------------ reconnect
def test_after_a_device_restart_the_phone_reconnects_with_its_enrolment_and_the_same_device_key(tmp_path):
    def boot():
        identity = la.DeviceIdentity.load_or_create(tmp_path / "local_identity.pem")
        authority = la.LocalAuthority(DEVICE, identity, la.ClientStore(tmp_path / "local_clients.json"))
        server = DashboardServer(host="0.0.0.0", port=0, token=None,  # noqa: S104 - the LAN bind under test
                                 local_authority=authority)
        return authority, server, server.start()

    authority, server, url = boot()
    phone = LocalPhone(url, name="Owner")
    phone.trust(authority.enroll(la.b64u(phone.key.public_key), "Owner", "ble"))
    assert phone.open_session().status == 200
    old_session = phone.session
    server.close()

    _, server, url = boot()  # sessions are memory only; the enrolment and identity are on disk
    try:
        phone.base_url = url.rstrip("/")
        stale = phone.get("/api/state")
        assert stale.status == 401 and stale.body["code"] == "session_invalid"
        # open_session verifies the device's signature with the key learned at
        # enrolment: the restarted device must still be the same identity.
        assert phone.open_session().status == 200
        assert phone.session != old_session
        assert phone.get("/api/state").status == 200
    finally:
        server.close()


def test_a_phone_that_changes_address_opens_a_new_session_and_the_old_address_is_not_honoured(tmp_path):
    authority = la.LocalAuthority(DEVICE, la.DeviceIdentity.generate(), la.ClientStore(None))
    key = PhoneKey()
    authority.enroll(la.b64u(key.public_key), "Owner", "ble")
    on_wifi = _open(authority, key, "192.0.2.10")
    # DHCP renewal / a new network: the bound session is refused from the new address...
    assert authority.check_session(on_wifi, "192.0.2.77") is None
    # ...and a fresh signed session from it works without enrolling again.
    moved = _open(authority, key, "192.0.2.77")
    assert _session_owner(authority, moved, "192.0.2.77") == key.client_id
    assert authority.check_session(moved, "192.0.2.10") is None


# ------------------------------------------------------------------ legacy-token migration
def test_a_phone_migrated_from_the_legacy_token_keeps_working_once_the_token_is_removed(tmp_path):
    token = "legacy-token-for-migration-test"  # test-only value
    identity = la.DeviceIdentity.load_or_create(tmp_path / "local_identity.pem")

    def boot(dashboard_token):
        authority = la.LocalAuthority(DEVICE, identity, la.ClientStore(tmp_path / "local_clients.json"))
        server = DashboardServer(host="0.0.0.0", port=0,  # noqa: S104 - the LAN bind under test
                                 token=dashboard_token, local_authority=authority)
        return server, server.start()

    server, url = boot(token)
    phone = LocalPhone(url)
    try:
        assert phone.enroll_with_token(token).status == 201
    finally:
        server.close()

    # The operator deletes dashboard.token from config.yaml and restarts.
    server, url = boot(None)
    try:
        phone.base_url = url.rstrip("/")
        assert phone.hello()["token_enrollment"] is False
        assert phone.open_session().status == 200
        assert phone.get("/api/state").status == 200
        # The old token opens nothing now, and cannot enrol another phone.
        assert phone.call("GET", "/api/state", headers={"X-Device-Token": token}).status == 401
        assert LocalPhone(url).enroll_with_token(token).status == 401
    finally:
        server.close()


# ------------------------------------------------------------------ the account side
KEY = "dk_" + "5e" * 24


@pytest.fixture()
def backend(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("SENSORDYME_AI_PROVIDER", "unavailable")
    monkeypatch.setenv("SENSORDYME_JUPITER_PROVIDER", "off")
    monkeypatch.setenv("SENSORDYME_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("SENSORDYME_JWT_SECRET_FILE", str(tmp_path / ".jwt_secret"))
    monkeypatch.setenv("SENSORDYME_BACKEND_ID_FILE", str(tmp_path / ".backend_id"))
    monkeypatch.setenv("SENSORDYME_MDNS", "0")
    monkeypatch.setenv("SENSORDYME_DEVICE_AUTH", "permissive")
    monkeypatch.delenv("SENSORDYME_JWT_SECRET", raising=False)
    for mod in ("cloud.app", "cloud", "cloud.ratelimit", "cloud.manage"):
        sys.modules.pop(mod, None)
    app = importlib.import_module("cloud.app")
    app.gate.reset()
    client = TestClient(app.app, raise_server_exceptions=False)
    with app.db() as conn:
        device_id = conn.execute(
            "INSERT INTO devices (name, claim_code, device_key, created_at) VALUES (?, ?, ?, ?)",
            ("Cam", "CCCC-DDDD-EEEE", KEY, time.time())).lastrowid

    authority = la.LocalAuthority(DEVICE, la.DeviceIdentity.load_or_create(tmp_path / "id.pem"),
                                  la.ClientStore(tmp_path / "clients.json"))
    return SimpleNamespace(app=app, client=client, device_id=device_id, tmp=tmp_path, authority=authority)


def _signup(b, who: str) -> dict:
    reply = b.client.post("/v1/signup", json={"email": f"{who}@example.com", "password": "password1"})
    assert reply.status_code == 200, reply.text
    return {"Authorization": f"Bearer {reply.json()['token']}"}


def _login(b, who: str) -> dict:
    reply = b.client.post("/v1/login", json={"email": f"{who}@example.com", "password": "password1"})
    assert reply.status_code == 200, reply.text
    return {"Authorization": f"Bearer {reply.json()['token']}"}


def _claim(b, auth: dict) -> None:
    reply = b.client.post("/v1/devices/claim", json={"claim_code": "CCCC-DDDD-EEEE"}, headers=auth)
    assert reply.status_code == 200, reply.text


def _register(b, auth: dict, key: PhoneKey):
    return b.client.post(f"/v1/devices/{b.device_id}/local-clients",
                         json={"public_key": la.b64u(key.public_key), "name": "iPhone"}, headers=auth)


def _sync(b) -> dict:
    """One device uplink: report, verify the signed command, apply it. Returns what was applied."""
    nonce = a.new_nonce()
    reply = b.client.post("/v1/ingest", json={"events": [], "health": {"device_id": DEVICE,
                                                                       "local_access": b.authority.report()}},
                          headers={"X-Device-Key": KEY, "X-SD-Nonce": nonce})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    change = (body.get("command") or {}).get("set_local_clients")
    if change is None:
        return {"added": [], "revoked": [], "refused": []}
    # The device refuses an unsigned add (core/uplink.py); verify as it would.
    a.verify_command(a.Keyring(a.DeviceKey(KEY)), body["command"], body["command_auth"], devices={DEVICE},
                     request_nonce=nonce)
    return b.authority.apply_remote(change)


def test_ownership_transfer_through_account_deletion_end_to_end(backend):
    b = backend
    alice = _signup(b, "alice")
    _claim(b, alice)
    alices_phone = PhoneKey()
    assert _register(b, alice, alices_phone).status_code == 200
    assert _sync(b)["added"] == [alices_phone.client_id]
    alice_session = _open(b.authority, alices_phone, "192.0.2.10")

    # Alice deletes her account (the real path that releases a device for resale).
    deleted = b.client.post("/v1/account/delete", json={"password": "password1", "confirm": True}, headers=alice)
    assert deleted.status_code == 200 and deleted.json()["devices_released"] == 1
    assert b.client.get("/v1/devices", headers=alice).status_code == 401
    # REGRESSION (fixed with this test): the deleted account's phone kept
    # local access to the released camera until someone claimed it, and its
    # name and key stayed in local_clients. Now the next uplink revokes it.
    applied = _sync(b)
    assert applied["revoked"] == [alices_phone.client_id]
    assert b.authority.check_session(alice_session, "192.0.2.10") is None
    with b.app.db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM local_clients WHERE public_key != '' OR name != ''"
                            " OR owner_id IS NOT NULL").fetchone()[0] == 0

    carol = _signup(b, "carol")
    _claim(b, carol)
    assert _sync(b) == {"added": [], "revoked": [], "refused": []}
    with pytest.raises(la.LocalAuthError) as exc:
        _open(b.authority, alices_phone, "192.0.2.10")
    assert exc.value.reason == "unknown_client"

    carols_phone = PhoneKey()
    assert _register(b, carol, carols_phone).status_code == 200
    assert _sync(b)["added"] == [carols_phone.client_id]
    assert b.authority.report()["clients"] == [carols_phone.client_id]
    assert _sync(b) == {"added": [], "revoked": [], "refused": []}  # converged; on_device is now reported
    listed = b.client.get(f"/v1/devices/{b.device_id}/local-clients", headers=carol).json()["clients"]
    assert {c["client_id"]: (c["state"], c["on_device"]) for c in listed} == {
        carols_phone.client_id: ("active", True)}


def test_a_previous_owner_still_signed_in_learns_nothing_about_a_transferred_device(backend):
    b = backend
    alice = _signup(b, "alice")
    _claim(b, alice)
    key = PhoneKey()
    _register(b, alice, key)
    with b.app.db() as conn:  # released by an operator (account kept): the device changes hands
        conn.execute("UPDATE devices SET owner_id = NULL WHERE id = ?", (b.device_id,))
    _claim(b, _signup(b, "carol"))
    url = f"/v1/devices/{b.device_id}/local-clients"
    assert b.client.get(url, headers=alice).status_code == 404
    assert _register(b, alice, PhoneKey()).status_code == 404
    assert b.client.delete(f"{url}/{key.client_id}", headers=alice).status_code == 404
    # Alice re-registering her old key did not reactivate it behind the new owner's back.
    assert _sync(b)["added"] == []
    # REGRESSION: the new owner's list never shows the previous owner's phones.
    assert b.client.get(url, headers=_login(b, "carol")).json()["clients"] == []


def test_a_lost_phone_is_replaced_through_the_account_in_one_signed_command(backend):
    b = backend
    owner = _signup(b, "owner")
    _claim(b, owner)
    lost = PhoneKey()
    _register(b, owner, lost)
    _sync(b)
    lost_session = _open(b.authority, lost, "192.0.2.10")

    # The owner signs in on a new phone (a fresh key) and revokes the lost one.
    new = PhoneKey()
    assert _register(b, owner, new).status_code == 200
    assert b.client.delete(f"/v1/devices/{b.device_id}/local-clients/{lost.client_id}",
                           headers=owner).status_code == 200
    applied = _sync(b)
    assert applied["added"] == [new.client_id] and applied["revoked"] == [lost.client_id]
    assert b.authority.check_session(lost_session, "192.0.2.10") is None
    assert b.authority.check_session(_open(b.authority, new, "192.0.2.11"), "192.0.2.11") is not None


def test_the_new_owners_own_bluetooth_phone_is_revoked_by_the_claim_and_recovers_through_the_account(backend):
    """Pins current behaviour, documented rather than endorsed.

    At claim the backend cannot tell which reported phone belongs to whom, so it
    revokes EVERY id the device last reported (fail-safe against inheriting the
    seller's phones). When the device uplinks after the new owner's Bluetooth
    enrolment but before the claim, that includes the new owner's own phone.
    The iOS app recovers: the device answers `unknown_client`, the app marks
    the camera needsPairing, and TrustedDevices.accountIdentity then returns
    `.reregister`, so it registers through the account -- which wins over the
    pending revoke.
    """
    b = backend
    sellers_phone, buyers_phone = PhoneKey(), PhoneKey()
    b.authority.enroll(la.b64u(sellers_phone.public_key), "seller", "ble")
    b.authority.enroll(la.b64u(buyers_phone.public_key), "buyer", "ble")  # the buyer's PoP setup
    _sync(b)  # the unowned device uplinks once on the new Wi-Fi
    buyer = _signup(b, "buyer")
    _claim(b, buyer)
    assert sorted(_sync(b)["revoked"]) == sorted([sellers_phone.client_id, buyers_phone.client_id])

    assert _register(b, buyer, buyers_phone).status_code == 200  # the app's account re-registration
    applied = _sync(b)
    assert applied["added"] == [buyers_phone.client_id]
    assert b.authority.report()["clients"] == [buyers_phone.client_id]
