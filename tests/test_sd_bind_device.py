"""sd-bind-v1 / sd-claim-v1, device side (docs/PAIRING_BACKEND_BINDING.md §3, §4).

The shared vectors (tests/fixtures/sd_bind_claim_vectors.json) against this
implementation and against independent stdlib/`cryptography` primitives; the
`bind` request on the PoP channel (refusal before proven, replay, cap, error
codes, states); the provisioning wiring; and the uplink recording the backend
id only from a signed 2xx answer.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
import types

import pytest

pytest.importorskip("cryptography")

from sd_bind_support import FIXTURE, PhoneBind, build_vectors

from core import command_auth as a
from core.uplink import CloudUplink, read_backend_binding
from services import ble_pop as pop
from services.ble_pop import PopAuthenticator, State

DEVICE = "SD-1A2B3C4D"
CODE = "ABCD-EFGH-JKMN"
KEY = "dk_" + "5a" * 24
CHALLENGE = "c0" * 32
VECTORS = json.loads(FIXTURE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------- vectors
def test_the_fixture_is_what_this_implementation_produces():
    assert build_vectors() == VECTORS


def test_the_claim_vector_against_stdlib_primitives():
    c = VECTORS["claim"]
    salt = c["hkdf_salt"].encode()
    prk = hmac.new(salt, c["device_ikm"].encode(), hashlib.sha256).digest()
    claim_key = hmac.new(prk, b"claim-attest\x01", hashlib.sha256).digest()
    assert claim_key.hex() == c["claim_hmac_k"]
    prk_kid = hmac.new(prk, b"key-id\x01", hashlib.sha256).digest()[:8]
    assert prk_kid.hex() == c["kid"], "kid is sd-auth-v1's"
    assert hmac.new(claim_key, c["message"].encode(), hashlib.sha256).hexdigest() == c["tag"]
    assert c["message"] == f"sd-claim-v1\nattest\n{VECTORS['session']['device_id']}\n{c['kid']}\n{c['challenge']}"


def test_the_envelope_vectors_against_aesgcm():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    k_enc = bytes.fromhex(VECTORS["session"]["k_enc"])
    transcript = bytes.fromhex(VECTORS["session"]["transcript"])
    names = set()
    for env in VECTORS["envelopes"]:
        names.add(env["name"])
        aad = env["aad_label"].encode() + transcript
        assert aad.hex() == env["aad"]
        plain = AESGCM(k_enc).decrypt(bytes.fromhex(env["iv"]), bytes.fromhex(env["ct"]), aad)
        assert plain.decode() == env["plaintext"]
        obj = json.loads(plain)
        assert json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) == env["plaintext"]
        assert env["message"]["op"] == ("bind" if env["aad_label"].endswith("request") else "bound")
    assert names == {"backend_query", "backend_reply", "attest_request", "attestation_reply", "error_reply"}
    reply = json.loads(next(e for e in VECTORS["envelopes"] if e["name"] == "attestation_reply")["plaintext"])
    assert reply["tag"] == VECTORS["claim"]["tag"]


def test_the_backend_auth_vector_against_stdlib():
    b = VECTORS["backend_auth"]
    assert hmac.new(bytes.fromhex(b["command_hmac_k"]), b["message"].encode(),
                    hashlib.sha256).hexdigest() == b["backend_auth"]["sig"]
    keyring = a.Keyring(a.DeviceKey(b["device_ikm"]))
    assert a.verify_backend_id(keyring, b["backend_auth"], request_nonce=b["request_nonce"]) == b["backend_id"]
    with pytest.raises(a.AuthError) as exc:
        a.verify_backend_id(keyring, b["backend_auth"], request_nonce="1" * 32)
    assert exc.value.reason == "stale_response"
    with pytest.raises(a.AuthError) as exc:
        a.verify_backend_id(keyring, {**b["backend_auth"], "id": "bk_ffffffffffff"}, request_nonce=b["request_nonce"])
    assert exc.value.reason == "bad_signature"


def test_the_claim_key_is_not_any_sd_auth_v1_key():
    key = a.DeviceKey(KEY)
    assert len({key._claim, key._request, key._command}) == 3


# ---------------------------------------------------------------------- PoP channel
class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _handshake(auth) -> PhoneBind:
    na = os.urandom(16)
    challenge = json.loads(auth.handle(json.dumps({"op": "hello", "v": 1, "na": pop.b64e(na)}).encode()).encode())
    keys = pop.session_keys(pop.derive_code_key(pop.normalize_setup_code(CODE), DEVICE), DEVICE, na,
                            pop._b64d(challenge["nd"], 16))
    proven = json.loads(auth.handle(json.dumps({"op": "proof", "tag": pop.b64e(pop.app_proof(keys))}).encode())
                        .encode())
    assert proven["op"] == "proven"
    return PhoneBind(keys)


@pytest.fixture
def clock():
    return Clock()


def _auth(clock, key=KEY, info=None):
    auth = PopAuthenticator(device_id=DEVICE, setup_code=CODE, clock=clock)
    auth.cloud_key = (lambda: key) if key is not None else None
    auth.backend_info = (lambda: info) if info is not None else None
    auth.start()
    return auth


INFO = {"url": "https://backend.example", "backend_id": "bk_0123456789ab", "seen_at": 1765400000.7}


def test_backend_query_answers_url_id_and_kid(clock):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    reply = phone.ask(auth, {"t": "backend?"})
    assert reply == {"t": "backend", "v": 1, "device_id": DEVICE, "kid": a.key_id(KEY),
                     "url": "https://backend.example", "backend_id": "bk_0123456789ab", "seen_at": 1765400000,
                     "n": 1}
    assert auth.state is State.PROVEN, "a bind request never changes state"


def test_backend_query_on_a_local_only_or_unconfirmed_device(clock):
    phone_auth = _auth(clock, key=None)
    phone = _handshake(phone_auth)
    reply = phone.ask(phone_auth, {"t": "backend?"})
    assert reply["url"] is None and reply["backend_id"] is None and reply["seen_at"] is None
    assert reply["kid"] is None
    auth = _auth(clock, info={"url": "https://backend.example", "backend_id": None, "seen_at": None})
    phone = _handshake(auth)
    reply = phone.ask(auth, {"t": "backend?"})
    assert reply["url"] == "https://backend.example" and reply["backend_id"] is None


def test_attest_tag_verifies_with_the_backend_side_check(clock):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    reply = phone.ask(auth, {"t": "attest", "challenge": CHALLENGE})
    assert reply["t"] == "attestation" and reply["challenge"] == CHALLENGE and reply["device_id"] == DEVICE
    assert reply["kid"] == a.key_id(KEY)
    assert a.verify_claim_tag(a.DeviceKey(KEY), DEVICE, CHALLENGE, reply["tag"])
    assert not a.verify_claim_tag(a.DeviceKey(KEY), DEVICE, "c1" * 32, reply["tag"])
    assert not a.verify_claim_tag(a.DeviceKey(KEY), "SD-00000000", CHALLENGE, reply["tag"])


@pytest.mark.parametrize("state", ["advertising", "challenged"])
def test_refused_before_proven(clock, state):
    auth = _auth(clock, info=INFO)
    keys = pop.SessionKeys(b"\1" * 32, b"\2" * 32, b"T")
    if state == "challenged":
        auth.handle(json.dumps({"op": "hello", "v": 1, "na": pop.b64e(b"\3" * 16)}).encode())
        assert auth.state is State.CHALLENGED
        keys = auth._session.keys  # even holding the real session keys: no proof, no answer
    phone = PhoneBind(keys)
    for request in ({"t": "backend?"}, {"t": "attest", "challenge": CHALLENGE}):
        reply = json.loads(auth.handle(phone.message(request)).encode())
        assert reply["op"] == "error" and reply["error"] == "not_proven"
        assert "ct" not in reply


def test_refused_after_the_proof_expires(clock):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    clock.t += auth.limits.proven_ttl_s + 1
    reply = json.loads(auth.handle(phone.message({"t": "backend?"})).encode())
    assert reply["error"] == "not_proven" and auth.state is State.ADVERTISING


def test_three_attestations_per_session(clock):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    for i in range(3):
        assert phone.ask(auth, {"t": "attest", "challenge": f"{i:02x}" * 32})["t"] == "attestation"
    assert phone.ask(auth, {"t": "attest", "challenge": "aa" * 32}) == {"t": "error", "code": "attest_limit", "n": 4}
    assert phone.ask(auth, {"t": "backend?"})["t"] == "backend", "the cap is on attestations only"
    auth.stop()
    auth.start()
    phone = _handshake(auth)  # a new session, a new allowance
    assert phone.ask(auth, {"t": "attest", "challenge": "aa" * 32})["t"] == "attestation"


@pytest.mark.parametrize("challenge", ["C0" * 32, "c0" * 31, "zz" * 32, 5, None])
def test_a_bad_challenge_is_refused_and_not_counted(clock, challenge):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    assert phone.ask(auth, {"t": "attest", "challenge": challenge}) == {"t": "error", "code": "bad_challenge",
                                                                        "n": 1}
    assert auth._session.attestations == 0


def test_no_cloud_key(clock):
    for key in (None, "", "short"):
        auth = _auth(clock, key=key, info=INFO)
        phone = _handshake(auth)
        assert phone.ask(auth, {"t": "attest", "challenge": CHALLENGE})["code"] == "no_cloud_key"


def test_a_replayed_request_is_refused(clock):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    first = phone.message({"t": "attest", "challenge": CHALLENGE})
    assert phone.open(auth.handle(first).encode())["t"] == "attestation"
    assert phone.open(auth.handle(first).encode()) == {"t": "error", "code": "replayed", "n": 1}
    assert phone.open(auth.handle(phone.message({"t": "backend?"}, n=1)).encode())["code"] == "replayed"
    assert auth._session.attestations == 1
    assert phone.open(auth.handle(phone.message({"t": "backend?"}, n=7)).encode())["t"] == "backend"


def test_unknown_request_and_malformed_frames(clock):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    assert phone.ask(auth, {"t": "reboot"}) == {"t": "error", "code": "unknown_request", "n": 1}
    wrong = PhoneBind(pop.SessionKeys(b"\1" * 32, b"\2" * 32, b"T"))
    assert json.loads(auth.handle(wrong.message({"t": "backend?"})).encode())["error"] == "malformed"
    for n in (0, -1, "1", 2 ** 31 + 1, None):
        msg = phone.message({"t": "backend?"}, n=n) if n is not None else None
        if msg is None:
            iv = b"\0" * 12
            msg = json.dumps({"op": "bind", "iv": pop.b64e(iv),
                              "ct": pop.b64e(pop.seal_bind_request(phone.keys, {"t": "backend?"}, iv))}).encode()
        assert json.loads(auth.handle(msg).encode())["error"] == "malformed"
    for bad in ({"op": "bind"}, {"op": "bind", "iv": "AA==", "ct": "AA=="}):
        assert json.loads(auth.handle(json.dumps(bad).encode()).encode())["error"] == "malformed"
    assert auth.state is State.PROVEN


def test_a_response_cannot_be_passed_off_as_a_request(clock):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    iv = b"\4" * 12
    mirrored = pop.seal_bind_response(phone.keys, {"t": "backend?", "n": 1}, iv)
    msg = json.dumps({"op": "bind", "iv": pop.b64e(iv), "ct": pop.b64e(mirrored)}).encode()
    assert json.loads(auth.handle(msg).encode())["error"] == "malformed"


def test_answered_in_every_state_holding_a_proven_session(clock):
    auth = _auth(clock, info=INFO)
    phone = _handshake(auth)
    iv = os.urandom(12)
    creds = json.dumps({"op": "creds", "iv": pop.b64e(iv),
                        "ct": pop.b64e(pop.seal_credentials(phone.keys, "Home", "pass-phrase", iv))}).encode()
    assert json.loads(auth.handle(creds).encode()) == {"op": "accepted"}
    assert auth.state is State.CREDENTIALS_RECEIVED
    assert phone.ask(auth, {"t": "backend?"})["t"] == "backend"
    auth.apply_result(True)
    assert auth.state is State.APPLIED
    assert phone.ask(auth, {"t": "attest", "challenge": CHALLENGE})["t"] == "attestation"
    assert auth.state is State.APPLIED
    auth.stop()
    reply = json.loads(auth.handle(phone.message({"t": "backend?"})).encode())
    assert reply["error"] == "not_proven"


def test_a_failing_provider_is_an_answer_not_a_crash(clock):
    auth = _auth(clock)
    auth.backend_info = lambda: 1 / 0
    auth.cloud_key = lambda: 1 / 0
    phone = _handshake(auth)
    assert phone.ask(auth, {"t": "backend?"})["url"] is None
    assert phone.ask(auth, {"t": "attest", "challenge": CHALLENGE})["code"] == "no_cloud_key"


def test_the_reply_fits_one_gatt_attribute(clock):
    info = {"url": "https://" + "a" * 120 + ".example:8787", "backend_id": "bk_0123456789ab", "seen_at": 1765400000}
    auth = _auth(clock, info=info)
    phone = _handshake(auth)
    for request in ({"t": "backend?"}, {"t": "attest", "challenge": CHALLENGE}):
        raw = auth.handle(phone.message(request)).encode()
        assert len(raw) <= 512, len(raw)
        phone.open(raw)


# ---------------------------------------------------------------------- provisioning wiring
def _service(monkeypatch, tmp_path, config):
    import test_ble_pop as tbp

    return tbp._service(monkeypatch, tmp_path, config)


def test_the_service_wires_backend_info_and_key(monkeypatch, tmp_path):
    import test_ble_pop as tbp

    pop.write_setup_code(str(tmp_path / "code"), CODE)
    service, _ = _service(monkeypatch, tmp_path, {"auth": "pop"})
    service.backend_info = lambda: INFO
    service.cloud_key = lambda: KEY
    service._open_ble_window()
    ble = tbp._BLE.instances[-1]
    na = os.urandom(16)
    challenge = json.loads(ble.on_auth(json.dumps({"op": "hello", "v": 1, "na": pop.b64e(na)}).encode()))
    keys = pop.session_keys(pop.derive_code_key("ABCDEFGHJKMN", DEVICE), DEVICE, na, pop._b64d(challenge["nd"], 16))
    ble.on_auth(json.dumps({"op": "proof", "tag": pop.b64e(pop.app_proof(keys))}).encode())
    phone = PhoneBind(keys)
    reply = phone.open(ble.on_auth(phone.message({"t": "attest", "challenge": CHALLENGE})))
    assert reply["t"] == "attestation" and a.verify_claim_tag(a.DeviceKey(KEY), DEVICE, CHALLENGE, reply["tag"])


def test_legacy_auth_offers_no_bind_channel(monkeypatch, tmp_path):
    import test_ble_pop as tbp

    from services.ble_gatt import CHAR_AUTH_UUID, BLEProvisioningServer

    service, _ = _service(monkeypatch, tmp_path, {})
    service.backend_info = lambda: INFO
    service.cloud_key = lambda: KEY
    service._open_ble_window()
    assert tbp._BLE.instances[-1].on_auth is None
    server = BLEProvisioningServer("n", {}, on_credentials=lambda s, p: None)
    assert CHAR_AUTH_UUID not in [uuid for uuid, _ in server.gatt_characteristics()]
    phone = PhoneBind(pop.SessionKeys(b"\1" * 32, b"\2" * 32, b"T"))
    assert server.handle_auth_write(phone.message({"t": "attest", "challenge": CHALLENGE})) == b"{}"


# ---------------------------------------------------------------------- uplink: backend binding
class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body, self.headers = status, body, {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(str(self.status_code), response=self)


class _Backend:
    """Answers ingest like cloud/app.py: signs the backend id for the request's nonce."""

    def __init__(self, backend_id="bk_aaaaaaaaaaaa", key=KEY, status=200, sign=True):
        self.backend_id, self.key, self.status, self.sign = backend_id, key, status, sign

    def post(self, url, json=None, data=None, headers=None, **_):
        headers = headers or {}
        if "X-SD-Auth" in headers:
            nonce = a.parse_request_header(headers["X-SD-Auth"]).nonce
        else:
            nonce = headers.get("X-SD-Nonce")
        body = {"ok": True, "stored": 0, "command": None}
        if self.sign and nonce:
            body["backend_auth"] = a.sign_backend_id(a.DeviceKey(self.key), request_nonce=nonce,
                                                     backend_id=self.backend_id)
            body["backend_id"] = self.backend_id
        return _Resp(self.status, body)


def _uplink(tmp_path, backend, **cfg):
    up = CloudUplink({"base_url": "https://backend.example", "device_key": KEY, "poll_interval_s": 0,
                      "binding_path": str(tmp_path / "data" / "backend_binding.json"), **cfg})
    up._requests = backend
    up.set_health({"device_id": DEVICE})
    return up


@pytest.mark.parametrize("mode", ["permissive", "required"])
def test_recorded_after_a_signed_2xx_exchange(tmp_path, capsys, mode):
    up = _uplink(tmp_path, _Backend(), command_auth=mode)
    assert up.backend_binding() is None
    up.sync_once()
    path = tmp_path / "data" / "backend_binding.json"
    doc = json.loads(path.read_text())
    assert doc["v"] == 1 and doc["url"] == "https://backend.example" and doc["id"] == "bk_aaaaaaaaaaaa"
    assert isinstance(doc["seen_at"], int)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert up.backend_binding()["id"] == "bk_aaaaaaaaaaaa"
    assert read_backend_binding(path) == doc
    out = capsys.readouterr().out
    assert KEY not in out and "bk_aaaaaaaaaaaa" in out


def test_not_recorded_from_an_unauthenticated_answer(tmp_path):
    path = tmp_path / "data" / "backend_binding.json"
    for backend, cfg in (
        (_Backend(sign=False), {}),                         # 2xx, nothing signed
        (_Backend(key="dk_" + "77" * 24), {}),               # signed by someone else's key
        (_Backend(status=401), {}),                          # refused
        (_Backend(), {"command_auth": "off"}),               # legacy device: no nonce, nothing to verify with
    ):
        up = _uplink(tmp_path, backend, **cfg)
        up.sync_once()
        assert up.backend_binding() is None and not path.exists(), (backend.__dict__, cfg)


def test_a_replayed_signature_for_another_request_is_ignored(tmp_path):
    captured = {}

    class Replay(_Backend):
        def post(self, url, json=None, data=None, headers=None, **kw):
            resp = super().post(url, json=json, data=data, headers=headers, **kw)
            if "old" in captured:
                resp._body["backend_auth"] = captured["old"]
                resp._body["backend_id"] = captured["old"]["id"]
            return resp

    first = _uplink(tmp_path, _Backend(backend_id="bk_111111111111"))
    first.sync_once()
    captured["old"] = a.sign_backend_id(a.DeviceKey(KEY), request_nonce="2" * 32, backend_id="bk_999999999999")
    up = _uplink(tmp_path, Replay())
    up.sync_once()
    assert up.backend_binding()["id"] == "bk_111111111111"


def test_an_id_change_is_recorded_and_logged(tmp_path, capsys):
    backend = _Backend(backend_id="bk_aaaaaaaaaaaa")
    up = _uplink(tmp_path, backend)
    up.sync_once()
    capsys.readouterr()
    up.sync_once()
    assert "backend" not in capsys.readouterr().out, "an unchanged id is neither rewritten nor re-logged"
    backend.backend_id = "bk_bbbbbbbbbbbb"
    up.sync_once()
    out = capsys.readouterr().out
    assert "backend_id_changed bk_aaaaaaaaaaaa -> bk_bbbbbbbbbbbb" in out and KEY not in out
    assert json.loads((tmp_path / "data" / "backend_binding.json").read_text())["id"] == "bk_bbbbbbbbbbbb"
    # A restarted uplink starts from the file.
    again = _uplink(tmp_path, _Backend(sign=False))
    assert again.backend_binding()["id"] == "bk_bbbbbbbbbbbb"


def test_a_binding_for_another_url_is_not_reported(tmp_path):
    up = _uplink(tmp_path, _Backend())
    up.sync_once()
    moved = CloudUplink({"base_url": "https://elsewhere.example", "device_key": KEY,
                         "binding_path": str(tmp_path / "data" / "backend_binding.json")})
    assert moved.backend_binding() is None


@pytest.mark.parametrize("content", ["", "{", "[]", '{"v":2,"url":"u","id":"i"}', '{"v":1,"url":3,"id":"i"}'])
def test_a_damaged_binding_file_reads_as_none(tmp_path, content):
    path = tmp_path / "b.json"
    path.write_text(content)
    assert read_backend_binding(path) is None


def test_runtime_backend_info_shape():
    from services.runtime import _backend_info

    up = types.SimpleNamespace(backend_binding=lambda: {"v": 1, "url": "https://b", "id": "bk_1", "seen_at": 5})
    assert _backend_info(up, "https://b/") == {"url": "https://b", "backend_id": "bk_1", "seen_at": 5}
    none = types.SimpleNamespace(backend_binding=lambda: None)
    assert _backend_info(none, "") == {"url": None, "backend_id": None, "seen_at": None}
