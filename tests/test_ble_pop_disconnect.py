"""QA D2: an interrupted pairing must not block a retry (services/ble_pop.py, ble_gatt.py).

A phone that proved the setup code and then lost the link left the device
PROVEN, answering every new hello `busy` until proven_ttl_s (120 s) ran out.
Now the disconnect of the phone holding the session ends it; a bystander's does
not; the wrong-code counter and lockout survive a disconnect.
"""

from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("cryptography")

from sd_bind_support import PhoneBind

from services import ble_pop as pop
from services.ble_gatt import BLEProvisioningServer
from services.ble_pop import Limits, PopAuthenticator, State

DEVICE = "SD-1A2B3C4D"
CODE = "ABCD-EFGH-JKMN"
PHONE, BYSTANDER = "/org/bluez/hci0/dev_AA", "/org/bluez/hci0/dev_BB"


def _send(auth, peer, **msg) -> dict:
    return json.loads(auth.handle(json.dumps(msg).encode(), peer).encode())


def _hello(auth, peer):
    na = os.urandom(16)
    return na, _send(auth, peer, op="hello", v=1, na=pop.b64e(na))


def _prove(auth, peer, code=CODE):
    na, challenge = _hello(auth, peer)
    assert challenge["op"] == "challenge", challenge
    keys = pop.session_keys(pop.derive_code_key(pop.normalize_setup_code(code), DEVICE), DEVICE, na,
                            pop._b64d(challenge["nd"], 16))
    return keys, _send(auth, peer, op="proof", tag=pop.b64e(pop.app_proof(keys)))


@pytest.fixture
def auth():
    a = PopAuthenticator(device_id=DEVICE, setup_code=CODE, limits=Limits(max_failures=3))
    a.start()
    return a


def test_the_proven_phone_disconnecting_allows_an_immediate_retry(auth):
    keys, proven = _prove(auth, PHONE)
    assert proven["op"] == "proven"
    assert _hello(auth, BYSTANDER)[1]["error"] == "busy"
    assert auth.disconnected(PHONE) is True
    assert auth.state is State.ADVERTISING and auth._session is None, "the session keys are dropped"
    # The old session's keys open nothing now.
    stale = PhoneBind(keys).message({"t": "backend?"})
    assert json.loads(auth.handle(stale, PHONE).encode())["error"] == "not_proven"
    _, retry = _prove(auth, PHONE)
    assert retry["op"] == "proven"


def test_a_bystander_disconnecting_does_not_end_the_session(auth):
    _prove(auth, PHONE)
    assert auth.disconnected(BYSTANDER) is False
    assert auth.disconnected(None) is False
    assert auth.state is State.PROVEN
    assert _hello(auth, BYSTANDER)[1]["error"] == "busy"


def test_a_disconnect_while_challenged_frees_the_window_too(auth):
    _hello(auth, PHONE)
    assert auth.state is State.CHALLENGED
    assert auth.disconnected(BYSTANDER) is False and auth.state is State.CHALLENGED
    assert auth.disconnected(PHONE) is True and auth.state is State.ADVERTISING


def test_a_disconnect_does_not_reset_the_wrong_code_count_or_lockout(auth):
    for _ in range(2):
        assert _prove(auth, PHONE, code="0000-0000-0000")[1]["error"] == "wrong_code"
        _hello(auth, PHONE)
        auth.disconnected(PHONE)
    assert auth._failures == 2, "a disconnect after a wrong code does not forgive it"
    assert _prove(auth, PHONE, code="0000-0000-0000")[1]["error"] == "wrong_code"
    assert auth.locked_for() > 0
    auth.disconnected(PHONE)
    assert _hello(auth, PHONE)[1]["error"] == "locked", "reconnecting is no way round the lockout"


def test_a_join_already_handed_over_runs_on(auth):
    keys, _ = _prove(auth, PHONE)
    iv = os.urandom(12)
    accepted = _send(auth, PHONE, op="creds", iv=pop.b64e(iv),
                     ct=pop.b64e(pop.seal_credentials(keys, "Home", "pass-phrase", iv)))
    assert accepted == {"op": "accepted"}
    assert auth.disconnected(PHONE) is False and auth.state is State.CREDENTIALS_RECEIVED
    auth.apply_result(True)
    assert auth.state is State.APPLIED
    assert auth.disconnected(PHONE) is True and auth.state is State.ADVERTISING


def test_a_transport_that_cannot_tell_phones_apart_still_recovers(auth):
    _prove(auth, None)
    assert auth.disconnected(PHONE) is False
    assert auth.disconnected(None) is True and auth.state is State.ADVERTISING


# ---------------------------------------------------------------------- GATT server + provisioning
def test_the_gatt_server_passes_the_writer_and_reports_disconnects():
    seen, gone = [], []
    server = BLEProvisioningServer("n", {}, on_credentials=lambda s, p: None,
                                   on_auth=lambda data, peer=None: seen.append(peer) or b"{}")
    server.gatt_write(pop_char(), b"{}", PHONE)
    server.handle_auth_write(b"{}")
    assert seen == [PHONE, None]
    server.handle_disconnect(PHONE)  # no handler: nothing happens
    server.on_disconnect = gone.append
    server.handle_disconnect(PHONE)
    assert gone == [PHONE]
    server.on_disconnect = lambda peer: 1 / 0
    server.handle_disconnect(PHONE)  # a failing handler never escapes into the GATT loop


def test_a_one_argument_auth_handler_still_works():
    server = BLEProvisioningServer("n", {}, on_credentials=lambda s, p: None, on_auth=lambda d: b'{"op":"x"}')
    assert server.handle_auth_write(b"{}") == b'{"op":"x"}'


def pop_char():
    from services.ble_gatt import CHAR_AUTH_UUID

    return CHAR_AUTH_UUID


def test_the_provisioning_service_ends_the_session_on_the_holders_disconnect(monkeypatch, tmp_path):
    import test_ble_pop as tbp

    pop.write_setup_code(str(tmp_path / "code"), CODE)
    service, _ = tbp._service(monkeypatch, tmp_path, {"auth": "pop"})
    service._open_ble_window()
    ble = tbp._BLE.instances[-1]
    assert ble.on_disconnect == service._on_ble_disconnect
    na = os.urandom(16)
    challenge = json.loads(ble.on_auth(json.dumps({"op": "hello", "v": 1, "na": pop.b64e(na)}).encode(), PHONE))
    keys = pop.session_keys(pop.derive_code_key("ABCDEFGHJKMN", DEVICE), DEVICE, na, pop._b64d(challenge["nd"], 16))
    ble.on_auth(json.dumps({"op": "proof", "tag": pop.b64e(pop.app_proof(keys))}).encode(), PHONE)
    assert service._pop.state is State.PROVEN
    ble.on_disconnect(BYSTANDER)
    assert service._pop.state is State.PROVEN
    ble.on_disconnect(PHONE)
    assert service._pop.state is State.ADVERTISING
    retry = json.loads(ble.on_auth(json.dumps({"op": "hello", "v": 1, "na": pop.b64e(na)}).encode(), PHONE))
    assert retry["op"] == "challenge"


def test_legacy_auth_registers_no_disconnect_handler(monkeypatch, tmp_path):
    import test_ble_pop as tbp

    service, _ = tbp._service(monkeypatch, tmp_path, {})
    service._open_ble_window()
    assert getattr(tbp._BLE.instances[-1], "on_disconnect", None) is None


# ---------------------------------------------------------------------- the virtual peripheral (sim/)
def test_the_virtual_peripheral_reports_a_dropped_link(auth):
    import base64
    import socket

    from services.ble_gatt import CHAR_AUTH_UUID
    from sim.ble_peripheral import SimulatedGattServer, VirtualPeripheral, _Central

    peripheral = VirtualPeripheral(device_id=DEVICE)
    server = SimulatedGattServer("n", {}, on_credentials=lambda s, p: None, on_auth=lambda d, peer=None: auth.handle(d, peer).encode(),
                                 peripheral=peripheral)
    server.on_disconnect = auth.disconnected
    server.start()
    sockets = []

    def central():
        a, b = socket.socketpair()
        sockets.extend((a, b))
        c = _Central(peripheral, a)
        peripheral.register(c)
        peripheral.handle(c, {"op": "connect"})
        return c

    def write(c, msg):
        value = base64.b64encode(json.dumps(msg).encode()).decode()
        peripheral.handle(c, {"op": "write", "char": CHAR_AUTH_UUID, "value": value, "seq": 1})
        return json.loads(server.gatt_read(CHAR_AUTH_UUID))

    try:
        phone, bystander = central(), central()
        na = os.urandom(16)
        challenge = write(phone, {"op": "hello", "v": 1, "na": pop.b64e(na)})
        keys = pop.session_keys(pop.derive_code_key(pop.normalize_setup_code(CODE), DEVICE), DEVICE, na,
                                pop._b64d(challenge["nd"], 16))
        assert write(phone, {"op": "proof", "tag": pop.b64e(pop.app_proof(keys))})["op"] == "proven"
        peripheral.handle(bystander, {"op": "disconnect"})
        assert auth.state is State.PROVEN, "a bystander leaving changes nothing"
        peripheral.handle(phone, {"op": "disconnect"})
        assert auth.state is State.ADVERTISING
        retry = central()
        assert write(retry, {"op": "hello", "v": 1, "na": pop.b64e(na)})["op"] == "challenge"
    finally:
        server.stop()
        for s in sockets:
            s.close()
