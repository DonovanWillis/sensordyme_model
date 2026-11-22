"""How the uplink takes a set_preset from the backend (core/uplink.py, WP2).

The device used to drop any preset name over 128 characters with only a log
line, so a long `mode:variant@key=value,...` command never applied and the
backend re-sent it for ever. It now accepts up to the shared limit
(core/presets.MAX_PRESET_COMMAND_LEN) and reports anything it refuses as a
rejection the runtime can record. It also exposes its sd-auth-v1 state.
"""

from __future__ import annotations

import types

import pytest

from core import command_auth as a
from core.presets import MAX_PRESET_COMMAND_LEN
from core.uplink import CloudUplink

KEY = "dk_" + "55" * 24
HEALTH = {"device_id": "SD-0A1B2C3D", "state": "ok"}


def _uplink(command, **cloud):
    uplink = CloudUplink({"base_url": "https://backend.example", "device_key": KEY,
                          "poll_interval_s": 0, "command_auth": "off", **cloud})

    def post(url, json=None, data=None, headers=None, **_kwargs):
        body = command() if callable(command) else {"command": command}
        return types.SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: body)

    uplink._requests = types.SimpleNamespace(post=post)
    uplink.set_health(HEALTH)
    return uplink


def _name(length: int) -> str:
    head = "baby_monitoring:night@"
    return head + "x" * (length - len(head))


@pytest.mark.parametrize("length", [154, 166, 200, MAX_PRESET_COMMAND_LEN])
def test_long_preset_names_up_to_the_shared_limit_reach_the_main_loop(length):
    name = _name(length)
    uplink = _uplink({"set_preset": name})
    uplink.sync_once()
    assert uplink.pop_pending_preset() == name
    assert uplink.pop_pending_preset_rejection() is None


def test_a_name_over_the_limit_is_refused_as_a_malformed_command(capsys):
    name = _name(MAX_PRESET_COMMAND_LEN + 1)
    uplink = _uplink({"set_preset": name})
    uplink.sync_once()
    assert uplink.pop_pending_preset() is None
    rejection = uplink.pop_pending_preset_rejection()
    assert rejection is not None
    assert rejection["kind"] == "preset"
    assert rejection["code"] == "malformed_command"
    assert rejection["subject"] == name[:64]
    assert str(MAX_PRESET_COMMAND_LEN) in rejection["reason"]
    # Popped once: not reported again until another bad command arrives.
    assert uplink.pop_pending_preset_rejection() is None
    assert "malformed set_preset" in capsys.readouterr().out


@pytest.mark.parametrize("value", [42, ["baby_monitoring"], {"name": "x"}, False])
def test_a_non_string_preset_is_refused_without_a_subject(value):
    uplink = _uplink({"set_preset": value})
    uplink.sync_once()
    assert uplink.pop_pending_preset() is None
    rejection = uplink.pop_pending_preset_rejection()
    assert rejection == {"kind": "preset", "subject": None, "code": "malformed_command",
                         "reason": rejection["reason"]}
    assert type(value).__name__ in rejection["reason"]


@pytest.mark.parametrize("command", [{}, {"set_preset": None}, {"set_preset": ""}])
def test_no_preset_or_an_empty_one_is_neither_applied_nor_refused(command):
    uplink = _uplink(command)
    uplink.sync_once()
    assert uplink.pop_pending_preset() is None
    assert uplink.pop_pending_preset_rejection() is None


def test_a_valid_command_supersedes_an_unreported_refusal():
    replies = iter([{"command": {"set_preset": 7}}, {"command": {"set_preset": "occupancy"}}])
    uplink = _uplink(lambda: next(replies))
    uplink.sync_once()
    uplink.sync_once()
    assert uplink.pop_pending_preset() == "occupancy"
    assert uplink.pop_pending_preset_rejection() is None


def test_other_short_text_keeps_its_own_limit():
    # The protection command id is still clipped to 128 characters.
    uplink = _uplink({"set_protection": {"action": "stop", "confirm": True, "id": "i" * 300}})
    uplink.sync_once()
    assert len(uplink.pop_pending_protection()["id"]) == 128


# ------------------------------------------------------------ command_auth state

def test_command_auth_state_reports_mode_and_no_refusals_at_start():
    for mode in ("off", "permissive", "required"):
        uplink = _uplink({}, command_auth=mode)
        assert uplink.command_auth_state() == {"mode": mode, "rejections": 0, "last_reason": None}


def test_command_auth_state_counts_refusals_and_keeps_the_last_reason():
    uplink = _uplink({"set_protection": {"action": "stop", "confirm": True, "id": "p1"}},
                     command_auth="required")
    uplink.sync_once()
    state = uplink.command_auth_state()
    assert state == {"mode": "required", "rejections": 1, "last_reason": "missing_signature"}
    assert uplink.pop_pending_protection() is None


def test_last_reason_survives_a_later_verified_command():
    command = {"set_preset": "occupancy"}
    replies = []

    uplink = CloudUplink({"base_url": "https://backend.example", "device_key": KEY,
                          "poll_interval_s": 0, "command_auth": "required"})

    def post(url, json=None, data=None, headers=None, **_kwargs):
        nonce = a.parse_request_header(headers["X-SD-Auth"]).nonce
        if not replies:
            body = {"command": command}  # unsigned: refused
        else:
            envelope = a.sign_command(a.DeviceKey(KEY), command, device="SD-0A1B2C3D", request_nonce=nonce)
            body = {"command": command, "command_auth": envelope}
        replies.append(body)
        return types.SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: body)

    uplink._requests = types.SimpleNamespace(post=post)
    uplink.set_health(HEALTH)
    uplink.sync_once()
    assert uplink.pop_pending_preset() is None
    uplink.sync_once()
    assert uplink.pop_pending_preset() == "occupancy"
    assert uplink.command_auth_state() == {"mode": "required", "rejections": 1,
                                           "last_reason": "missing_signature"}


def test_command_auth_state_holds_no_secret():
    uplink = _uplink({}, command_auth="required")
    assert KEY not in repr(uplink.command_auth_state())
