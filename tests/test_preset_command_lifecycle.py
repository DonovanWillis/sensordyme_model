"""The backend's lifecycle for a named-mode request (cloud/app.py, WP5).

A mode request used to be a bare desired_preset with no age and no outcome:
one the device could not apply (driver_safety with every setting spelled out:
154 characters against the uplink's 128) was re-sent on every poll for ever,
and the app's spinner re-armed itself from it. These tests pin the lifecycle:
pending -> confirmed | refused | timed_out | superseded, the minimal encoding
and length refusal at the door, the withdrawal endpoint, the convergence of a
stale row stored before any of this existed, and the constant-time device-key
check that rides along in the same file.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import types

import pytest

pytest.importorskip("fastapi")
import requests
from fastapi.testclient import TestClient

from core import command_auth as sd_auth
from core.presets import effective_settings, load_presets, same_preset
from core.uplink import CloudUplink

KEY = "dk_" + "5a" * 24  # long enough for a key id: the constant-time path
LEGACY_KEY = "dk_short"  # under 16 bytes: no key id, the legacy lookup
DEVICE = {"X-Device-Key": KEY}
#: What production stored and never delivered (the audit's device 1 row).
STUCK = ("driver_safety@distraction_seconds=3,drowsy_seconds=2,enable_hands=true,eyes_down_seconds=2.5,"
         "glance_min_count=5,perclos_threshold=0.15,phone_use_seconds=2")


class _Requests:
    """requests.post over a TestClient, so the real CloudUplink talks to the real app."""

    def __init__(self, client):
        self.client = client

    def post(self, url, json=None, data=None, headers=None, **_kwargs):
        path = "/" + url.split("://", 1)[-1].split("/", 1)[1]
        resp = (self.client.post(path, content=data, headers=headers) if data is not None
                else self.client.post(path, json=json, headers=headers))

        def raise_for_status():
            if resp.status_code >= 400:
                raise requests.HTTPError(str(resp.status_code), response=resp)
        return types.SimpleNamespace(status_code=resp.status_code, json=resp.json,
                                     raise_for_status=raise_for_status, headers=resp.headers)


@pytest.fixture()
def backend(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSORDYME_AI_PROVIDER", "unavailable")
    monkeypatch.setenv("SENSORDYME_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("SENSORDYME_JWT_SECRET_FILE", str(tmp_path / ".jwt_secret"))
    monkeypatch.setenv("SENSORDYME_BACKEND_ID_FILE", str(tmp_path / ".backend_id"))
    monkeypatch.setenv("SENSORDYME_MDNS", "0")
    monkeypatch.setenv("SENSORDYME_DEVICE_AUTH", "permissive")
    monkeypatch.delenv("SENSORDYME_JWT_SECRET", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for mod in ("cloud.app", "cloud", "cloud.ratelimit"):
        sys.modules.pop(mod, None)
    app = importlib.import_module("cloud.app")
    app.gate.reset()
    client = TestClient(app.app, raise_server_exceptions=False)
    with app.db() as conn:  # the way older tools insert: no auth_kid yet
        conn.execute("INSERT INTO devices (name, claim_code, device_key, created_at) VALUES (?, ?, ?, ?)",
                     ("Unit", "AA-BB-CC", KEY, time.time()))
        conn.execute("INSERT INTO devices (name, claim_code, device_key, created_at) VALUES (?, ?, ?, ?)",
                     ("Old unit", "DD-EE-FF", LEGACY_KEY, time.time()))
    token = client.post("/v1/signup", json={"email": "o@example.com", "password": "password1"}).json()["token"]
    auth = {"Authorization": f"Bearer {token}"}
    assert client.post("/v1/devices/claim", json={"claim_code": "AA-BB-CC"}, headers=auth).status_code == 200
    return types.SimpleNamespace(app=app, client=client, auth=auth)


def _ingest(b, active="elderly_monitoring", monitoring=None, headers=DEVICE):
    body = {"events": [], "active_preset": active}
    if monitoring is not None:
        body["monitoring"] = monitoring
    resp = b.client.post("/v1/ingest", json=body, headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()["command"] or {}


def _request(b, preset, settings=None, expect=200):
    body = {"preset": preset}
    if settings is not None:
        body["settings"] = settings
    resp = b.client.post("/v1/devices/1/preset", json=body, headers=b.auth)
    assert resp.status_code == expect, resp.text
    return resp.json()


def _device(b):
    devices = b.client.get("/v1/devices", headers=b.auth).json()["devices"]
    return next(d for d in devices if d["id"] == 1)


def _row(b):
    with b.app.db() as conn:
        return conn.execute("SELECT desired_preset, preset_rejection, preset_command FROM devices WHERE id = 1"
                            ).fetchone()


def _age_request(b, seconds):
    """Make the stored request `seconds` older (the backend's clock is not faked)."""
    with b.app.db() as conn:
        record = json.loads(conn.execute("SELECT preset_command FROM devices WHERE id = 1").fetchone()[0])
        for key in ("requested_at", "acked_at"):
            if record.get(key) is not None:
                record[key] -= seconds
        conn.execute("UPDATE devices SET preset_command = ? WHERE id = 1", (json.dumps(record),))


def _switch(target, source, switched_at, state="active", code=None):
    return {"active": False, "preset_switch": {"target": target, "source": source, "state": state,
                                               "switched_at": switched_at, "code": code}}


# ------------------------------------------------------------------ every mode reaches the device
def _every_mode():
    for base, preset in load_presets().items():
        yield base, None
        for variant in preset.get("variants") or {}:
            yield base, variant


@pytest.mark.parametrize(("base", "variant"), list(_every_mode()))
def test_every_mode_with_its_full_default_settings_reaches_the_device_and_confirms(backend, base, variant):
    """The app's sheet sends every setting, defaults included. Each catalog mode
    and variant must be stored short enough for the device's uplink to accept,
    delivered through the real CloudUplink, and confirmed once reported."""
    preset = load_presets()[base]
    name = f"{base}:{variant}" if variant else base
    settings = effective_settings(preset, variant)
    response = _request(backend, name, settings=settings)
    stored = response["desired_preset"]
    assert stored == name, "values equal to the defaults are left out of the command"
    command = response["preset_command"]
    assert command["outcome"] == "pending" and command["target"] == stored
    assert command["timeout_s"] == backend.app.PRESET_ACK_TIMEOUT_S

    uplink = CloudUplink({"base_url": "http://localhost:8787", "device_key": KEY, "poll_interval_s": 0})
    uplink._requests = _Requests(backend.client)
    uplink.set_active_preset("some_other_mode_running_now")
    uplink.sync_once()
    assert uplink.connected
    assert uplink.pop_pending_preset() == stored, "the device's uplink accepted the command"
    assert uplink.pop_pending_preset_rejection() is None

    assert "set_preset" not in _ingest(backend, active=stored)
    device = _device(backend)
    assert device["desired_preset"] is None
    assert device["preset_command"]["outcome"] == "confirmed"
    assert device["preset_command"]["resolved_at"] is not None
    assert device["status"]["preset_rejection"] is None


def test_a_changed_setting_is_kept_and_only_it(backend):
    _ingest(backend, monitoring={"active": False, "features": ["preset_settings"]})
    preset = load_presets()["driver_safety"]
    settings = effective_settings(preset, None)
    key = next(k for k, v in settings.items() if isinstance(v, bool))
    settings[key] = not settings[key]
    stored = _request(backend, "driver_safety", settings=settings)["desired_preset"]
    assert stored == f"driver_safety@{key}={'true' if settings[key] else 'false'}"
    assert _ingest(backend)["set_preset"] == stored


def test_a_command_longer_than_the_device_limit_is_refused_not_stored(backend, monkeypatch):
    monkeypatch.setattr(backend.app, "MAX_PRESET_COMMAND_LEN", 20)
    settings = effective_settings(load_presets()["driver_safety"], None)
    key = next(k for k, v in settings.items() if isinstance(v, bool))
    settings[key] = not settings[key]
    resp = backend.client.post("/v1/devices/1/preset", json={"preset": "driver_safety", "settings": settings},
                               headers=backend.auth)
    assert resp.status_code == 400 and resp.json()["code"] == "preset_too_long"
    assert _row(backend)["desired_preset"] is None, "nothing stored, nothing re-sent"


# ------------------------------------------------------------------ timed_out
def test_no_acknowledgement_within_the_timeout_times_out_and_is_never_sent_again(backend):
    _ingest(backend)
    _request(backend, "security_monitoring")
    assert _ingest(backend)["set_preset"] == "security_monitoring", "delivered while pending"
    _age_request(backend, backend.app.PRESET_ACK_TIMEOUT_S + 1)

    # The app sees it at once, before the device polls again.
    device = _device(backend)
    assert device["preset_command"]["outcome"] == "timed_out"
    assert device["preset_command"]["delivering"] is False
    assert device["desired_preset"] is None, "no phantom 'switching' for a request that will not be sent"

    assert "set_preset" not in _ingest(backend)
    row = _row(backend)
    assert row["desired_preset"] is None
    assert json.loads(row["preset_rejection"])["code"] == "timed_out"
    assert json.loads(row["preset_command"])["outcome"] == "timed_out"
    assert _device(backend)["status"]["preset_rejection"]["code"] == "timed_out"
    assert "set_preset" not in _ingest(backend), "still not re-sent"


def test_a_stale_desired_preset_stored_before_tracking_converges_to_timed_out(backend):
    """The production row: 154 characters, no record, re-sent every poll for ever."""
    _ingest(backend)
    with backend.app.db() as conn:
        conn.execute("UPDATE devices SET desired_preset = ?, preset_command = NULL WHERE id = 1", (STUCK,))
    assert "set_preset" not in _ingest(backend), "never delivered late over today's mode"
    row = _row(backend)
    assert row["desired_preset"] is None
    assert json.loads(row["preset_rejection"])["code"] == "timed_out"
    command = _device(backend)["preset_command"]
    assert command["outcome"] == "timed_out" and command["target"] == STUCK
    # And a new request starts cleanly.
    assert _request(backend, "driver_safety")["preset_command"]["outcome"] == "pending"
    assert _row(backend)["preset_rejection"] is None
    assert _ingest(backend)["set_preset"] == "driver_safety"


def test_a_device_reporting_it_is_applying_the_mode_gets_a_fresh_window(backend):
    _ingest(backend)
    _request(backend, "baby_monitoring")
    _ingest(backend, monitoring=_switch("baby_monitoring", "cloud", 50.0, state="applying"))
    _age_request(backend, backend.app.PRESET_ACK_TIMEOUT_S + 1)  # requested long ago ...
    with backend.app.db() as conn:  # ... but acknowledged just now
        record = json.loads(conn.execute("SELECT preset_command FROM devices WHERE id = 1").fetchone()[0])
        record["acked_at"] = time.time()
        conn.execute("UPDATE devices SET preset_command = ? WHERE id = 1", (json.dumps(record),))
    assert _ingest(backend, monitoring=_switch("baby_monitoring", "cloud", 50.0, state="applying"))[
        "set_preset"] == "baby_monitoring"
    assert _device(backend)["preset_command"]["outcome"] == "pending"
    _ingest(backend, active="baby_monitoring", monitoring=_switch("baby_monitoring", "cloud", 50.0))
    assert _device(backend)["preset_command"]["outcome"] == "confirmed"


def test_the_applying_report_records_the_acknowledgement(backend):
    _ingest(backend)
    _request(backend, "baby_monitoring")
    assert _device(backend)["preset_command"]["acked_at"] is None
    _ingest(backend, monitoring=_switch("baby_monitoring", "cloud", 50.0, state="applying"))
    command = _device(backend)["preset_command"]
    assert command["acked_at"] is not None and command["outcome"] == "pending"
    assert command["deadline_at"] == pytest.approx(command["acked_at"] + command["timeout_s"])


# ------------------------------------------------------------------ superseded
def test_a_mode_chosen_on_the_device_after_the_request_supersedes_it(backend):
    earlier_local = _switch("elderly_monitoring", "local", 100.0)
    _ingest(backend, monitoring=earlier_local)
    _request(backend, "driver_safety")
    # The switch the device had already reported is not an answer to this request,
    # and neither is the same switch progressing.
    assert _ingest(backend, monitoring=earlier_local)["set_preset"] == "driver_safety"
    assert _ingest(backend, monitoring=_switch("elderly_monitoring", "local", 100.0, state="degraded"))[
        "set_preset"] == "driver_safety"
    # A NEW local choice wins: the cloud stops fighting it.
    command = _ingest(backend, active="security_monitoring",
                      monitoring=_switch("security_monitoring", "local", 200.0))
    assert "set_preset" not in command
    row = _row(backend)
    assert row["desired_preset"] is None
    assert row["preset_rejection"] is None, "superseded is not a refusal"
    preset_command = _device(backend)["preset_command"]
    assert preset_command["outcome"] == "superseded" and preset_command["code"] == "local_switch"
    assert "set_preset" not in _ingest(backend, active="security_monitoring",
                                       monitoring=_switch("security_monitoring", "local", 200.0))


def test_a_dashboard_switch_supersedes_but_a_cloud_one_does_not(backend):
    _ingest(backend)
    _request(backend, "driver_safety")
    other_cloud = _switch("security_monitoring", "cloud", 10.0)
    assert _ingest(backend, monitoring=other_cloud)["set_preset"] == "driver_safety"
    assert "set_preset" not in _ingest(backend, monitoring=_switch("security_monitoring", "dashboard", 11.0))
    assert _device(backend)["preset_command"]["outcome"] == "superseded"


# ------------------------------------------------------------------ refused
def test_a_switch_the_device_reports_failed_is_refused_with_its_code(backend):
    _ingest(backend)
    _request(backend, "security_monitoring")
    command = _ingest(backend, monitoring=_switch("security_monitoring", "cloud", 5.0, state="failed",
                                                  code="detector_unavailable"))
    assert "set_preset" not in command
    assert _device(backend)["preset_command"]["outcome"] == "refused"
    assert json.loads(_row(backend)["preset_rejection"])["code"] == "detector_unavailable"


def test_a_device_refusal_latches_refused(backend):
    _ingest(backend)
    _request(backend, "security_monitoring")
    refusal = {"active": False, "last_rejection": {"kind": "preset", "subject": "security_monitoring",
                                                   "code": "malformed_command", "reasons": ["too long"]}}
    _ingest(backend, monitoring=refusal)  # stored; judged on this poll or the next
    _ingest(backend, monitoring=refusal)
    command = _device(backend)["preset_command"]
    assert command["outcome"] == "refused" and command["code"] == "malformed_command"


# ------------------------------------------------------------------ withdrawal
def test_the_app_can_withdraw_a_pending_request(backend):
    _ingest(backend)
    command_id = _request(backend, "driver_safety")["preset_command"]["id"]
    resp = backend.client.delete("/v1/devices/1/preset/pending", headers=backend.auth)
    assert resp.status_code == 200 and resp.json()["withdrawn"] is True
    assert resp.json()["preset_command"]["outcome"] == "superseded"
    assert resp.json()["preset_command"]["code"] == "withdrawn"
    assert resp.json()["preset_command"]["id"] == command_id
    assert "set_preset" not in _ingest(backend)
    assert _row(backend)["preset_rejection"] is None
    again = backend.client.delete("/v1/devices/1/preset/pending", headers=backend.auth)
    assert again.status_code == 200 and again.json()["withdrawn"] is False


def test_withdrawing_a_named_request_leaves_a_newer_one(backend):
    _ingest(backend)
    old_id = _request(backend, "driver_safety")["preset_command"]["id"]
    _request(backend, "security_monitoring")
    resp = backend.client.delete(f"/v1/devices/1/preset/pending?command_id={old_id}", headers=backend.auth)
    assert resp.status_code == 409 and resp.json()["code"] == "preset_command_mismatch"
    assert _ingest(backend)["set_preset"] == "security_monitoring"


def test_only_the_owner_can_withdraw(backend):
    token = backend.client.post("/v1/signup", json={"email": "x@example.com", "password": "password1"}
                                ).json()["token"]
    _request(backend, "driver_safety")
    resp = backend.client.delete("/v1/devices/1/preset/pending", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 404
    assert backend.client.delete("/v1/devices/1/preset/pending").status_code == 401
    assert _row(backend)["desired_preset"] == "driver_safety"


def test_activating_ai_custom_supersedes_a_pending_mode(backend):
    _ingest(backend)
    _request(backend, "driver_safety")
    assert _request(backend, "")["desired_preset"] == ""
    assert _device(backend)["preset_command"]["outcome"] == "superseded"
    assert _device(backend)["preset_command"]["code"] == "ai_custom"


def test_the_presets_endpoint_carries_the_request(backend):
    _ingest(backend)
    _request(backend, "driver_safety")
    body = backend.client.get("/v1/devices/1/presets", headers=backend.auth).json()
    assert body["preset_command"]["target"] == "driver_safety"
    assert body["preset_command"]["outcome"] == "pending"


def test_the_outcomes_are_the_documented_set(backend):
    assert backend.app.PRESET_OUTCOMES == ("pending", "confirmed", "refused", "timed_out", "superseded")
    assert same_preset("driver_safety", "driver_safety")


# ------------------------------------------------------------------ constant-time device key
def test_a_long_bearer_key_is_found_by_its_id_and_compared_in_constant_time(backend, monkeypatch):
    seen = []
    real = backend.app.hmac.compare_digest

    def spy(a, b):
        seen.append((a, b))
        return real(a, b)
    monkeypatch.setattr(backend.app.hmac, "compare_digest", spy)
    assert backend.client.post("/v1/ingest", json={"events": []}, headers=DEVICE).status_code == 200
    assert (KEY.encode(), KEY.encode()) in seen
    with backend.app.db() as conn:
        assert conn.execute("SELECT auth_kid FROM devices WHERE id = 1").fetchone()[0] == sd_auth.key_id(KEY)


def test_a_wrong_long_key_and_an_empty_key_are_refused(backend):
    wrong = KEY[:-2] + "00"
    assert backend.client.post("/v1/ingest", json={"events": []},
                               headers={"X-Device-Key": wrong}).status_code == 401
    assert backend.client.post("/v1/ingest", json={"events": []}).status_code == 401


def test_a_short_legacy_key_still_authenticates(backend):
    resp = backend.client.post("/v1/ingest", json={"events": []}, headers={"X-Device-Key": LEGACY_KEY})
    assert resp.status_code == 200
