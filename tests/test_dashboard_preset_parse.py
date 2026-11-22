"""WP6: the dashboard's local preset path parses names like the runtime does,
and /api/presets says per preset whether it could run here (static facts)."""

import json
import urllib.error
import urllib.request

import pytest

from core import dashboard as dash
from core.dashboard import DashboardServer, preset_readiness
from core.presets import MAX_PRESET_COMMAND_LEN, load_presets

CATALOG = load_presets()
ALL_KINDS_OK = {k: {"available": True, "reason": None, "basis": "test"} for k in ("objects", "pose", "face", "hands")}


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310 - local test server URL
        return json.loads(resp.read())


def _post(url, payload):
    req = urllib.request.Request(  # noqa: S310 - local test server URL
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310 - local test server URL
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


@pytest.fixture
def server():
    srv = DashboardServer(host="127.0.0.1", port=0, presets=CATALOG, active_preset="elderly_monitoring")
    url = srv.start()
    try:
        yield srv, url
    finally:
        srv.close()


@pytest.mark.parametrize("name", [
    "driver_safety@drowsy_seconds=2",
    "driver_safety:strict@drowsy_seconds=2.5",
    "driver_safety:strict",
    "driver_safety",
])
def test_settings_bearing_names_are_queued(server, name):
    srv, url = server
    status, body = _post(url + "/api/preset", {"preset": name})
    assert status == 202, body
    assert body["switching_to"] == name
    assert srv.pop_pending_preset() == name


@pytest.mark.parametrize(("name", "fragment"), [
    ("nope", "unknown preset"),
    ("nope@drowsy_seconds=2", "unknown preset"),
    ("", "unknown preset"),
    ("driver_safety:no_such_variant", "no variant"),
    ("driver_safety@not_a_setting=1", "not a setting"),
    ("driver_safety@drowsy_seconds=99", "invalid preset"),
    ("driver_safety@" + "x" * MAX_PRESET_COMMAND_LEN, "longer than"),
])
def test_bad_names_are_refused_with_a_reason(server, name, fragment):
    srv, url = server
    status, body = _post(url + "/api/preset", {"preset": name})
    assert status == 400
    assert fragment in body["error"]
    assert srv.pop_pending_preset() is None  # nothing was queued


def test_role_guard_still_applies_to_settings_names(server):
    srv, url = server
    srv.preset_guard = lambda name: "role forbids it" if name.startswith("driver_safety") else None
    status, body = _post(url + "/api/preset", {"preset": "driver_safety@drowsy_seconds=2"})
    assert status == 409 and body["refused"] is True
    assert srv.pop_pending_preset() is None


def test_presets_lists_readiness_for_every_catalog_preset(server):
    _srv, url = server
    state = _get(url + "/api/presets")
    names = {p["name"] for p in state["presets"]}
    assert names == set(CATALOG)
    assert len(names) == 6
    for entry in state["presets"]:
        r = entry["readiness"]
        assert set(r) == {"available", "state", "reason", "missing", "unchecked"}
        assert r["state"] in {"active", "not_running", "unavailable", "refused"}
        assert r["available"] == (r["state"] in {"active", "not_running"})
        if r["state"] == "unavailable":
            assert r["reason"]
        # Shared or runtime-only kinds are never claimed available.
        assert "camera" in r["unchecked"] and "inference" in r["unchecked"]
    by = {p["name"]: p for p in state["presets"]}
    assert by["elderly_monitoring"]["active"] is True
    assert by["elderly_monitoring"]["readiness"]["state"] == "active"
    # Existing fields are unchanged (additive contract).
    assert {"name", "title", "description", "module", "active", "variants"} <= set(by["driver_safety"])


def test_active_with_settings_suffix_is_recognised():
    srv = DashboardServer(host="127.0.0.1", port=0, presets=CATALOG, active_preset="driver_safety@drowsy_seconds=2")
    state = srv.presets_state()
    by = {p["name"]: p for p in state["presets"]}
    assert by["driver_safety"]["active"] is True
    assert by["driver_safety"]["readiness"]["state"] == "active"


def test_role_refusal_shows_as_refused():
    srv = DashboardServer(host="127.0.0.1", port=0, presets=CATALOG, active_preset="elderly_monitoring")
    srv.preset_guard = lambda name: "this device's role needs fall alerts" if name == "occupancy" else None
    r = {p["name"]: p["readiness"] for p in srv.presets_state()["presets"]}
    assert r["occupancy"] == {**r["occupancy"], "available": False, "state": "refused",
                              "reason": "this device's role needs fall alerts"}


def test_not_running_vs_unavailable():
    preset = CATALOG["occupancy"]  # requires objects
    ok = preset_readiness("occupancy", preset, CATALOG, active=False, facts=ALL_KINDS_OK)
    assert ok["state"] == "not_running" and ok["available"] is True and ok["reason"] is None

    facts = {**ALL_KINDS_OK, "objects": {"available": False, "reason": "no backend", "basis": None}}
    bad = preset_readiness("occupancy", preset, CATALOG, active=False, facts=facts)
    assert bad["state"] == "unavailable" and bad["available"] is False
    assert bad["missing"] == ["objects"] and "no backend" in bad["reason"]

    # Running: active wins, even when a static fact disagrees (live health is /api/health's).
    running = preset_readiness("occupancy", preset, CATALOG, active=True, facts=facts)
    assert running["state"] == "active" and running["available"] is True


def test_optional_capability_does_not_make_unavailable():
    preset = CATALOG["driver_safety"]  # objects/hands optional, face required
    facts = {**ALL_KINDS_OK, "objects": {"available": False, "reason": "x", "basis": None},
             "hands": {"available": False, "reason": "x", "basis": None}}
    assert preset_readiness("driver_safety", preset, CATALOG, active=False, facts=facts)["state"] == "not_running"
    facts["face"] = {"available": False, "reason": "mediapipe is not installed", "basis": None}
    r = preset_readiness("driver_safety", preset, CATALOG, active=False, facts=facts)
    assert r["state"] == "unavailable" and r["missing"] == ["face"]


def test_unknown_probe_result_is_unchecked_not_unavailable():
    facts = {**ALL_KINDS_OK, "objects": {"available": None, "reason": "could not be checked", "basis": None}}
    r = preset_readiness("occupancy", CATALOG["occupancy"], CATALOG, active=False, facts=facts)
    assert r["state"] == "not_running" and "objects" in r["unchecked"]


def test_registry_that_does_not_describe_the_module_blocks():
    from core.model_registry import load_registry

    registry = load_registry()
    preset = {**CATALOG["occupancy"], "module": "no_such_module"}
    presets = {**CATALOG, "occupancy": preset}
    r = preset_readiness("occupancy", preset, presets, active=False, facts=ALL_KINDS_OK, registry=registry)
    assert r["state"] == "unavailable" and "no_such_module" in r["reason"]
    real = preset_readiness("occupancy", CATALOG["occupancy"], CATALOG, active=False, facts=ALL_KINDS_OK,
                            registry=registry)
    assert real["state"] == "not_running" and "registry" not in real["unchecked"]


def test_registry_integrity_refusal_blocks_mediapipe_kind(monkeypatch):
    from core import model_registry as mr

    monkeypatch.setattr(mr, "boot_artifact_faults", lambda: {"face": "face_landmark.tflite mismatch; refused"})
    monkeypatch.setattr(dash, "_module_present", lambda name: name == "mediapipe")
    facts = dash.static_capability_facts()
    assert facts["face"]["available"] is False and "refused by the model registry" in facts["face"]["reason"]
    assert facts["pose"]["available"] is True


def test_no_mediapipe_means_pose_unavailable(monkeypatch):
    from core import model_registry as mr

    monkeypatch.setattr(mr, "boot_artifact_faults", dict)
    monkeypatch.setattr(dash, "_module_present", lambda name: False)
    facts = dash.static_capability_facts()
    for kind in ("pose", "face", "hands"):
        assert facts[kind] == {"available": False, "reason": "mediapipe is not installed", "basis": None}


def test_objects_fact_without_any_backend(monkeypatch):
    from core import accel, detectors

    monkeypatch.setattr(detectors, "_model_cache", {})
    monkeypatch.setattr(accel, "_accel_cfg", {})
    monkeypatch.setattr(accel, "_hailo_failed_reason", None)
    monkeypatch.setattr(dash, "_module_present", lambda name: False)
    fact = dash._objects_fact()
    assert fact["available"] is False and "yolo_hef" in fact["reason"]
    monkeypatch.setattr(dash, "_module_present", lambda name: name == "ultralytics")
    assert dash._objects_fact() == {"available": True, "reason": None, "basis": "ultralytics (CPU)"}


def test_objects_fact_reports_accelerator_refusal(monkeypatch):
    from core import accel, detectors

    monkeypatch.setattr(detectors, "_model_cache", {})
    monkeypatch.setattr(accel, "_accel_cfg", {"yolo_hef": "/nonexistent.hef"})
    monkeypatch.setattr(accel, "_hailo_failed_reason", "sha256 mismatch; refused")
    monkeypatch.setattr(dash, "_module_present", lambda name: False)
    fact = dash._objects_fact()
    assert fact["available"] is False and "sha256 mismatch" in fact["reason"]


def test_facts_are_cached_between_requests(monkeypatch):
    calls = []
    monkeypatch.setattr(dash, "static_capability_facts", lambda: calls.append(1) or dict(ALL_KINDS_OK))
    srv = DashboardServer(host="127.0.0.1", port=0, presets=CATALOG, active_preset="elderly_monitoring")
    srv.presets_state()
    srv.presets_state()
    assert len(calls) == 1
