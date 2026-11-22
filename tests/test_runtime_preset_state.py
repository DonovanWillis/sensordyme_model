"""WP3: the device reports how a mode switch went, who asked, and honest accelerator text.

monitoring.preset_switch {target, state, source, switched_at, code} lets the
backend tell a switch a person made on the device (source local/dashboard) from
its own pending request, so it withdraws that request instead of re-sending it
and flipping the device back (A1-3 / A7-6). A set_preset the uplink refused
(WP2) reaches last_rejection, so the backend stops re-sending it. A Pose-only
mode never reads as "Hailo in use".
"""

from __future__ import annotations

import numpy as np
import pytest

from core import accel, detectors, device_health
from core.alerts import AlertManager
from core.events import Event
from core.logger import EventLogger
from modules.base import VisionModule, register_module
from services.runtime import DeviceRuntime


@register_module("preset_state_test_a")
class _ModuleA(VisionModule):
    name = "preset_state_test_a"

    def process(self, frame: np.ndarray) -> list[Event]:
        return []


@register_module("preset_state_test_b")
class _ModuleB(VisionModule):
    name = "preset_state_test_b"

    def process(self, frame: np.ndarray) -> list[Event]:
        return []


@register_module("preset_state_test_broken")
class _Broken(VisionModule):
    name = "preset_state_test_broken"

    def __init__(self, config):
        raise RuntimeError("model file missing")

    def process(self, frame: np.ndarray) -> list[Event]:  # pragma: no cover - never built
        return []


_PRESETS = {
    "mode_a": {"title": "Mode A", "module": "preset_state_test_a"},
    "mode_b": {"title": "Mode B", "module": "preset_state_test_b"},
    "broken": {"title": "Broken", "module": "preset_state_test_broken"},
}


class _FakeUplink:
    """Just the surface _apply_pending_commands and _publish_monitoring use."""

    def __init__(self):
        self.preset = None
        self.rejection = None
        self.reports: list[dict] = []
        self.active = None

    def pop_pending_preset(self):
        value, self.preset = self.preset, None
        return value

    def pop_pending_preset_rejection(self):
        value, self.rejection = self.rejection, None
        return value

    def pop_pending_zones(self):
        return None

    def pop_pending_rules(self):
        return None

    def set_monitoring(self, report):
        self.reports.append(report)

    def set_active_preset(self, name):
        self.active = name


class _FakeDashboard:
    def __init__(self, source=None):
        self.preset = None
        self.source = source

    def pop_pending_preset(self):
        value, self.preset = self.preset, None
        return value

    def pop_pending_preset_source(self):
        return self.source

    def set_active_preset(self, name, module):
        pass

    def push_event(self, event, kind):
        pass

    def set_policy_state(self, state):
        pass


@pytest.fixture
def runtime(tmp_path):
    config = {"modules": {"preset_state_test_a": {}, "preset_state_test_b": {},
                          "preset_state_test_broken": {}}}
    rt = DeviceRuntime(
        config=config, profile="pi", module=_ModuleA({}), module_name="preset_state_test_a",
        alert_manager=AlertManager(sinks=[]), alert_cfg={}, alert_event_types=set(),
        alert_types_for=lambda name, preset=None: set(), presets=_PRESETS, active_preset="mode_a",
        display=False, debug=False,
    )
    rt.logger = EventLogger(str(tmp_path / "events.csv"))
    rt.uplink = _FakeUplink()
    try:
        yield rt
    finally:
        rt.logger.close()


def _published_switch(rt):
    return rt.uplink.reports[-1]["preset_switch"]


# ------------------------------------------------------------------ uplink refusals reach last_rejection
def test_a_malformed_uplink_preset_is_reported_as_malformed_command(runtime):
    runtime.uplink.rejection = {"kind": "preset", "subject": "x" * 64, "code": "malformed_command",
                                "reason": "preset command is 900 characters; the device accepts at most 512"}
    runtime._apply_pending_commands()

    rejection = runtime._policy_state()["last_rejection"]
    assert rejection["kind"] == "preset" and rejection["code"] == "malformed_command"
    assert rejection["subject"] == "x" * 64
    assert "900 characters" in rejection["reasons"][0]
    switch = _published_switch(runtime)
    assert switch["state"] == "failed" and switch["code"] == "malformed_command"
    assert switch["source"] == "cloud"
    assert runtime.active_preset == "mode_a", "nothing was switched"


def test_a_non_string_refusal_has_no_subject_and_still_reports(runtime):
    runtime.uplink.rejection = {"kind": "preset", "subject": None, "code": "malformed_command",
                                "reason": "preset command is a int, not a preset name"}
    runtime._apply_pending_commands()
    assert runtime._last_rejection["subject"] == ""
    assert runtime._last_rejection["code"] == "malformed_command"


# ------------------------------------------------------------------ the source of a switch
def test_a_cloud_switch_reports_source_cloud_and_active(runtime):
    runtime.uplink.preset = "mode_b"
    runtime._apply_pending_commands()

    assert runtime.active_preset == "mode_b"
    states = [r["preset_switch"]["state"] for r in runtime.uplink.reports if r.get("preset_switch")]
    assert states[0] == "applying" and states[-1] == "active", states
    switch = _published_switch(runtime)
    assert switch["target"] == "mode_b" and switch["source"] == "cloud" and switch["code"] is None
    assert isinstance(switch["switched_at"], float)


def test_a_switch_keeps_one_identity_from_applying_to_active(runtime):
    """target + source + switched_at is the switch's identity on the backend."""
    runtime.uplink.preset = "mode_b"
    runtime._apply_pending_commands()
    switches = [r["preset_switch"] for r in runtime.uplink.reports if r.get("preset_switch")]
    identities = {(s["target"], s["source"], s["switched_at"]) for s in switches}
    assert len(identities) == 1, switches


def test_a_local_switch_reports_source_local(runtime):
    runtime.dashboard = _FakeDashboard()
    runtime.dashboard.preset = "mode_b"
    runtime._apply_pending_commands()

    assert runtime.active_preset == "mode_b"
    assert _published_switch(runtime)["source"] == "local"
    assert runtime.preset_switch_report()["state"] == "active"


def test_the_dashboard_can_name_its_own_web_page_as_the_source(runtime):
    runtime.dashboard = _FakeDashboard(source="dashboard")
    runtime.dashboard.preset = "mode_b"
    runtime._apply_pending_commands()
    assert _published_switch(runtime)["source"] == "dashboard"


def test_an_unrecognised_dashboard_source_falls_back_to_local(runtime):
    runtime.dashboard = _FakeDashboard(source="<script>")
    runtime.dashboard.preset = "mode_b"
    runtime._apply_pending_commands()
    assert _published_switch(runtime)["source"] == "local"


# ------------------------------------------------------------------ failed / degraded
def test_an_unknown_preset_is_a_failed_switch_with_its_code(runtime):
    runtime.uplink.preset = "no_such_mode"
    runtime._apply_pending_commands()
    switch = runtime.preset_switch_report()
    assert switch["state"] == "failed" and switch["code"] == "unknown_preset"
    assert runtime._last_rejection["code"] == "unknown_preset"


def test_a_module_that_cannot_start_is_a_failed_switch(runtime):
    runtime.uplink.preset = "broken"
    runtime._apply_pending_commands()
    switch = runtime.preset_switch_report()
    assert switch["state"] == "failed" and switch["code"] == "module_failed"
    assert runtime.active_preset == "mode_a"


def test_a_detector_backend_failure_reports_degraded(runtime, monkeypatch):
    runtime.config["modules"]["preset_state_test_b"] = {"yolo_weights": "models/x.hef"}

    def no_backend(weights, device=None):
        raise RuntimeError("no object-detection backend")

    monkeypatch.setattr(detectors, "require_backend", no_backend)
    runtime.uplink.preset = "mode_b"
    runtime._apply_pending_commands()

    assert runtime.active_preset == "mode_b", "the module is live, its detector is not"
    switch = _published_switch(runtime)
    assert switch["state"] == "degraded" and switch["code"] == "detector_unavailable"

    # The degraded retry recovers it: the report follows, the switch identity does not change.
    monkeypatch.setattr(detectors, "require_backend", lambda weights, device=None: "hailo")
    monkeypatch.setattr(detectors, "model_identity", lambda weights, device=None: {"name": "x"})
    runtime._retry_detection_backend()
    recovered = runtime.preset_switch_report()
    assert recovered["state"] == "active" and recovered["code"] is None
    assert recovered["switched_at"] == switch["switched_at"]


def test_a_no_op_request_leaves_the_last_report_alone(runtime):
    runtime._switch_preset("mode_b")
    first = runtime.preset_switch_report()
    runtime._switch_preset("mode_b")  # already running: nothing to do
    runtime._switch_preset("")  # the AI Custom sentinel is not a mode switch
    assert runtime.preset_switch_report() == first


def test_policy_state_is_none_before_any_switch(runtime):
    assert runtime._policy_state()["preset_switch"] is None


# ------------------------------------------------------------------ honest accelerator text
@pytest.fixture
def configured_hailo(monkeypatch):
    """A seated, usable HAT with a .hef configured, and the previous mode's inferences."""
    monkeypatch.setattr(accel, "_accel_info",
                        accel.AcceleratorInfo(True, True, "hailo", "Hailo device at /dev/hailo0"))
    monkeypatch.setattr(accel, "_accel_cfg", {"enabled": True, "yolo_hef": "models/yolo.hef"})
    monkeypatch.setattr(accel, "_hailo_failed_reason", None)
    accel.record_inference()
    # Aged past the liveness window: the shape that read "idle" after a switch.
    monkeypatch.setattr(accel, "_last_inference_monotonic", -1000.0, raising=False)
    assert "in use" in accel.status()[1], "precondition: the config answer claims use"


def test_a_pose_only_mode_never_says_in_use(runtime, configured_hailo):
    runtime.config["modules"]["fall_detection"] = {}
    runtime.module_name = "fall_detection"
    runtime.module = object()  # neither the boot nor the switched module: config by name
    healthy, detail = runtime._accelerator_health()
    assert healthy is True
    assert "in use" not in detail and "idle" not in detail
    assert detail.startswith("not used by this mode (fall_detection)") and "Hailo ready" in detail

    component = device_health._accelerator(detector_required=False, module_name="fall_detection")
    assert component.state == device_health.OK
    assert "in use" not in component.detail and "Hailo-8" not in component.detail
    assert component.metrics["used_by_mode"] is False


def test_health_collect_scopes_the_accelerator_to_the_mode(configured_hailo):
    report = device_health.collect(module_name="fall_detection", detector_required=False)
    assert "in use" not in report["accelerator"]["detail"]
    assert report["accelerator"]["state"] == device_health.OK


def test_a_detector_mode_still_reports_live_evidence(configured_hailo):
    healthy, detail = accel.mode_status(True, "occupancy")
    assert (healthy, detail) == accel.live_status()
    assert "idle" in detail


def test_readiness_never_claims_work(monkeypatch):
    monkeypatch.setattr(accel, "_accel_cfg", {"enabled": False})
    assert accel.readiness() == "accelerator disabled in config"
    monkeypatch.setattr(accel, "_accel_cfg", {"enabled": True})
    monkeypatch.setattr(accel, "_hailo_failed_reason", "checksum mismatch")
    assert accel.readiness().startswith("Hailo unavailable") and "checksum" in accel.readiness()


def test_cpu_fallback_text_does_not_say_in_use(configured_hailo, monkeypatch):
    monkeypatch.setattr(accel, "_inference_count", 0)
    monkeypatch.setattr(accel, "_last_inference_monotonic", None)
    component = device_health._accelerator()
    assert "running on CPU" in component.detail and "in use" not in component.detail
