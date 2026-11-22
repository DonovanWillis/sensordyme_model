"""WP7: the `sound` alert output is reported "not fitted" on a device whose only
ALSA cards are HDMI (a Pi 5 with nothing attached: aplay error 524), instead of
failing at the first alert and degrading monitoring forever. audible_alert is
marked unverified while its only ready outputs were never physically verified.
The console and GPIO buzzer outputs are never removed.
"""

from __future__ import annotations

import sys

import pytest

from core import alerts
from core import monitoring_state as ms
from core.alerts import AlertManager, ConsoleSink, SoundSink, UnavailableSink
from core.events import Event

PI5_HDMI_ONLY = """\
 0 [vc4hdmi0       ]: vc4-hdmi - vc4-hdmi-0
                      vc4-hdmi-0
 1 [vc4hdmi1       ]: vc4-hdmi - vc4-hdmi-1
                      vc4-hdmi-1
"""

PI5_WITH_USB = PI5_HDMI_ONLY + """\
 2 [Device         ]: USB-Audio - USB Audio Device
                      C-Media Electronics Inc. USB Audio Device at usb-xhci-hcd.0-1, full speed
"""

NO_CARDS = "--- no soundcards ---\n"


class FakeBuzzer:
    """A ready GPIO buzzer as main.py builds it on a Pi (never physically verified)."""

    name, kind, audible = "gpio_buzzer", "buzzer", True
    reports_completion = True

    def __init__(self) -> None:
        self.played = 0

    def readiness(self):
        return True, "GPIO 17 drives succeed (not physically verified)"

    def play(self, pattern, event, category, report=None):
        self.played += 1
        if report is not None:
            report("played")

    def emit(self, event, level):
        pass


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(alerts.shutil, "which", lambda name: "/usr/bin/aplay" if name == "aplay" else None)

    def no_aplay(*a, **k):
        raise AssertionError("a not-fitted sound sink must never run aplay")

    monkeypatch.setattr(alerts.subprocess, "run", no_aplay)


def _sound(cards: str) -> SoundSink:
    sink = SoundSink(cards_text=cards)
    sink._simpleaudio = None
    return sink


def _evaluate(manager: AlertManager) -> ms.Evaluation:
    caps = {"camera": ms.Capability(), "inference": ms.Capability(), "pose": ms.Capability()}
    policy = ms.Policy(id="preset:elderly_monitoring", kind="preset", name="elderly_monitoring",
                       events={"fall": frozenset({"camera", "inference", "pose"})})
    return ms.evaluate(stopped=None, capabilities=caps, policies=[policy],
                       role_required=(), actuators=manager.actuators())


def _event() -> Event:
    return Event.now("fall", 2.0, 0.9, "fall_detection")


# ---------------------------------------------------------------------- the probe
def test_probe_hdmi_only_is_not_fitted():
    fitted, why = alerts.probe_sound_output(PI5_HDMI_ONLY)
    assert fitted is False and "vc4hdmi0" in why and "vc4hdmi1" in why


def test_probe_usb_card_is_fitted():
    fitted, why = alerts.probe_sound_output(PI5_WITH_USB)
    assert fitted is True and "Device" in why


def test_probe_no_cards_is_not_fitted():
    assert alerts.probe_sound_output(NO_CARDS)[0] is False


def test_probe_unreadable_list_claims_nothing():
    assert alerts.probe_sound_output(None)[0] is None


def test_unreadable_card_list_keeps_the_playback_based_behaviour(linux, monkeypatch):
    monkeypatch.setattr(alerts, "ALSA_CARDS_PATH", "/nonexistent/asound/cards")
    sink = SoundSink()
    sink._simpleaudio = None
    assert sink.fitted is True
    assert sink.readiness() == (True, "playback commands succeed (not physically verified)")


# ---------------------------------------------------------------------- the sink
def test_hdmi_only_sound_is_not_fitted_and_skips_without_running_aplay(linux):
    sink = _sound(PI5_HDMI_ONLY)
    assert sink.fitted is False
    ready, detail = sink.readiness()
    assert ready is False and detail.startswith("not fitted: only HDMI audio")
    results = []
    category = next(iter(alerts.DEFAULT_CATEGORIES.values()))
    sink.play(alerts.PATTERNS[category.initial_pattern], _event(), category,
              report=lambda r, e=None: results.append((r, e)))
    sink.emit(_event(), alerts.AlertLevel.CONTINUOUS)
    assert results and results[0][0] == "skipped" and "not fitted" in results[0][1]


def test_usb_sound_is_ready(linux):
    sink = _sound(PI5_WITH_USB)
    assert sink.fitted is True
    assert sink.readiness() == (True, "playback commands succeed (not physically verified)")


# ---------------------------------------------------------------------- monitoring state
def test_hdmi_only_pi_with_buzzer_is_ready_not_degraded_and_audible_alert_unverified(linux):
    buzzer = FakeBuzzer()
    manager = AlertManager([ConsoleSink(), _sound(PI5_HDMI_ONLY), buzzer])
    acts = {a.name: a for a in manager.actuators()}
    # Nothing silently removed: console and buzzer are still configured outputs.
    assert set(acts) == {"console", "sound", "gpio_buzzer"}
    assert acts["sound"].fitted is False and acts["sound"].ready is False
    assert acts["sound"].to_dict()["fitted"] is False and acts["gpio_buzzer"].to_dict()["fitted"] is True

    ev = _evaluate(manager)
    assert ev.state is ms.MonitoringState.READY, ev.reasons
    audible = ev.capabilities["audible_alert"]
    assert audible.available and audible.verified is False
    assert "gpio_buzzer" in (audible.note or "")
    assert audible.to_dict()["verified"] is False

    report = ms.MonitoringReport(
        state=ev.state, reasons=ev.reasons, role="general", active_preset="elderly_monitoring",
        module="fall_detection", mode="normal", custom_rules=(), capabilities=ev.capabilities,
        policies=ev.policies, actuators=tuple(manager.actuators()), last_frame_age_s=0.1,
        last_inference_age_s=0.1, model={}, versions={},
    ).to_dict()
    assert report["unverified"] == ["audible_alert"]
    assert "audible_alert" in report["available"]
    assert {"name": "sound", "fitted": False}.items() <= next(
        a for a in report["actuators"] if a["name"] == "sound").items()


def test_an_alert_on_an_hdmi_only_pi_still_sounds_the_buzzer_and_never_degrades(linux):
    buzzer = FakeBuzzer()
    manager = AlertManager([ConsoleSink(), _sound(PI5_HDMI_ONLY), buzzer])
    event = _event()
    manager.notify(event, now=0.0)
    assert buzzer.played >= 1
    delivery = manager.delivery(event)
    assert delivery is not None and delivery.output() == "sounded", delivery and delivery.summary()
    sound = next(o for o in delivery.summary()["outputs"] if o["name"] == "sound")
    assert sound["skipped"] == 1 and "not fitted" in sound["error"]
    assert _evaluate(manager).state is ms.MonitoringState.READY


def test_hdmi_only_with_no_buzzer_degrades_honestly_for_audible_alert(linux):
    manager = AlertManager([
        ConsoleSink(), _sound(PI5_HDMI_ONLY),
        UnavailableSink("gpio_buzzer", "buzzer", True, "not running on a Raspberry Pi"),
    ])
    ev = _evaluate(manager)
    assert ev.state is ms.MonitoringState.DEGRADED
    assert ev.capabilities["audible_alert"].impaired
    assert any(r.startswith("audible_alert: no audible alert output is ready") for r in ev.reasons), ev.reasons
    assert any("gpio_buzzer unavailable" in r for r in ev.reasons)
    # alert_output still available through the console: alerting is never dropped.
    assert ev.capabilities["alert_output"].available


def test_hdmi_only_alone_degrades_rather_than_reading_ready(linux):
    ev = _evaluate(AlertManager([ConsoleSink(), _sound(PI5_HDMI_ONLY)]))
    assert ev.state is ms.MonitoringState.DEGRADED
    assert any("not fitted" in r for r in ev.reasons), ev.reasons


def test_usb_sound_with_buzzer_is_ready(linux):
    manager = AlertManager([ConsoleSink(), _sound(PI5_WITH_USB), FakeBuzzer()])
    ev = _evaluate(manager)
    assert ev.state is ms.MonitoringState.READY
    acts = {a.name: a for a in manager.actuators()}
    assert acts["sound"].ready and acts["sound"].fitted


def test_driver_role_still_fails_without_any_audible_output(linux):
    manager = AlertManager([ConsoleSink(), _sound(PI5_HDMI_ONLY)])
    caps = {"camera": ms.Capability(), "inference": ms.Capability(), "face": ms.Capability()}
    policy = ms.Policy(id="p", kind="preset", name="driver_safety",
                       events={"drowsiness": frozenset({"face"})})
    ev = ms.evaluate(stopped=None, capabilities=caps, policies=[policy],
                     role_required=("camera", "inference", "face", "audible_alert"),
                     actuators=manager.actuators())
    assert ev.state is ms.MonitoringState.FAILED


def test_a_physically_verified_output_makes_audible_alert_verified():
    caps = ms.actuator_capabilities([ms.Actuator("bell", "buzzer", True, True, physically_verified=True)])
    assert caps["audible_alert"].verified is True and caps["audible_alert"].note is None


def test_capabilities_without_verification_keep_the_old_wire_shape():
    assert ms.Capability().to_dict() == {"state": "available", "reason": None}
