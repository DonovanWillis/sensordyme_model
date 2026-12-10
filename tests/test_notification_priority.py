"""Priority (life-safety / intrusion) alerts and the global 20-second cooldown.

The owner's brief: high-priority security events must never be suppressed by
ordinary rate limiting, while every other red alert keeps the 20 s global
cooldown that ended the ~960-pushes-in-two-days flood (cloud/notify.py).

What qualifies is decided from evidence in this repository, not invented:
  * fall            -- SUPPORTED (core/taxonomy.py), confirmed by the fall
                       module's temporal state machine; its own confidence
                       floor is 0.55 (modules/fall_detection.py).
  * zone_violation  -- only from the security module ("occupancy", the module
                       of the security_monitoring preset), i.e. a crossing of a
                       zone the owner drew, in security mode.
  * choking_hazard  -- EXCLUDED: PARTIAL in core/taxonomy.py (mouth is a box
                       proxy, the object cannot be named).
  * unusual_stillness -- EXCLUDED: low motion energy for a duration, with a
                       fixed 0.8 confidence -- exactly "someone remaining
                       still", which is not by itself a safety event.

The classification table is shared with the iOS app
(tests/fixtures/notification_priority_cases.json): both implementations are
tested against the same cases, so they cannot drift apart.
"""

import json
from pathlib import Path

import pytest

from cloud.notify import COOLDOWN_S, NotificationGate, Priority, classify_priority

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "notification_priority_cases.json").read_text()
)["cases"]


def _event(type_="fall", severity="loud", confidence=0.8, module="fall_detection",
           key: "str | None" = "k1", episode=None, simulated=False, experimental=False):
    e = {"type": type_, "severity": severity, "confidence": confidence, "event_key": key}
    if module is not None:
        e["model"] = {"module": module, "detector": None}
    if episode is not None:
        e["alert"] = {"decision": "alerted", "output": "sounded", "episode": episode}
    e["_simulated"] = simulated
    e["_experimental"] = experimental
    return e


# ------------------------------------------------------------ classification

@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_classification_matches_the_shared_parity_table(case):
    event = _event(type_=case["type"], severity=case["severity"], confidence=case["confidence"],
                   module=case["module"], simulated=case["simulated"], experimental=case["experimental"])
    if case["type"] is None:
        event.pop("type")
    assert (classify_priority(event, device_id=7) is not None) is case["priority"], case["name"]


def test_the_parity_table_covers_every_candidate_type():
    types = {c["type"] for c in CASES}
    assert {"fall", "zone_violation", "choking_hazard", "unusual_stillness"} <= types


def test_a_qualifying_event_without_any_identity_cannot_bypass():
    """No event_key and no episode: nothing proves it is a distinct occurrence."""
    event = _event(key=None)
    assert classify_priority(event, device_id=7) is None


def test_identity_is_the_episode_when_the_device_reports_one():
    a = classify_priority(_event(key="k1", episode="ep-1"), device_id=7)
    b = classify_priority(_event(key="k2", episode="ep-1"), device_id=7)
    assert a is not None and b is not None
    assert a.identity == b.identity, "one episode is one occurrence"


def test_identity_falls_back_to_the_event_key():
    a = classify_priority(_event(key="k1"), device_id=7)
    b = classify_priority(_event(key="k2"), device_id=7)
    assert a is not None and b is not None
    assert a.identity != b.identity


def test_identity_and_scope_include_the_device():
    a = classify_priority(_event(key="k1"), device_id=7)
    b = classify_priority(_event(key="k1"), device_id=8)
    assert a is not None and b is not None
    assert a.identity != b.identity and a.scope != b.scope


# ------------------------------------------------------------------- the gate

def _p(identity, scope=("dev7", "fall")):
    return Priority(identity=identity, scope=scope)


def test_a_priority_event_bypasses_the_cooldown_after_an_ordinary_alert():
    gate = NotificationGate()
    assert gate.evaluate(1, "loud", now=0.0)[0] is True              # ordinary red alert
    assert gate.evaluate(1, "loud", now=3.0, priority=_p("a"))[0] is True


def test_distinct_priority_events_within_20s_each_notify():
    """A fall on one camera and a security breach on another, seconds apart."""
    gate = NotificationGate()
    assert gate.evaluate(1, "loud", now=0.0, priority=_p("a", ("d1", "fall")))[0] is True
    assert gate.evaluate(1, "loud", now=2.0, priority=_p("b", ("d2", "zone_violation")))[0] is True
    assert gate.evaluate(1, "loud", now=4.0, priority=_p("c", ("d1", "zone_violation")))[0] is True


def test_a_repeat_of_the_same_priority_event_is_deduplicated():
    gate = NotificationGate()
    assert gate.evaluate(1, "loud", now=0.0, priority=_p("a"))[0] is True
    assert gate.evaluate(1, "loud", now=1.0, priority=_p("a")) == (False, 0)
    # ...and still deduplicated long after the cooldown: it is the same event.
    assert gate.evaluate(1, "loud", now=500.0, priority=_p("a")) == (False, 0)


def test_a_repeat_does_not_inflate_the_held_count():
    gate = NotificationGate()
    gate.evaluate(1, "loud", now=0.0, priority=_p("a"))
    gate.evaluate(1, "loud", now=1.0, priority=_p("a"))
    assert gate.suppressed_since_last(1) == 0


def test_repeated_detections_from_one_camera_do_not_each_bypass():
    """Same camera, same priority type, new keys every 2 s (a detector re-firing,
    someone pacing across a zone line): the first bypasses, the rest fall back
    to the ordinary cooldown -- held and counted, never a burst."""
    gate = NotificationGate()
    sent = [gate.evaluate(1, "loud", now=float(t), priority=_p(f"k{t}", ("d1", "zone_violation")))[0]
            for t in range(0, 20, 2)]
    assert sent == [True] + [False] * 9
    assert gate.suppressed_since_last(1) == 9


def test_the_same_scope_may_bypass_again_after_the_window():
    gate = NotificationGate()
    assert gate.evaluate(1, "loud", now=0.0, priority=_p("a"))[0] is True
    assert gate.evaluate(1, "loud", now=5.0)[0] is False                  # ordinary, held
    assert gate.evaluate(1, "loud", now=COOLDOWN_S + 1, priority=_p("b"))[0] is True


def test_ordinary_red_alerts_keep_the_20s_cooldown():
    gate = NotificationGate()
    assert gate.evaluate(1, "loud", now=0.0)[0] is True
    assert gate.evaluate(1, "loud", now=5.0)[0] is False
    assert gate.evaluate(1, "loud", now=19.9)[0] is False
    assert gate.evaluate(1, "loud", now=20.0)[0] is True


def test_a_priority_notification_restarts_the_ordinary_cooldown():
    """The phone just interrupted someone: an ordinary alert right after waits."""
    gate = NotificationGate()
    assert gate.evaluate(1, "loud", now=0.0, priority=_p("a"))[0] is True
    assert gate.evaluate(1, "loud", now=5.0)[0] is False


def test_a_priority_notification_reports_what_was_held():
    gate = NotificationGate()
    gate.evaluate(1, "loud", now=0.0)
    gate.evaluate(1, "loud", now=2.0)
    gate.evaluate(1, "loud", now=3.0)
    assert gate.evaluate(1, "loud", now=4.0, priority=_p("a")) == (True, 2)


def test_priority_never_turns_a_warning_into_an_interruption():
    gate = NotificationGate()
    assert gate.evaluate(1, "soft", now=0.0, priority=_p("a"))[0] is False


def test_priority_needs_an_account():
    assert NotificationGate().evaluate(None, "loud", now=0.0, priority=_p("a")) == (False, 0)


def test_priority_state_is_per_account():
    gate = NotificationGate()
    assert gate.evaluate(1, "loud", now=0.0, priority=_p("a"))[0] is True
    assert gate.evaluate(2, "loud", now=0.0, priority=_p("a"))[0] is True


def test_remembered_identities_are_bounded():
    gate = NotificationGate()
    for i in range(5000):
        gate.evaluate(1, "loud", now=float(i * 30), priority=_p(f"k{i}", ("d", "fall")))
    assert len(gate._priority_seen[1]) <= gate.PRIORITY_MEMORY


def test_reset_forgets_priority_state():
    gate = NotificationGate()
    gate.evaluate(1, "loud", now=0.0, priority=_p("a"))
    gate.reset(1)
    assert gate.evaluate(1, "loud", now=1.0, priority=_p("a"))[0] is True


# ------------------------------------------------------ end to end via /v1/ingest

def _claim_a_device(app_module, client):
    """Provision, sign up and claim one device (as tests/test_cloud_backend.py does)."""
    import time as _time
    with app_module.db() as conn:
        conn.execute(
            "INSERT INTO devices (name, claim_code, device_key, created_at) VALUES (?, ?, ?, ?)",
            ("Test unit", "ZZ-99-XX", "dk_prioritytest", _time.time()),
        )
    r = client.post("/v1/signup", json={"email": "priority-test@example.com", "password": "supersecret1"})
    auth = {"Authorization": f"Bearer {r.json()['token']}"}
    client.post("/v1/devices/claim", json={"claim_code": "ZZ-99-XX"}, headers=auth)
    return {"X-Device-Key": "dk_prioritytest"}


@pytest.fixture()
def ingest(tmp_path, monkeypatch):
    """A real backend; `_notify` replaced by a recorder of what would be sent."""
    import importlib
    import sys

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("SENSORDYME_AI_PROVIDER", "unavailable")
    monkeypatch.setenv("SENSORDYME_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("SENSORDYME_MDNS", "0")
    for mod in ("cloud.app", "cloud", "cloud.ratelimit"):
        sys.modules.pop(mod, None)
    app_module = importlib.import_module("cloud.app")
    client = TestClient(app_module.app)
    app_module.gate.reset()
    sent: list[str] = []
    monkeypatch.setattr(app_module, "_notify", lambda owner, title, *a, **k: sent.append(title))
    headers = _claim_a_device(app_module, client)

    def post(*events):
        r = client.post("/v1/ingest", json={"events": list(events)}, headers=headers)
        assert r.status_code == 200, r.text
        return r.json()

    return post, sent


def _wire(type_, key, module, confidence=0.85, severity="loud", episode=None):
    e = {"timestamp": "2026-12-10T10:00:00+00:00", "type": type_, "severity": severity,
         "confidence": confidence, "event_key": key, "model": {"module": module, "detector": None}}
    if episode:
        e["alert"] = {"decision": "alerted", "output": "sounded", "rev": 1, "episode": episode}
    return e


def test_flood_regression_a_burst_of_ordinary_red_alerts_sends_one(ingest):
    """The original bug: every loud event became a push. Still exactly one."""
    post, sent = ingest
    post(*[_wire("phone_use", f"p{i}", "driver_attention", 0.9) for i in range(50)])
    assert len(sent) == 1


def test_flood_regression_a_burst_of_one_cameras_zone_alerts_sends_one(ingest):
    """Even a priority type cannot flood: one camera, one type, one bypass."""
    post, sent = ingest
    post(*[_wire("zone_violation", f"z{i}", "occupancy") for i in range(50)])
    assert len(sent) == 1


def test_a_fall_right_after_an_ordinary_alert_still_notifies(ingest):
    post, sent = ingest
    post(_wire("phone_use", "p1", "driver_attention", 0.9))
    post(_wire("fall", "f1", "fall_detection", 0.8))
    assert len(sent) == 2 and "Fall" in sent[1]


def test_a_security_breach_right_after_an_ordinary_alert_still_notifies(ingest):
    post, sent = ingest
    post(_wire("phone_use", "p1", "driver_attention", 0.9))
    post(_wire("zone_violation", "z1", "occupancy"))
    assert len(sent) == 2


def test_a_baby_mode_zone_violation_keeps_the_ordinary_cooldown(ingest):
    post, sent = ingest
    post(_wire("phone_use", "p1", "driver_attention", 0.9))
    post(_wire("zone_violation", "z1", "baby_monitoring"))
    assert len(sent) == 1


def test_excluded_types_keep_the_ordinary_cooldown(ingest):
    post, sent = ingest
    post(_wire("phone_use", "p1", "driver_attention", 0.9))
    post(_wire("choking_hazard", "c1", "baby_monitoring", 0.9))
    post(_wire("unusual_stillness", "u1", "fall_detection", 0.8))
    assert len(sent) == 1


def test_a_low_confidence_fall_keeps_the_ordinary_cooldown(ingest):
    post, sent = ingest
    post(_wire("phone_use", "p1", "driver_attention", 0.9))
    post(_wire("fall", "f1", "fall_detection", 0.2))
    assert len(sent) == 1


def test_a_retried_fall_is_not_notified_twice(ingest):
    post, sent = ingest
    post(_wire("fall", "f1", "fall_detection", 0.8))
    post(_wire("fall", "f1", "fall_detection", 0.8))          # lost-response retry, same key
    assert len(sent) == 1


def test_a_re_recorded_episode_is_not_notified_twice(ingest):
    """A new event_key for an episode that already notified (the runtime
    re-opened it after a recovery) is the same occurrence."""
    post, sent = ingest
    post(_wire("fall", "f1", "fall_detection", 0.8, episode="ep-9"))
    post(_wire("fall", "f2", "fall_detection", 0.8, episode="ep-9"))
    assert len(sent) == 1
