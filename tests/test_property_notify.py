"""Property tests for cloud/notify.py: `classify_priority` and `NotificationGate`.

The example tables (tests/test_notification_priority.py, the shared
tests/fixtures/notification_priority_cases.json) pin chosen cases; these check
the invariants over generated event streams:

  * an occurrence (priority identity) is notified at most once per account;
  * an ordinary send is never within one cooldown of the previous send;
  * one (device, type) scope notifies an account at most once per cooldown;
  * within any cooldown window an account gets at most 1 + (distinct priority
    scopes) notifications -- the bypass cannot become the flood again;
  * held-back counts are conserved ("and N more" never loses or invents one);
  * accounts are independent; with no priority events the gate is exactly the
    plain 20 s cooldown;
  * priority never comes from a simulated, experimental, wrong-module,
    low-confidence, non-loud or identity-less event, and classification never
    raises on malformed input.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cloud import notify
from cloud.notify import NotificationGate, Priority, classify_priority

FAST = settings(max_examples=150, deadline=500, database=None)
COOLDOWN = notify.COOLDOWN_S
TYPES = sorted(notify.PRIORITY_SOURCES)

# ------------------------------------------------------------------ the gate
# One generated notification attempt: (dt since the previous one, user, severity, source, priority).
_priority = st.one_of(
    st.none(),
    st.builds(lambda dev, kind, n: Priority(identity=(dev, "episode", f"{kind}-{n}"), scope=(dev, kind)),
              st.integers(0, 1), st.sampled_from(TYPES), st.integers(0, 3)),
)
# Small pools and mostly-short gaps on purpose: the interesting cases are
# bursts inside one cooldown and repeats of one occurrence across windows,
# which wide pools almost never generate.
_attempt = st.tuples(
    st.one_of(st.floats(0.0, 3.0), st.floats(0.0, 2 * COOLDOWN)),
    st.one_of(st.none(), st.integers(1, 2)),
    st.sampled_from([notify.CRITICAL_SEVERITY, notify.CRITICAL_SEVERITY, "soft"]),
    st.sampled_from(["module", "custom_rule"]),
    _priority,
)
_streams = st.lists(_attempt, max_size=60)


def _run(stream, gate=None):
    """Replay `stream` at increasing times. Returns [(t, user, severity, source, priority, sent, held)].

    A priority is only ever attached to a loud event, as classify_priority guarantees.
    """
    gate = gate or NotificationGate()
    t, out = 1_000_000.0, []
    for dt, user, severity, source, drawn in stream:
        t += dt
        priority = drawn if severity == notify.CRITICAL_SEVERITY else None
        sent, held = gate.evaluate(user, severity, now=t, source=source, priority=priority)
        out.append((t, user, severity, source, priority, sent, held))
    return gate, out


@FAST
@given(_streams)
def test_an_occurrence_is_notified_at_most_once_per_account(stream):
    _, log = _run(stream)
    sent = [(user, p.identity) for _, user, _, _, p, ok, _ in log if ok and p is not None]
    assert len(sent) == len(set(sent))


@FAST
@given(_streams)
def test_an_ordinary_send_is_never_within_a_cooldown_of_the_previous_send(stream):
    _, log = _run(stream)
    last: dict = {}
    for t, user, _, _, priority, sent, _ in log:
        if not sent:
            continue
        if priority is None and user in last:
            assert t - last[user] >= COOLDOWN
        last[user] = t


@FAST
@given(_streams)
def test_any_cooldown_window_holds_at_most_one_send_plus_one_per_priority_scope(stream):
    _, log = _run(stream)
    for user in {u for _, u, *_ in log}:
        sends = [(t, p) for t, u, _, _, p, ok, _ in log if u == user and ok]
        for i, (start, _) in enumerate(sends):
            window = [p for t, p in sends[i:] if t - start < COOLDOWN]
            scopes = {p.scope for p in window if p is not None}
            assert len(window) <= 1 + len(scopes)


@FAST
@given(_streams)
def test_one_camera_and_type_notifies_at_most_once_per_cooldown(stream):
    """The bypass is scoped: per account, two sends for one (device, type) are a cooldown apart."""
    _, log = _run(stream)
    last: dict = {}
    for t, user, _, _, priority, sent, _ in log:
        if sent and priority is not None:
            key = (user, priority.scope)
            if key in last:
                assert t - last[key] >= COOLDOWN
            last[key] = t


@FAST
@given(_streams)
def test_held_counts_are_conserved(stream):
    gate, log = _run(stream)
    for user in {u for _, u, *_ in log if u is not None}:
        mine = [(ok, held) for _, u, _, _, _, ok, held in log if u == user]
        suppressed = sum(1 for ok, held in mine if not ok and held > 0)
        reported = sum(held for ok, held in mine if ok)
        assert reported + gate.suppressed_since_last(user) == suppressed


@FAST
@given(_streams)
def test_accounts_are_independent(stream):
    _, together = _run(stream)
    for user in {u for _, u, *_ in together}:
        alone_gate = NotificationGate()
        for t, u, severity, source, priority, sent, held in together:
            if u != user:
                continue
            assert alone_gate.evaluate(u, severity, now=t, source=source, priority=priority) == (sent, held)


@FAST
@given(_streams)
def test_without_priority_events_the_gate_is_exactly_the_plain_cooldown(stream):
    stream = [(dt, user, severity, source, None) for dt, user, severity, source, _ in stream]
    _, log = _run(stream)
    last: dict = {}
    held: dict = {}
    for t, user, severity, source, _, sent, count in log:
        qualifies = user is not None and (severity == notify.CRITICAL_SEVERITY or source == "custom_rule")
        if not qualifies:
            expected = (False, 0)
        elif user in last and t - last[user] < COOLDOWN:
            held[user] = held.get(user, 0) + 1
            expected = (False, held[user])
        else:
            expected = (True, held.get(user, 0))
            last[user], held[user] = t, 0
        assert (sent, count) == expected


# ------------------------------------------------------------------ classify_priority
_junk = st.one_of(st.none(), st.booleans(), st.integers(-5, 5), st.floats(allow_nan=True), st.text(max_size=8),
                  st.lists(st.integers(), max_size=2), st.dictionaries(st.text(max_size=4), st.integers(), max_size=2))
_module_names = st.sampled_from(["fall_detection", "occupancy", "baby_monitoring", "driver_attention", ""])


@st.composite
def _events(draw):
    event = {}
    if draw(st.booleans()):
        event["type"] = draw(st.one_of(st.sampled_from([*TYPES, "choking_hazard", "unusual_stillness"]), _junk))
    if draw(st.booleans()):
        event["severity"] = draw(st.one_of(st.sampled_from(["loud", "soft"]), _junk))
    if draw(st.booleans()):
        event["confidence"] = draw(st.one_of(st.floats(-0.5, 1.5), _junk))
    if draw(st.booleans()):
        event["model"] = draw(st.one_of(st.fixed_dictionaries({"module": st.one_of(_module_names, _junk)}), _junk))
    if draw(st.booleans()):
        event["alert"] = draw(st.one_of(st.fixed_dictionaries({"episode": st.one_of(st.text(max_size=200), _junk)}),
                                        _junk))
    if draw(st.booleans()):
        event["event_key"] = draw(st.one_of(st.text(max_size=200), _junk))
    for flag in ("_simulated", "simulated", "_experimental", "experimental"):
        if draw(st.integers(0, 3)) == 0:
            event[flag] = draw(st.one_of(st.booleans(), _junk))
    return event


def _qualifies(event: dict) -> bool:
    """The policy, restated from the module docstring, independently of the code."""
    kind = event.get("type")
    if not isinstance(kind, str) or kind not in notify.PRIORITY_SOURCES:
        return False
    if event.get("severity") != "loud":
        return False
    if event.get("_simulated") or event.get("simulated") is True:
        return False
    if event.get("_experimental") or event.get("experimental") is True:
        return False
    model = event.get("model")
    if not isinstance(model, dict) or model.get("module") != notify.PRIORITY_SOURCES[kind]:
        return False
    conf = event.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf):
        return False
    if not notify.PRIORITY_MIN_CONFIDENCE <= conf <= 1.0:
        return False
    alert = event.get("alert")
    episode = alert.get("episode") if isinstance(alert, dict) else None
    key = event.get("event_key")
    return (isinstance(episode, str) and bool(episode)) or (isinstance(key, str) and bool(key))


@FAST
@given(_events(), st.integers(1, 1000))
def test_classification_never_raises_and_matches_the_stated_policy(event, device):
    result = classify_priority(event, device)
    assert (result is not None) == _qualifies(event)
    if result is not None:
        assert result.scope == (device, event["type"])
        assert result.identity[0] == device and len(result.identity[2]) <= 128


@st.composite
def _qualifying(draw):
    kind = draw(st.sampled_from(TYPES))
    event = {"type": kind, "severity": "loud",
             "confidence": draw(st.floats(notify.PRIORITY_MIN_CONFIDENCE, 1.0)),
             "model": {"module": notify.PRIORITY_SOURCES[kind]}}
    if draw(st.booleans()):
        event["alert"] = {"episode": draw(st.text(min_size=1, max_size=40))}
    else:
        event["event_key"] = draw(st.text(min_size=1, max_size=40))
    return event


_DISQUALIFY = {
    "simulated": lambda e, d: {**e, "_simulated": True},
    "simulated (device flag)": lambda e, d: {**e, "simulated": True},
    "experimental": lambda e, d: {**e, "_experimental": True},
    "experimental (device flag)": lambda e, d: {**e, "experimental": True},
    "wrong module": lambda e, d: {**e, "model": {"module": d.draw(
        _module_names.filter(lambda m: m != notify.PRIORITY_SOURCES[e["type"]]))}},
    "low confidence": lambda e, d: {**e, "confidence": d.draw(
        st.floats(0.0, notify.PRIORITY_MIN_CONFIDENCE, exclude_max=True))},
    "no graded confidence": lambda e, d: {**e, "confidence": d.draw(st.sampled_from([None, True, "0.9", math.nan]))},
    "not loud": lambda e, d: {**e, "severity": "soft"},
}


@FAST
@pytest.mark.parametrize("reason", sorted(_DISQUALIFY))
@given(event=_qualifying(), data=st.data())
def test_priority_never_bypasses_for_a_disqualified_event(reason, event, data):
    assert classify_priority(event, 7) is not None
    spoiled = _DISQUALIFY[reason](event, data)
    assert classify_priority(spoiled, 7) is None, reason
    # And so, at the gate, it waits out the ordinary cooldown like any other red alert.
    gate = NotificationGate()
    assert gate.evaluate(1, "loud", now=100.0)[0]
    assert gate.evaluate(1, spoiled.get("severity", "loud"), now=101.0,
                         priority=classify_priority(spoiled, 7))[0] is False
