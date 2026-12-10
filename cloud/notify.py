"""Which events are allowed to interrupt someone, decided where it can be enforced.

The same policy the app applies locally — only the red alert, and at most one
notification per cooldown window — but here, on the server, because the
server is the only part that is still running when the phone's app is not.

That distinction is the whole point of this module. Local notifications are
posted BY the app, so they need it alive; a push is delivered TO the phone by
the OS whether the app is open, backgrounded, force-quit or the phone locked.
Both paths must agree on what deserves an interruption, or the same event
buzzes twice — or worse, the path that works when you are not looking is the
unfiltered one, which is what was happening: the app filtered and the server
did not, so every one of ~960 red alerts became a push.

Deliberately independent of the delivery mechanism. ntfy today, APNs when
there is a paid Apple account; the decision does not change, only the
transport underneath it.

THE POLICY, as of this revision (product decision, stated explicitly): a
global 20-second cooldown per account. At most one notification every 20
seconds; every OTHER qualifying alert inside that window is still stored and
still shown in Recent Activity — only the notification is withheld. This is a
reversal of an earlier revision that removed time-based cooldown entirely in
favor of pure identity dedup, because distinct alerts arriving in a burst were
producing a burst of notifications. Duplicate-retry protection is a SEPARATE,
lower layer that stays in effect regardless of this cooldown: a device retry
of an already-stored event (same event_key) never even reaches this gate —
see cloud/app.py's ingest handler, which only evaluates notifications for
`newly_inserted_events`. The two mechanisms answer different questions ("is
this the same event as one already handled" vs. "has enough time passed to
interrupt again") and neither can substitute for the other.

PRIORITY EVENTS (owner's brief, 2026-12-10): a high-priority safety or
security event must never be suppressed by ORDINARY rate limiting. A small,
evidence-based set bypasses the global cooldown -- see `classify_priority`:
a confirmed fall, and a zone violation in security mode. Everything else that
is red keeps the 20-second cooldown, which is what ended the flood. Two guards
keep the bypass from becoming the flood again:
  * identity: the same occurrence (one device alert episode, else one
    event_key) notifies at most once, ever;
  * scope: one bypass per (device, type) per cooldown window. A detector that
    keeps re-firing on one camera -- someone pacing across a zone line -- gets
    one immediate notification; the rest fall back to the ordinary cooldown,
    held and counted ("and N more"), never dropped from the record.
A distinct priority event on another camera, or of the other priority type,
is not held back by a recent one. The iOS app applies the same rules
(ios/Sources/NotificationPolicy.swift); both are tested against one table,
tests/fixtures/notification_priority_cases.json.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from typing import NamedTuple, Optional

# Severities the device emits. "loud" is the red alert the app shows as major;
# "soft" is a warning that belongs in the timeline, not on a lock screen.
CRITICAL_SEVERITY = "loud"

# Minimum gap between notifications to one account, in seconds. Product spec,
# stated explicitly: "at most ONE notification every 20 seconds."
#
# Not a detection setting: the device keeps detecting and recording at full
# rate. This governs only how often a person may be interrupted.
COOLDOWN_S = 20.0

# Event types that may bypass the cooldown, and the module that must have
# produced each (the event's `model.module`, stamped on the device when the
# event was queued -- core/uplink.py). Deliberately short, from evidence:
#   fall           -- SUPPORTED (core/taxonomy.py); only modules/fall_detection.py
#                     emits it, after its temporal drop-then-stillness state
#                     machine confirms it (never a single frame).
#   zone_violation -- only from the security module: "occupancy" is the module
#                     of the security_monitoring preset (presets.yaml) and of no
#                     other mode. Baby and elderly modes emit the same type for
#                     their own zones; those keep the ordinary cooldown.
# Excluded, and why (documented, not silently dropped):
#   choking_hazard    -- PARTIAL in core/taxonomy.py: the mouth is a box proxy
#                        and the object cannot be named.
#   unusual_stillness -- low motion energy for a duration with a fixed 0.8
#                        confidence: "remaining still", not a confirmed safety
#                        event by itself (a confirmed fall already includes it).
PRIORITY_SOURCES: dict[str, str] = {
    "fall": "fall_detection",
    "zone_violation": "occupancy",
}

# The lowest confidence modules/fall_detection.py ever assigns a confirmed fall
# (_compute_fall_confidence: 0.55 for a recovery-inferred fall with no posture
# evidence). Below it, or with no graded confidence at all, the event did not
# come from the evidence this policy trusts. Security-mode zone violations
# carry the module's fixed 0.85, so the same floor admits them.
PRIORITY_MIN_CONFIDENCE = 0.55


class Priority(NamedTuple):
    """Why an event may bypass the cooldown: which occurrence it is, and the
    (device, type) scope its bypass is rate-limited within."""

    identity: tuple
    scope: tuple


def _confidence(raw) -> Optional[float]:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) and 0.0 <= value <= 1.0 else None


def classify_priority(event: dict, device_id) -> Optional[Priority]:
    """The event's priority claim, or None if it gets the ordinary cooldown.

    `event` is one stored ingest event (cloud/app.py): its type, severity,
    confidence, `model` identity, `alert` report, event_key, and the ingest
    handler's `_simulated` / `_experimental` flags. Every check fails closed:
    anything missing, malformed or uncertain means the ordinary path, which
    still notifies -- just not ahead of the cooldown.
    """
    event_type = event.get("type")
    if not isinstance(event_type, str) or event_type not in PRIORITY_SOURCES:
        return None
    if event.get("severity") != CRITICAL_SEVERITY:
        return None
    # A rehearsal must not be able to burst through the cooldown, and an
    # experimental observation never interrupts anyone at all.
    if event.get("_simulated") or event.get("simulated") is True:
        return None
    if event.get("_experimental") or event.get("experimental") is True:
        return None
    model = event.get("model")
    module = model.get("module") if isinstance(model, dict) else None
    if module != PRIORITY_SOURCES[event_type]:
        return None
    confidence = _confidence(event.get("confidence"))
    if confidence is None or confidence < PRIORITY_MIN_CONFIDENCE:
        return None
    alert = event.get("alert")
    episode = alert.get("episode") if isinstance(alert, dict) else None
    key = event.get("event_key")
    if isinstance(episode, str) and episode:
        identity = (device_id, "episode", episode[:128])
    elif isinstance(key, str) and key:
        identity = (device_id, "key", key[:128])
    else:
        return None  # nothing proves this is a distinct occurrence
    return Priority(identity=identity, scope=(device_id, event_type))


class NotificationGate:
    """Per-account rate limit for outbound notifications.

    In memory on purpose. A cooldown is a statement about the last few
    seconds, so it does not need to survive a restart — and persisting it
    would mean a database write on the hot ingest path for something whose
    whole value is that it is cheap. A backend restart at worst allows one
    extra notification.
    """

    # Priority identities remembered per account, oldest evicted first. One
    # episode notifies once; after this many newer ones it could in principle
    # notify again, which needs a device to re-send a days-old episode.
    PRIORITY_MEMORY = 512

    def __init__(self, cooldown_s: float = COOLDOWN_S) -> None:
        self._cooldown_s = cooldown_s
        self._last_sent: dict[int, float] = {}
        self._suppressed: dict[int, int] = {}
        self._priority_seen: dict[int, OrderedDict] = {}
        self._priority_scope_at: dict[int, dict[tuple, float]] = {}
        self._lock = threading.Lock()

    def evaluate(self, user_id: Optional[int], severity: str,
                 now: Optional[float] = None, source: str = "module",
                 priority: Optional[Priority] = None) -> tuple[bool, int]:
        """(may interrupt now, how many were held back since the last one).

        Returns both together because the count is consumed by the act of
        sending: reading it afterwards gives zero, since sending resets it.
        Doing that was the first version of this, and it silently dropped the
        "and 4 more" from every message it was meant to appear on.

        A False first element never means the event is discarded — it is
        already stored, and the timeline shows it. It means only that the
        phone will not buzz for it. Applies to EVERY notification path
        uniformly — this is the one gate cloud/app.py's ingest handler calls
        for both push and SMS, so the two can never disagree.
        """
        if user_id is None:
            return False, 0

        # Something the user explicitly configured always qualifies for
        # CONSIDERATION regardless of severity — it still has to clear the
        # SAME cooldown below. This bypasses the severity filter, not the
        # rate limit: "I asked to be told about this" does not mean "as
        # often as it happens."
        #
        # Severity alone cannot answer "should this interrupt someone". A
        # custom rule defaults to `warning`, which maps to `soft`, which this
        # dropped — so the one event a person asked to be told about was the
        # only one that never arrived, while the preset's own alerts kept
        # coming through. That is the exact opposite of what configuring it
        # meant.
        configured = source == "custom_rule"
        if not configured and severity != CRITICAL_SEVERITY:
            return False, 0

        now = time.time() if now is None else now
        with self._lock:
            if priority is not None and severity == CRITICAL_SEVERITY:
                seen = self._priority_seen.setdefault(user_id, OrderedDict())
                if priority.identity in seen:
                    # The same occurrence again: never a second interruption,
                    # and not "one more" either -- it is the one already sent.
                    return False, 0
                scopes = self._priority_scope_at.setdefault(user_id, {})
                last_scope = scopes.get(priority.scope)
                if last_scope is None or now - last_scope >= self._cooldown_s:
                    return True, self._record_send(user_id, now, priority)
                # This camera already bypassed for this type within the window:
                # the ordinary cooldown below decides.
            last = self._last_sent.get(user_id)
            if last is not None and now - last < self._cooldown_s:
                self._suppressed[user_id] = self._suppressed.get(user_id, 0) + 1
                return False, self._suppressed[user_id]
            if priority is not None and severity != CRITICAL_SEVERITY:
                priority = None  # a configured warning is not a priority event
            return True, self._record_send(user_id, now, priority)

    def _record_send(self, user_id: int, now: float, priority: Optional[Priority]) -> int:
        """Book one notification going out; returns the held count it reports.
        Caller holds the lock."""
        held = self._suppressed.get(user_id, 0)
        self._last_sent[user_id] = now
        self._suppressed[user_id] = 0
        if priority is not None:
            seen = self._priority_seen.setdefault(user_id, OrderedDict())
            seen[priority.identity] = now
            while len(seen) > self.PRIORITY_MEMORY:
                seen.popitem(last=False)
            scopes = self._priority_scope_at.setdefault(user_id, {})
            scopes[priority.scope] = now
            for scope, at in list(scopes.items()):
                if now - at >= self._cooldown_s:
                    del scopes[scope]
            scopes[priority.scope] = now
        return held

    def should_notify(self, user_id: Optional[int], severity: str,
                      now: Optional[float] = None, source: str = "module") -> bool:
        """Whether this event may interrupt `user_id` right now."""
        return self.evaluate(user_id, severity, now, source=source)[0]

    def suppressed_since_last(self, user_id: int) -> int:
        """How many red alerts were recorded but not sent since the last one.

        Reported rather than silently dropped: "and 4 more" is information a
        person can act on, and it is the honest way to say that quietening
        the phone did not quieten the device.
        """
        with self._lock:
            return self._suppressed.get(user_id, 0)

    def reset(self, user_id: Optional[int] = None) -> None:
        """Forget rate-limit state — for tests, and for a manual test send."""
        with self._lock:
            if user_id is None:
                self._last_sent.clear()
                self._suppressed.clear()
                self._priority_seen.clear()
                self._priority_scope_at.clear()
            else:
                self._last_sent.pop(user_id, None)
                self._suppressed.pop(user_id, None)
                self._priority_seen.pop(user_id, None)
                self._priority_scope_at.pop(user_id, None)


# One gate for the process. Notifications are per account, and the limit has to
# be shared across every device that account owns — two cameras in one house
# should not double the interruptions.
gate = NotificationGate()
