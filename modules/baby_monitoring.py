"""Baby monitoring module: presence, safe/restricted zones, and stillness — honestly.

What this module actually detects (and what it refuses to fake) is documented in
core/taxonomy.py under `baby_monitoring`. The short version:

  SUPPORTED: child present/absent, leaving a configured safe zone (crib/play
  area), entering configured restricted zones (stairs/pool/stove — the USER
  draws these; a camera cannot know what a pool is), unusual stillness,
  person-count changes, activity bursts (logged observations), a bottle
  overlapping the child's box (an approximation of "holding", not proof —
  the SAME box-overlap approximation core/rules.py's `holding` predicate
  already uses and discloses elsewhere in the product; nothing infant-model-
  specific about it, which is why it's safe to claim where face state isn't),
  and a hand-held object on a closing trajectory toward the baby's mouth
  region (choking-hazard risk scoring — see _assess_choking_hazard below).
  The "mouth region" is core/detectors.py's upper_region geometric proxy
  (the same one `holding`/`near_mouth` already use elsewhere), not a facial
  landmark: this module still does not claim to see an actual mouth, on the
  same infant-face-model grounds as the DELIBERATELY NOT CLAIMED list below.

  WHICH PERSON IS THE BABY: choking-hazard scoring is the one thing here that
  reasons about the CHILD's own geometry rather than "the person in frame", so
  it needs a target, and it now has to EARN one — see InfantIdentifier below.
  Crib/safe-zone containment, temporal identity, size/position stability and
  relative scale are combined into an explicit decision with a confidence, and
  when no person in frame earns the label the module DECLINES TO SCORE and
  says so (an `infant_unidentified` event, a telemetry column, a
  get_debug_state() breakdown, an on-screen banner) rather than scoring an
  adult. It replaces a "the smallest box is the baby" heuristic that always
  returned something, and therefore silently scored the caregiver whenever the
  infant's box dropped out. Identification is strongest when the user has drawn
  a crib safe zone; with none configured (config.yaml's shipped default) it
  falls back to temporal identity alone, caps its reported confidence, and
  says which it is doing.

  DELIBERATELY NOT CLAIMED: face-covered / face-down detection (adult face
  models are not reliable enough on infants for a safety-critical claim),
  sleeping vs awake, crying (no microphone), or NAMING which small object is
  in a hand — COCO has no "coin"/"button"/"battery"/"bead" class, and a
  curated subset would create false confidence about coverage it doesn't
  have (see core/capabilities.py's objects.small_personal for the same
  reasoning applied product-wide). Choking-hazard risk scoring works around
  this rather than pretending it isn't true: it never asks "what is this
  object", only "how big is it relative to the hand holding it, and is it
  closing on the mouth region" — questions a box detector CAN honestly
  answer even for an object with no COCO class at all (core/hand_perception.
  py's UNKNOWN_OBJECT). Faking identification would be worse than omitting it.

All temporal reasoning goes through core/event_engine.py: nothing here alerts
on a single frame, brief occlusions don't reset progress, and every alert has
an observed → developing → confirmed lifecycle with a resolution.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from core.accel import COCO_NAMES
from core.activity import (
    FLAIL_MIN_PEAK_ACCEL,
    FLAIL_MIN_PEAK_SPEED,
    FLAIL_MIN_REVERSAL_AMPLITUDE,
    FLAIL_MIN_REVERSALS,
    ActivityRecognizer,
    ActivityState,
)
from core.detections import Detection, DetectionFrame
from core.detectors import get_yolo_model, iou, upper_region
from core.event_engine import CONFIRMED, DEVELOPING, OBSERVED, RESOLVED, EventEngine, RuleSpec
from core.events import Event
from core.hand_perception import (
    UNKNOWN_OBJECT,
    HandPerceptionEngine,
    HandPerceptionResult,
    association_score,
)
from core.logging_setup import get_logger
from core.monitoring_state import Capability
from core.tracking import BoxTracker
from core.zones import BoundaryCrossing, Zone, load_zones
from modules.base import VisionModule, register_module

_PERSON_CLASS = 0  # COCO
_BOTTLE_CLASS = next(cid for cid, name in COCO_NAMES.items() if name == "bottle")

# How many recent per-frame classifications a held object's label is smoothed
# over, and how many of them must agree before it's trusted (see
# _smoothed_hold_label). A tight, close-up hand-ROI crop classifies right at
# the confidence margin, so a single frame's opinion is not reliable evidence
# on its own -- but consistent agreement across several frames is.
_HOLD_LABEL_HISTORY_WINDOW = 5
_HOLD_LABEL_MIN_VOTES = 3


def _smoothed_hold_label(history: "deque[str]") -> str:
    """The label recent observations actually agree on, or UNKNOWN_OBJECT.

    Deliberately a plurality-with-a-floor, not "whatever the last frame said":
    UNKNOWN_OBJECT is itself a real, honest observation (the classifier
    wasn't confident that frame) and must be able to win the vote same as any
    class name, rather than being filtered out before counting -- a hand
    genuinely holding something the model can't confidently name should
    report as unknown, not flicker to whichever class happened to win a
    single frame.
    """
    if not history:
        return UNKNOWN_OBJECT
    counts: dict[str, int] = {}
    for label in history:
        counts[label] = counts.get(label, 0) + 1
    label, votes = max(counts.items(), key=lambda item: item[1])
    return label if votes >= _HOLD_LABEL_MIN_VOTES else UNKNOWN_OBJECT


# --- choking-hazard risk scoring --------------------------------------------
# "object detected + held in hand + closing on the mouth + small relative to
# the hand = high risk" (product spec), built ENTIRELY from signals this
# module already computes elsewhere -- no new inference, no object
# classification, no infant facial landmarks. See _assess_choking_hazard.

#: An object's box diagonal at or below this fraction of the holding hand's
#: own diagonal counts as fully "small" for risk purposes -- a coin, button,
#: battery, or bead pinched between fingers is much smaller than the hand
#: itself. A ratio, not a pixel size, so it means the same thing near or far
#: from the camera (the same reasoning core/hand_perception.py's ROI sizing
#: and core/activity.py's motion thresholds use).
SMALL_OBJECT_MAX_DIAGONAL_RATIO = 0.7
#: _size_factor's floor for a large object -- never zero. A toy too big to
#: swallow moving into an infant's mouth is still worth flagging, just less
#: urgently than something that actually fits, so "large" fades the risk
#: rather than erasing it.
#:
#: Lowered from 0.35 alongside the risk threshold coming down to its
#: arithmetically reachable range (see _choking_hazard_risk_threshold): the
#: gate and this floor have to move together, or dropping the gate to where
#: a REAL hazard can reach it would drag every oversized toy over the line
#: with it. The floor fell by less than the gate did, so a genuine
#: small-object hazard is strictly easier to detect than before, and a large
#: one strictly harder.
_SIZE_FACTOR_FLOOR = 0.25
#: How close an object must get to the mouth region, in units of the baby's
#: own box diagonal (scale-invariant the same way as above), before
#: proximity alone starts contributing meaningful risk. 1.0 means "roughly
#: one baby-box-diagonal away or closer starts to matter"; risk fades to
#: zero beyond that, same shape as core/hand_perception.py's proximity term.
#: Tightened from 1.4 (was treating anywhere on roughly the upper half of the
#: body as mouth-proximate -- too generous for a signal meant to mean "near
#: the mouth specifically", found live alongside the false-alert review that
#: also tightened MOUTH_ZONE_FRACTION below).
MOUTH_PROXIMITY_RANGE = 1.2
#: The fraction of the (possibly inferred) baby's box treated as the mouth
#: region -- see core/detectors.py's upper_region. Wider than that
#: function's own 0.35 default because a reclined/lying infant (the common
#: crib-cam framing) doesn't present the same tight, upright head-in-top-
#: third geometry an adult standing at a driver/security camera does. Still
#: tightened from 0.4 to 0.3 (was reading as far down as the upper chest on
#: a typical crib-cam framing, not just the head) -- see the false-alert
#: review this constant was tuned alongside.
MOUTH_ZONE_FRACTION = 0.3


@dataclass(frozen=True)
class ChokingHazardAssessment:
    """One frame's read on one hand's held object, for choking-hazard risk.

    Carries every signal the risk score was built from, not just the score
    itself -- "why did/didn't this fire" (an explicit product requirement)
    needs the breakdown, not a single opaque number. See get_debug_state().
    """

    side: str
    held: bool
    object_label: str = UNKNOWN_OBJECT
    object_track_id: Optional[int] = None
    distance_to_mouth_norm: Optional[float] = None
    approaching: Optional[bool] = None
    size_factor: float = 0.0
    association_confidence: float = 0.0
    risk_score: float = 0.0
    reason: str = "nothing held"


# --- positive infant identification -----------------------------------------
# REPLACES the original `_infer_baby_box`, which returned the SMALLEST person
# box as "the baby". That was a guess dressed as an answer: it always returned
# something, so when a marginal-confidence infant box fell below the detector
# threshold while a caregiver was in frame, the CAREGIVER became "the baby" and
# choking-hazard risk was scored against an adult's mouth region and body
# diagonal. Measured: one byte-identical real hazard (a small object held at
# the infant's mouth, association 0.38) either fired or was missed purely
# according to where the adult happened to be standing --
#
#     caregiver leaning over the crib .......... 0.380  FIRES
#     caregiver close to camera, filling frame . 0.345  FIRES
#     caregiver standing beside the crib ....... 0.314  FIRES
#     caregiver across the room, left .......... 0.238  MISSED
#     caregiver across the room, seated ........ 0.198  MISSED
#     caregiver in the far corner, small ....... 0.000  MISSED ENTIRELY
#
# -- a safety decision that was non-deterministic with respect to the hazard
# itself. It gets worse, not better, on the NPU: the Hailo backend produces
# more spurious multi-person boxes than CPU (12.7% vs 7.2% on single-person
# images, measured on hardware), so the wrong-target path triggers MORE often
# there.
#
# What replaces it is positive identification: a candidate has to earn the
# label "infant" from evidence, and when no candidate earns it the module says
# so and DECLINES TO SCORE rather than scoring an adult. Declining is not the
# rejected `if len(boxes) == 1: return None` one-liner -- that trades a
# wrong-target score for a silent no-score, and person_absent does not cover it
# (a caregiver in frame means the frame is emphatically not person-absent).
# This decline is a reasoned outcome with a stated reason, a confidence, a
# per-signal breakdown in get_debug_state(), a telemetry column, an on-screen
# banner, AND its own `infant_unidentified` event, so an operator can see that
# monitoring is degraded instead of mistaking silence for safety.

#: How much of a candidate's box must lie inside a user-drawn SAFE zone (the
#: crib/play area) before it can be the infant at all. Deliberately near-total
#: containment rather than "the feet point is inside": an infant in a crib is
#: ENTIRELY within the crib region, while an adult leaning into it is not --
#: measured on the sweep placements above, the leaning caregiver sits at 0.80
#: containment and every other placement well below that, so 0.85 separates
#: "in the crib" from "reaching into the crib" with margin on both sides. The
#: 0.15 slack absorbs a box that overhangs a hand-drawn polygon slightly.
INFANT_ZONE_MIN_CONTAINMENT = 0.85
#: Track age at which the persistence signal saturates. The infant is the
#: subject that has been there continuously; a caregiver arrives and leaves.
INFANT_PERSISTENCE_FULL_S = 5.0
#: How much recent history the size/position stability signal looks at.
INFANT_STABILITY_WINDOW_S = 2.0
#: Box-diagonal drift (as a fraction of the mean diagonal) and centroid drift
#: (in diagonals) at which the stability signal reaches zero. An infant's box
#: is small AND holds its size and place; an adult's changes fast as they move.
INFANT_SIZE_DRIFT_FULL = 0.4
INFANT_POSITION_DRIFT_FULL = 0.75
#: Frame fraction at which the "small subject" prior reaches zero. Weakest of
#: the signals ON PURPOSE and weighted accordingly -- a caregiver across the
#: room is genuinely smaller in frame than an infant close to the lens, which
#: is exactly how the old smallest-box heuristic failed. It informs, it never
#: decides.
INFANT_FRAME_FRACTION_FULL = 0.25
#: Relative weights of the identification signals, in the task's own order of
#: expected value. A signal that cannot be computed this frame (no safe zone
#: configured, too little history for stability, only one person in frame for
#: relative scale) is DROPPED and the remaining weights renormalized, rather
#: than being scored as zero -- "not measurable" and "measured badly" are
#: different facts, and conflating them is how the old heuristic got confident
#: about a guess.
INFANT_ID_WEIGHTS = {"zone": 0.50, "persistence": 0.20, "stability": 0.20, "scale": 0.10}
#: How fast a track's box may change size (fraction of its own diagonal per
#: second) and move (its own diagonals per second) and still be believed to be
#: the SAME subject. Beyond either, the identity claim is broken and the track
#: has to earn the infant label again from scratch.
#:
#: This is not belt-and-braces, it is load-bearing. core/tracking.py's matcher
#: is nearest-centroid within 1.2 box diagonals and is read-only from here --
#: measured, it happily re-matches EVERY one of the six caregiver placements
#: onto the infant's own track the frame the infant's box drops out (the far
#: corner caregiver, 500px away, still lands at 1.01 diagonals). Without this
#: check the caregiver silently INHERITS the infant's track id and its
#: accumulated age, and temporal identity -- the strongest signal available
#: with no crib zone drawn -- hands the wrong-target bug straight back. The
#: documented failure mode of a centroid matcher ("two ids swap when people
#: cross") is merely visible and bounded elsewhere in this product; here it is
#: a safety decision, so it gets checked rather than tolerated.
#:
#: Generous on purpose: a squirming infant, a rolling one (rolling changes a
#: box's aspect, not its diagonal), and ordinary detector wobble all sit far
#: below these, while the measured swaps sit far above (slowest: 1.85/s size,
#: 8.8/s movement). A false break costs one re-qualification, which with a
#: crib zone configured completes on the very next frame.
INFANT_IDENTITY_MAX_SIZE_RATE = 2.0
INFANT_IDENTITY_MAX_MOVE_RATE = 1.5
#: The shortest time baseline the two rates above are measured over. They used
#: to divide a per-detection box change by the time since the previous
#: _reason() call, one frame. A detector's box jitter is a fixed amount per
#: detection, so dividing it by 1/fps made the "rate" scale with frame rate.
#: Measured on a lone, motionless infant with no crib zone and 2-3% box jitter:
#: identified 99.5% of the time at 10 fps, 45% at 15 fps, and 0-9% at 30 fps
#: (every frame broke its own identity). A real swap is a step change of
#: 18-64% in size and/or 0.9+ diagonals of movement, so it still clears the
#: rates over 0.2 s with a wide margin, while jitter over 0.2 s does not come
#: close at any frame rate.
_IDENTITY_MIN_BASELINE_S = 0.2
#: A second person box with at least this fraction of its own area inside the
#: identified infant's box is a duplicate detection of the infant (the Hailo
#: backend emits these on 12.7-16% of single-person frames), not "somebody
#: else seen alongside the infant". Recording a duplicate as not-the-infant
#: used to bar the infant itself for as long as that track lived, if the
#: infant's next box happened to match the duplicate's track.
INFANT_DUPLICATE_MIN_OVERLAP = 0.8
#: Bonus for the track already established as the infant. This is temporal
#: identity, the strongest signal available with no safe zone configured (and
#: config.yaml ships `zones: {}`): once a subject has been identified as the
#: infant, it stays the infant for as long as its track lives, and every OTHER
#: person seen in frame ALONGSIDE it is recorded as definitively not-the-infant
#: -- so when the infant's box drops out, the caregiver standing there cannot
#: inherit the label no matter how small or still they are.
INFANT_INCUMBENCY_BONUS = 0.35
#: A candidate must reach this to be called the infant...
INFANT_ID_MIN_CONFIDENCE = 0.5
#: ...and must beat the runner-up by this much. Two candidates equally
#: consistent with an infant means the module does not know which is which,
#: and saying so is the entire point of this rewrite.
INFANT_ID_MIN_MARGIN = 0.12
#: With NO safe zone configured, a candidate that is not already the incumbent
#: must be observed at least this long before it can be identified at all --
#: there is no geometry to appeal to, so persistence has to be earned rather
#: than assumed. Costs a short warm-up at startup; buys not labelling whichever
#: person happens to be in the first frame "the baby".
INFANT_NO_ZONE_MIN_OBSERVATION_S = 3.0
#: How long a track that had the infant's identity BROKEN on it (see
#: _identity_broken) is barred from being called the infant again on temporal
#: evidence alone. A continuity break means "the box on this track is not the
#: subject that was on it a moment ago", so the survivor is a different person
#: until proven otherwise -- but a permanent bar is unsafe in the other
#: direction (a genuine infant whose own box jumps past the rate limits would
#: be disqualified forever), so it expires.
#:
#: Deliberately LONGER than infant_unidentified_warn_s (20s): with no crib zone
#: there is no geometry to appeal to, and a lone stationary adult really is
#: indistinguishable from a baby by box shape alone -- that is an information
#: limit, not a bug to code around. So the operator is TOLD monitoring is
#: degraded before the module resumes scoring at capped confidence, rather than
#: after. Zone-qualified candidates bypass the quarantine entirely: crib
#: containment is independent positive evidence, not an assumption.
log = get_logger("baby_monitoring")

INFANT_REACQUIRE_S = 30.0

#: How much earlier than `infant_reacquire_s` the `infant_unidentified` warning
#: must land. Not cosmetic: if the warning arrives after the quarantine expires,
#: scoring resumes against a person the module was not confident about while the
#: operator has still heard nothing. A margin rather than a bare `<` so the two
#: cannot land in the same frame and race.
_WARN_BEFORE_REACQUIRE_MARGIN_S = 5.0
#: ...and identification confidence is capped, because without a crib zone
#: this is persistence and stability only. Above INFANT_ID_MIN_CONFIDENCE (so
#: the module still works out of the box) but visibly short of certain, and
#: the reason string says why.
INFANT_NO_ZONE_MAX_CONFIDENCE = 0.6


@dataclass(frozen=True)
class InfantIdentification:
    """Which person box is the infant's, how sure the module is, and why.

    `identified=False` with `box=None` is a first-class, REPORTED outcome, not
    an error path: it means people are in frame but none of them earned the
    label, so nothing infant-specific (choking-hazard risk above all) may be
    scored this frame. Everything the decision was made from travels with it,
    for get_debug_state() and the operator-facing event.
    """

    box: Optional[tuple[int, int, int, int]]
    identified: bool
    confidence: float
    reason: str
    signals: dict
    people_in_frame: int = 0
    eligible: int = 0
    track_id: Optional[int] = None
    rejected: tuple[str, ...] = ()


def _zone_containment(
    box: tuple[float, float, float, float], zones: list[Zone],
    frame_w: int, frame_h: int, samples: int = 5,
) -> float:
    """Fraction of `box` lying inside the union of `zones`, by grid sampling.

    Deliberately an AREA fraction rather than core/zones.py's own
    `contains_box` feet-point test. The feet point answers "is this person
    standing in the area", which is the right question for a restricted zone
    and the wrong one here: an adult leaning over a crib has their feet on the
    floor beside it (feet-point outside, so the test would say "not in the
    crib") while an adult crouched at the crib side may put their feet inside
    it. How much of the SUBJECT is in the crib is the question that actually
    separates "the infant lying in the crib" from "the caregiver reaching into
    it", and it degrades gracefully instead of flipping on one pixel.
    """
    x1, y1, x2, y2 = box
    if not zones or x2 <= x1 or y2 <= y1:
        return 0.0
    fw, fh = max(frame_w, 1), max(frame_h, 1)
    inside = 0
    for i in range(samples):
        px = (x1 + (x2 - x1) * (i + 0.5) / samples) / fw
        for j in range(samples):
            py = (y1 + (y2 - y1) * (j + 0.5) / samples) / fh
            if any(zone.contains(px, py) for zone in zones):
                inside += 1
    return inside / float(samples * samples)


def _shape_stability(history: "deque[tuple[float, float, float, float]]") -> Optional[float]:
    """[0, 1] from recent (t, cx, cy, diagonal) samples: how little this box has
    changed size or moved, in its own diagonal units so it means the same thing
    near or far from the camera. None when there is too little history to say --
    an honestly unavailable signal, not a zero one.
    """
    if len(history) < 3:
        return None
    diagonals = [sample[3] for sample in history]
    mean_diagonal = sum(diagonals) / len(diagonals)
    if mean_diagonal <= 1e-6:
        return None
    size_drift = (max(diagonals) - min(diagonals)) / mean_diagonal
    _, x0, y0, _ = history[0]
    position_drift = max(
        math.hypot(sample[1] - x0, sample[2] - y0) for sample in history
    ) / mean_diagonal
    return max(0.0, 1.0 - 0.5 * (
        min(1.0, size_drift / INFANT_SIZE_DRIFT_FULL)
        + min(1.0, position_drift / INFANT_POSITION_DRIFT_FULL)
    ))


def _contained_fraction(inner: tuple, outer: tuple) -> float:
    """Fraction of `inner`'s own area lying inside `outer` (0 for a degenerate box)."""
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer
    area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if area <= 0:
        return 0.0
    overlap = max(0.0, min(ix2, ox2) - max(ix1, ox1)) * max(0.0, min(iy2, oy2) - max(iy1, oy1))
    return overlap / area


def _scale_score(area: float, frame_area: float, largest_area: float) -> float:
    """[0, 1] "reads like a small subject": part frame fraction, part size
    relative to the largest person in frame. The relative half is unavailable
    (and omitted) when this IS the largest box, which is the single-person
    case the old heuristic silently got wrong."""
    frame_score = max(0.0, 1.0 - (area / max(frame_area, 1.0)) / INFANT_FRAME_FRACTION_FULL)
    if largest_area <= area or largest_area <= 0:
        return frame_score
    return (frame_score + (largest_area - area) / largest_area) / 2.0


class InfantIdentifier:
    """Decides, each frame, which person box is the infant's -- or that none is.

    Stateful on purpose: the two strongest signals available here are temporal
    (how long has this subject been there; is this the same subject as last
    frame), and neither exists in a single frame's list of boxes. Person boxes
    go through core/tracking.py's BoxTracker (read-only, shared with the rest of
    the product) so "the same subject" is a real, id-bearing claim rather than
    a coincidence of ordering.
    """

    def __init__(
        self, safe_zones: list[Zone], *,
        min_containment: float = INFANT_ZONE_MIN_CONTAINMENT,
        min_confidence: float = INFANT_ID_MIN_CONFIDENCE,
        min_margin: float = INFANT_ID_MIN_MARGIN,
        min_observation_s: float = INFANT_NO_ZONE_MIN_OBSERVATION_S,
        reacquire_s: float = INFANT_REACQUIRE_S,
    ) -> None:
        self.safe_zones = list(safe_zones)
        self.min_containment = min_containment
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.min_observation_s = min_observation_s
        self.reacquire_s = reacquire_s
        self._tracker = BoxTracker()
        self._history: dict[int, deque] = {}
        #: When each track's identity last (re)started -- normally its
        #: first_seen, but reset by a continuity break so a track that has had
        #: somebody else's box grafted onto it cannot spend the previous
        #: subject's accumulated age. See _identity_broken.
        self._identity_since: dict[int, float] = {}
        #: The track currently believed to be the infant, or None.
        self._infant_track_id: Optional[int] = None
        #: Track id -> time until which it may not be called the infant on
        #: temporal evidence, after the infant's identity broke on it. See
        #: INFANT_REACQUIRE_S.
        self._quarantine: dict[int, float] = {}
        #: Tracks seen in frame AT THE SAME TIME as an identified infant, and
        #: therefore known to be somebody else. This is what stops a caregiver
        #: inheriting the label the moment the infant's box drops out.
        self._not_the_infant: set[int] = set()

    @staticmethod
    def _identity_broken(
        previous: tuple[float, float, float, float],
        cx: float, cy: float, diagonal: float, now: float,
    ) -> bool:
        """Has this track's box changed too fast to still be the same subject?

        `previous` is the sample from _identity_reference: at least
        _IDENTITY_MIN_BASELINE_S old where history allows, and the elapsed
        time is never taken as shorter than that. A per-frame delta divided by
        one frame interval makes detector jitter look faster the higher the
        frame rate. See _IDENTITY_MIN_BASELINE_S and
        INFANT_IDENTITY_MAX_SIZE_RATE.
        """
        prev_t, px, py, prev_diagonal = previous
        if now < prev_t or prev_diagonal <= 1e-6:
            return False
        dt = max(now - prev_t, _IDENTITY_MIN_BASELINE_S)
        size_rate = abs(diagonal - prev_diagonal) / prev_diagonal / dt
        move_rate = math.hypot(cx - px, cy - py) / prev_diagonal / dt
        return size_rate > INFANT_IDENTITY_MAX_SIZE_RATE or move_rate > INFANT_IDENTITY_MAX_MOVE_RATE

    @staticmethod
    def _identity_reference(history: "deque", now: float) -> tuple[float, float, float, float]:
        """The most recent sample at least _IDENTITY_MIN_BASELINE_S old, or the
        oldest one if the track is younger than that."""
        for sample in reversed(history):
            if now - sample[0] >= _IDENTITY_MIN_BASELINE_S:
                return sample
        return history[0]

    def update(
        self, boxes: list[tuple[int, int, int, int]], confidences: list[float],
        w: int, h: int, now: float,
    ) -> InfantIdentification:
        aspect = w / max(h, 1)
        detections = [
            ("person", tuple(box), confidences[i] if i < len(confidences) else 1.0)
            for i, box in enumerate(boxes)
        ]
        matched = self._tracker.update(detections, now, aspect)
        live = {track.track_id for track in self._tracker.tracks}
        self._not_the_infant &= live
        self._history = {tid: hist for tid, hist in self._history.items() if tid in live}
        self._identity_since = {tid: t for tid, t in self._identity_since.items() if tid in live}
        self._quarantine = {tid: t for tid, t in self._quarantine.items() if tid in live}
        if self._infant_track_id is not None and self._infant_track_id not in live:
            # The tracker has given up on it (past its own lost_grace_s), so the
            # infant must be positively re-identified rather than assumed.
            self._infant_track_id = None

        for track in matched:
            history = self._history.setdefault(track.track_id, deque())
            cx, cy = track.centroid
            if history and self._identity_broken(
                self._identity_reference(history, now), cx, cy, track.diagonal, now,
            ):
                # Somebody else's box has almost certainly been grafted onto
                # this track. Forget everything the track had accumulated: it
                # is an unknown subject again, and must re-qualify. That
                # includes being "known somebody else". If the infant's box is
                # what landed on a caregiver's track (a pick-up and put-down),
                # keeping that mark would bar the infant for as long as the
                # track lives.
                history.clear()
                self._identity_since[track.track_id] = now
                self._not_the_infant.discard(track.track_id)
                if self._infant_track_id == track.track_id:
                    self._infant_track_id = None
                    self._quarantine[track.track_id] = now + self.reacquire_s
            self._identity_since.setdefault(track.track_id, track.first_seen)
            history.append((now, cx, cy, track.diagonal))
            while history and now - history[0][0] > INFANT_STABILITY_WINDOW_S:
                history.popleft()

        if not matched:
            return InfantIdentification(
                box=None, identified=False, confidence=0.0,
                reason="no person detected in frame", signals={}, people_in_frame=0,
            )

        # Only tracks matched THIS frame are candidates. A track kept alive
        # through a miss has its last box FROZEN in place, and scoring a
        # safety decision against a position that has not actually been
        # re-observed is precisely the stale-state failure this whole change
        # exists to remove (the module already applies the same rule to its
        # item tracker, see `matched_this_frame` in _reason).
        frame_area = float(max(w, 1) * max(h, 1))
        areas = {
            track.track_id: float(max(0, track.box[2] - track.box[0]) * max(0, track.box[3] - track.box[1]))
            for track in matched
        }
        largest_area = max(areas.values())

        scored: list[tuple[float, object, dict]] = []
        rejected: list[str] = []
        every_candidate: list[dict] = []
        zone_qualified_ids: dict[int, bool] = {}
        for track in matched:
            # NOT track.age_s: a track whose identity was broken above spends
            # its own time, not the previous subject's. See _identity_broken.
            age_s = max(0.0, now - self._identity_since.get(track.track_id, track.first_seen))
            signals: dict = {
                "track_id": track.track_id,
                "age_s": round(age_s, 2),
                "detection_confidence": round(track.confidence, 3),
            }
            available: dict[str, float] = {}
            reject: Optional[str] = None

            zone_qualified = False
            zone_reject: Optional[str] = None
            if self.safe_zones:
                containment = _zone_containment(track.box, self.safe_zones, w, h)
                signals["zone_containment"] = round(containment, 3)
                available["zone"] = containment
                zone_qualified = containment >= self.min_containment
                if not zone_qualified:
                    zone_reject = f"only {containment:.0%} inside the safe zone (needs {self.min_containment:.0%})"
            zone_qualified_ids[track.track_id] = zone_qualified

            # Crib containment is independent positive evidence. It overrides
            # "seen alongside the infant", which is only temporal evidence, the
            # same way it overrides the quarantine below. Otherwise one stray
            # mark (for example a duplicate box on the infant that the infant's
            # next box then matched) bars a baby lying fully inside its own
            # crib indefinitely.
            if track.track_id in self._not_the_infant and not zone_qualified:
                reject = "seen in frame alongside the infant, so this is somebody else"
            elif zone_reject is not None:
                reject = zone_reject

            # Crib containment is independent positive evidence, so it clears a
            # quarantine; temporal evidence alone does not, because temporal
            # evidence is exactly what the continuity break invalidated.
            quarantined_until = self._quarantine.get(track.track_id, 0.0)
            if reject is None and not zone_qualified and quarantined_until > now:
                reject = (
                    "the infant's identity broke on this track, so it is a different subject "
                    f"until re-established ({quarantined_until - now:.0f}s left)"
                )

            persistence = min(1.0, age_s / INFANT_PERSISTENCE_FULL_S)
            signals["persistence"] = round(persistence, 3)
            available["persistence"] = persistence

            stability = _shape_stability(self._history.get(track.track_id, deque()))
            signals["stability"] = None if stability is None else round(stability, 3)
            if stability is not None:
                available["stability"] = stability

            scale = _scale_score(areas[track.track_id], frame_area, largest_area)
            signals["scale"] = round(scale, 3)
            available["scale"] = scale

            incumbent = track.track_id == self._infant_track_id
            signals["incumbent"] = incumbent
            if (
                reject is None and not self.safe_zones and not incumbent
                and age_s < self.min_observation_s
            ):
                reject = (
                    f"no safe zone configured and only observed for {age_s:.1f}s "
                    f"(needs {self.min_observation_s:.1f}s to identify positively)"
                )

            weight_total = sum(INFANT_ID_WEIGHTS[name] for name in available)
            base = (
                sum(INFANT_ID_WEIGHTS[name] * value for name, value in available.items()) / weight_total
                if weight_total > 0 else 0.0
            )
            score = min(1.0, base + (INFANT_INCUMBENCY_BONUS if incumbent else 0.0))
            signals["score"] = round(score, 3)
            every_candidate.append(signals)
            if reject is not None:
                signals["rejected"] = reject
                rejected.append(f"#{track.track_id}: {reject}")
            else:
                scored.append((score, track, signals))

        all_signals = {"candidates": every_candidate}
        if not scored:
            return InfantIdentification(
                box=None, identified=False, confidence=0.0,
                reason="no person in frame could be positively identified as the infant",
                signals=all_signals, people_in_frame=len(matched), eligible=0,
                rejected=tuple(rejected),
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_track, _ = scored[0]
        cap = 1.0 if self.safe_zones else INFANT_NO_ZONE_MAX_CONFIDENCE
        confidence = min(best_score, cap)

        # A quarantined track in frame is the subject the infant's identity
        # just broke on, and it is as likely to be the infant as anyone else.
        # Without this, a pick-up and put-down with no crib zone went wrong
        # every time. The infant came back on its own (now quarantined) track,
        # and the caregiver who stepped aside got a fresh track that qualified
        # on 3 s of persistence alone. The CAREGIVER was identified as the
        # infant within 3 s, the real infant was then recorded as not-the-
        # infant, and choking risk was scored against the adult with no
        # infant_unidentified warning at all. Decline instead, on temporal
        # evidence alone, until the quarantine has run out. Crib containment
        # and incumbency are not temporal-only and are unaffected.
        if best_track.track_id != self._infant_track_id and not zone_qualified_ids.get(best_track.track_id):
            quarantined = [
                track.track_id for track in matched
                if track.track_id != best_track.track_id and self._quarantine.get(track.track_id, 0.0) > now
            ]
            if quarantined:
                return InfantIdentification(
                    box=None, identified=False, confidence=round(confidence, 3),
                    reason=(
                        f"the infant's identity broke on track #{quarantined[0]}, which is still in "
                        f"frame -- cannot tell whether #{best_track.track_id} or #{quarantined[0]} "
                        f"is the infant until that is re-established"
                    ),
                    signals=all_signals, people_in_frame=len(matched), eligible=len(scored),
                    rejected=tuple(rejected),
                )

        if best_score < self.min_confidence:
            return InfantIdentification(
                box=None, identified=False, confidence=round(confidence, 3),
                reason=(
                    f"best candidate scored {best_score:.2f}, below the "
                    f"{self.min_confidence:.2f} needed to call it the infant"
                ),
                signals=all_signals, people_in_frame=len(matched), eligible=len(scored),
                rejected=tuple(rejected),
            )
        if len(scored) > 1 and best_score - scored[1][0] < self.min_margin:
            return InfantIdentification(
                box=None, identified=False, confidence=round(confidence, 3),
                reason=(
                    f"{len(scored)} people are equally consistent with being the infant "
                    f"({best_score:.2f} vs {scored[1][0]:.2f}) -- cannot tell them apart"
                ),
                signals=all_signals, people_in_frame=len(matched), eligible=len(scored),
                rejected=tuple(rejected),
            )

        self._infant_track_id = best_track.track_id
        for track in matched:
            if track.track_id == best_track.track_id:
                continue
            if _contained_fraction(track.box, best_track.box) >= INFANT_DUPLICATE_MIN_OVERLAP:
                continue  # a duplicate detection of the infant, not somebody else
            self._not_the_infant.add(track.track_id)
        reason = (
            f"identified (track #{best_track.track_id}, score {best_score:.2f})"
            if self.safe_zones else
            f"identified (track #{best_track.track_id}, score {best_score:.2f}); no safe zone "
            f"configured, so this rests on persistence and stability alone -- draw a crib "
            f"safe zone for a stronger identification"
        )
        return InfantIdentification(
            box=tuple(int(v) for v in best_track.box), identified=True,
            confidence=round(confidence, 3), reason=reason, signals=all_signals,
            people_in_frame=len(matched), eligible=len(scored), track_id=best_track.track_id,
            rejected=tuple(rejected),
        )


def _size_factor(object_diagonal: float, hand_diagonal: float) -> float:
    """[_SIZE_FACTOR_FLOOR, 1.0]: how much a held object's size, RELATIVE to
    the hand holding it, should weight choking-hazard risk.

    No object classification involved: a coin and an unclassified
    UNKNOWN_OBJECT of the same relative size score identically, which is the
    point (see the module docstring on why this repo won't claim to NAME
    small objects even though it can flag their presence and size honestly).
    """
    if hand_diagonal <= 1e-6:
        return _SIZE_FACTOR_FLOOR
    ratio = object_diagonal / hand_diagonal
    if ratio <= SMALL_OBJECT_MAX_DIAGONAL_RATIO:
        return 1.0
    # Squared, not linear: "give higher priority to small objects" is the
    # product requirement, and the old linear falloff left a toy 1.6x the
    # hand's own size holding 44% of a swallowable object's risk -- close
    # enough that no single risk threshold could separate a big toy at the
    # mouth from a genuine choking hazard a fraction of a body-diagonal
    # away. Diagonals are a linear measure of what is really a volume
    # problem, so squaring is also the better physical analogue.
    return max(_SIZE_FACTOR_FLOOR, (SMALL_OBJECT_MAX_DIAGONAL_RATIO / ratio) ** 2)


def _point_to_box_distance(
    point: tuple[float, float], box: tuple[float, float, float, float], aspect: float = 1.0,
) -> float:
    """Straight-line distance from `point` to the nearest edge of `box` (0 if
    `point` is already inside it) — the standard clamped point-to-rectangle
    distance, aspect-corrected the same way core/tracking.py's velocity/
    distance math already is elsewhere in this product."""
    px, py = point
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx * aspect, dy)


def _assess_choking_hazard(
    side: str,
    assoc: Optional[tuple],
    hand_track,
    baby_box: Optional[tuple[int, int, int, int]],
    aspect: float,
    no_baby_reason: str = "no baby detected in frame this frame",
) -> ChokingHazardAssessment:
    """Everything about one hand's held object that matters for choking-hazard
    risk, computed from signals this module already has (hand-object
    association, box trackers with trail/velocity) — no new inference.

    Deliberately multiplicative once every factor is known, matching
    core/hand_perception.py's association_score for the same reason: this is
    a claim that several things are true AT ONCE (held AND small AND closing
    on the mouth), not a claim that a strong reading on one axis should be
    able to paper over a weak one on another. A large, stationary,
    far-from-the-mouth object must not score high just because it happens to
    be confidently tracked.

    `baby_box=None` means the caller (InfantIdentifier) could not positively
    identify the infant, and `no_baby_reason` carries WHY -- "nobody in frame"
    and "people in frame but none of them is identifiably the infant" are very
    different situations for an operator, and the second one used to be scored
    against an adult instead of reported.
    """
    if assoc is None:
        return ChokingHazardAssessment(side=side, held=False, reason="nothing held")
    object_track, association_confidence = assoc
    if baby_box is None:
        return ChokingHazardAssessment(
            side=side, held=True, object_label=object_track.label, object_track_id=object_track.track_id,
            association_confidence=association_confidence, reason=no_baby_reason,
        )
    x1, y1, x2, y2 = baby_box
    baby_diagonal = math.hypot((x2 - x1) * aspect, y2 - y1)
    if baby_diagonal <= 1e-6:
        return ChokingHazardAssessment(
            side=side, held=True, object_label=object_track.label, object_track_id=object_track.track_id,
            association_confidence=association_confidence, reason="degenerate baby box",
        )
    mouth_zone = upper_region(baby_box, MOUTH_ZONE_FRACTION)
    mx1, my1, mx2, my2 = mouth_zone
    mouth_center = ((mx1 + mx2) / 2.0, (my1 + my2) / 2.0)

    distance = _point_to_box_distance(object_track.centroid, mouth_zone, aspect)
    distance_norm = distance / baby_diagonal
    proximity_factor = max(0.0, 1.0 - distance_norm / MOUTH_PROXIMITY_RANGE)

    # Tightened from (True->1.0, None->0.5, False->0.2): the product spec is
    # "moving toward mouth", not "not obviously moving away" -- an
    # insufficient-trail read (None, e.g. an object just barely picked up
    # this frame) must not carry nearly as much weight as an actually
    # observed closing trajectory. Ambiguous evidence now sits close to,
    # not far above, the "moving away" reading it was previously double the
    # size of.
    approaching = object_track.approaching(mouth_center, aspect)
    trajectory_factor = 1.0 if approaching else (0.25 if approaching is None else 0.15)

    hand_diagonal = hand_track.diagonal if hand_track is not None else 0.0
    size_factor = _size_factor(object_track.diagonal, hand_diagonal)

    risk = association_confidence * size_factor * proximity_factor * trajectory_factor
    reason = (
        f"distance_norm={distance_norm:.2f} approaching={approaching} "
        f"size_factor={size_factor:.2f} proximity_factor={proximity_factor:.2f}"
    )
    return ChokingHazardAssessment(
        side=side, held=True, object_label=object_track.label, object_track_id=object_track.track_id,
        distance_to_mouth_norm=round(distance_norm, 3), approaching=approaching,
        size_factor=round(size_factor, 3), association_confidence=round(association_confidence, 3),
        risk_score=round(max(0.0, min(1.0, risk)), 3), reason=reason,
    )


# COCO class name -> label used on the generic "holding_object" event's detail
# text. Configurable (`object_classes` in config.yaml, mirrors
# driver_attention.py's `yolo_classes`) and shares the SAME detector pass
# already running for person/bottle -- no added inference cost. Bottle keeps
# its own dedicated "holding_bottle" event (feeding is the single most
# safety-relevant "holding" signal in this mode, and existing rules/tests
# depend on that exact name); everything here fires the shared, generic
# event instead of one event type per class.
#
# "keys" is deliberately absent: COCO has no such class, and this module's
# own principle (see the module docstring's DELIBERATELY NOT CLAIMED list) is
# to refuse claiming detection capability the model doesn't actually have,
# rather than silently no-op on a class nothing will ever match.
DEFAULT_OBJECT_CLASSES: dict[str, str] = {
    "cell phone": "phone",
    "cup": "cup",
    "wine glass": "cup",
    "bowl": "bowl",
    "banana": "food",
    "apple": "food",
    "orange": "food",
    "sandwich": "food",
    "hot dog": "food",
    "pizza": "food",
    "donut": "food",
    "cake": "food",
    "fork": "utensil",
    "knife": "utensil",
    "spoon": "utensil",
    "scissors": "hazard",
    "remote": "object",
}


@register_module("baby_monitoring")
class BabyMonitoringModule(VisionModule):
    """Child-safety monitoring: zones + presence + stillness with staged confirmation."""

    name = "baby_monitoring"

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self._confidence_threshold = float(config.get("confidence_threshold", 0.4))
        self._detect_every_n = max(1, int(config.get("detect_every_n_frames", 2)))
        self._still_max_motion = float(config.get("still_max_motion", 0.015))
        # Defaults TRUE: in a baby-monitoring deployment the child not being
        # detected at all is the single most alarming observation this module
        # can make (covered by a blanket, face-down in bedding, rolled where
        # the small low-contrast box is lost), and person_absent is the only
        # rule that reports it. With this false the rule is not even
        # REGISTERED below, so those cases produced zero alertable events for
        # as long as they lasted. An explicit `expect_presence: false` still
        # opts a deployment out.
        self._expect_presence = bool(config.get("expect_presence", True))
        self._weights = config.get("model_weights", "yolo11n.pt")
        self._model = None  # lazy: loaded on first frame (keeps tests light)

        object_class_map: dict[str, str] = dict(config.get("object_classes", DEFAULT_OBJECT_CLASSES))
        self._object_class_ids: dict[int, str] = {}
        for cid, coco_name in COCO_NAMES.items():
            if coco_name in object_class_map:
                self._object_class_ids[cid] = object_class_map[coco_name]
        unmatched = set(object_class_map) - {COCO_NAMES[cid] for cid in self._object_class_ids}
        if unmatched:
            print(
                f"baby_monitoring: object_classes entries {sorted(unmatched)} don't match any "
                f"'{self._weights}' class name -- check config.yaml spelling"
            )

        # The distinct labels this module was configured to recognize -- used both to
        # register one holding_object rule PER LABEL below and to make sure every
        # registered rule gets a present/absent update every frame (see _reason),
        # even on a frame where that label wasn't detected at all.
        self._object_labels: list[str] = sorted(set(self._object_class_ids.values()))

        # --- event lifecycle rules --------------------------------------------
        self._engine = EventEngine({})
        still_s = float(config.get("still_warning_s", 120.0))
        absence_s = float(config.get("absence_warning_s", 30.0))
        self._zone_confirm_s = float(config.get("zone_confirm_s", 2.0))
        # Zone rules (restricted -> zone_violation:<name>, safe ->
        # safe_zone_exit, boundary -> a crossing watch) are installed by
        # _install_zones so set_zones() can replace them in place when the user
        # draws zones in the app.
        self._zones: list[Zone] = []
        self._boundary_watch: dict[str, BoundaryCrossing] = {}
        self._install_zones(load_zones(config.get("zones", {})))
        # The stillness clock bridges gaps in DETECTION up to absence_s, not
        # 3 s. The two rules have to cover each other. A motionless baby whose
        # marginal box is detected in runs (seen 4 s, lost 4 s; seen 1.5 s,
        # lost 20 s) used to raise NEITHER: every gap over 3 s restarted the
        # 120 s stillness clock, and every sighting over 1 s restarted the
        # 30 s absence clock. Measured: 30 minutes, zero alerts. Now any gap
        # short enough not to be person_absent is bridged for stillness, and
        # any gap long enough is person_absent.
        stillness_grace_s, stillness_resolve_s = max(3.0, absence_s), 10.0
        self._stillness_rule = RuleSpec(
            detection="unusual_stillness", severity="warning",
            persist_s=still_s, min_frames=10, occlusion_grace_s=stillness_grace_s,
            resolve_after_s=stillness_resolve_s,
            # No cooldown: a second stillness episode is a fresh observation,
            # and the rule needs a full still_warning_s to confirm anyway.
            cooldown_s=0.0,
        )
        self._engine.add_rule(self._stillness_rule)
        # occlusion_grace_s bridges ABSENCE without resetting the held-time
        # clock -- correct for zone rules ("walked behind a chair"), wrong
        # here: for a stillness rule a False frame means THE SUBJECT MOVED,
        # which is contradicting evidence, not missing evidence. Bridged, a
        # baby moving 1s in every 3.5s accumulated a continuous "stillness"
        # and emitted BOTH activity_burst AND unusual_stillness -- a loud/
        # push alert on a demonstrably active child.
        #
        # The engine can't tell the two apart and isn't this module's to
        # change, so the distinction is made at the FEED (see _reason). On
        # observed motion an unconfirmed stillness track is dropped outright,
        # so its clock restarts from zero, and the feed is held False past
        # resolve_after_s so an already-confirmed stillness actually resolves.
        # Losing the person's box (real missing evidence) sets no lockout and
        # is bridged.
        self._stillness_motion_lockout_s = stillness_resolve_s + 0.5
        self._stillness_locked_until: Optional[float] = None
        if self._expect_presence:
            self._engine.add_rule(RuleSpec(
                detection="person_absent", severity="warning",
                persist_s=absence_s, min_frames=5, resolve_after_s=5.0,
                # No cooldown. A second absence soon after the first resolves
                # is the baby vanishing AGAIN. With the engine's default 30 s,
                # the second alert took ~59 s instead of 30 s.
                cooldown_s=0.0,
            ))
        self._engine.add_rule(RuleSpec(
            detection="activity_burst", severity="info",
            persist_s=0.5, min_frames=2, resolve_after_s=3.0, cooldown_s=10.0,
        ))
        # "holding" cooldown is deliberately much shorter than the 30s the engine
        # defaults to elsewhere (zone/presence rules, where a long cooldown avoids
        # re-alerting on flapping): a child sets an object down and picks up a
        # DIFFERENT one constantly, and that is a legitimate new observation each
        # time, not repeat noise about the same event. See holding_object's
        # per-label keying below for the other half of this fix -- a shared
        # "holding_object" key across every class meant one class's cooldown could
        # silently swallow a completely different class picked up moments later.
        holding_cooldown_s = float(config.get("holding_cooldown_s", 3.0))
        self._engine.add_rule(RuleSpec(
            detection="holding_bottle", severity="info",
            persist_s=float(config.get("holding_bottle_confirm_s", 1.0)),
            min_frames=3, resolve_after_s=2.0, cooldown_s=holding_cooldown_s,
        ))
        for label in self._object_labels:
            self._engine.add_rule(RuleSpec(
                detection=f"holding_object:{label}", severity="info",
                persist_s=float(config.get("holding_object_confirm_s", 1.0)),
                min_frames=3, resolve_after_s=2.0, cooldown_s=holding_cooldown_s,
            ))

        # --- object identity: a real tracker (core.tracking.BoxTracker), not just
        # this frame's boxes -- gives every bottle/object a persistent id, velocity,
        # and a trajectory, which is what "approaching" below needs and what
        # `holding_*`'s confidence is now fused from (detection confidence + track
        # stability), replacing a flat 0.7. Same tracker instance handles every
        # class: BoxTracker's matching is class-scoped internally, so a phone can
        # never be confused with a cup.
        self._item_tracker = BoxTracker()
        self._all_item_labels = ["bottle", *self._object_labels]
        self._approaching_min_speed = float(config.get("object_approaching_min_speed", 0.15))
        for label in self._all_item_labels:
            self._engine.add_rule(RuleSpec(
                detection=f"object_approaching:{label}", severity="info",
                persist_s=float(config.get("object_approaching_confirm_s", 0.3)),
                min_frames=2, resolve_after_s=1.0,
                cooldown_s=float(config.get("object_approaching_cooldown_s", 2.0)),
            ))

        # --- arm/body motion: MediaPipe Pose, for flailing/frantic-movement detection.
        # Off by default nowhere -- this module previously had NO pose signal at all
        # (person presence and "holding" were both bounding-box-only), so rapid,
        # erratic arm motion was invisible regardless of any object-detection
        # threshold. Reuses the exact landmark model modules/fall_detection.py
        # already runs every frame elsewhere in the product (proven affordable on a
        # Pi); `enable_pose: false` is a full opt-out for a deployment that can't
        # spare the extra inference.
        self._enable_pose = bool(config.get("enable_pose", True))
        self._pose_every_n = max(1, int(config.get("pose_every_n_frames", 1)))
        self._pose = (
            mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
            if self._enable_pose else None
        )
        self._activity = ActivityRecognizer(
            flail_min_peak_speed=float(config.get("flail_min_peak_speed", FLAIL_MIN_PEAK_SPEED)),
            flail_min_peak_accel=float(config.get("flail_min_peak_accel", FLAIL_MIN_PEAK_ACCEL)),
            flail_min_reversals=int(config.get("flail_min_reversals", FLAIL_MIN_REVERSALS)),
            flail_min_reversal_amplitude=float(
                config.get("flail_min_reversal_amplitude", FLAIL_MIN_REVERSAL_AMPLITUDE)
            ),
        ) if self._enable_pose else None
        self._engine.add_rule(RuleSpec(
            detection="flailing", severity="warning",
            persist_s=float(config.get("flailing_confirm_s", 0.5)),
            min_frames=4,
            # resolve_after_s widened from 1.5 to 3.0 (config.get so a
            # deployment can retune it): a real flailing episode isn't
            # perfectly continuous -- a brief lull well under 3s must not
            # resolve the event and force a fresh observed/developing/
            # confirmed cycle (and a second notification) for what is one
            # ongoing episode. cooldown_s default likewise widened
            # (5.0 -> 8.0) for the same reason on the other side of a
            # genuine resolve.
            resolve_after_s=float(config.get("flailing_resolve_after_s", 3.0)),
            cooldown_s=float(config.get("flailing_cooldown_s", 8.0)),
        ))

        # --- hand-anchored object perception: hands (from the SAME Pose pass
        # above) as an attention prior for object search, replacing "does a
        # full-frame box overlap the child's whole-body box" with "is this
        # object moving WITH a specific hand" -- see core/hand_perception.py
        # for the full reasoning. Shared, product-agnostic engine (Driver Mode
        # is documented there as the next caller); this module owns the
        # baby-specific event/transfer semantics built on top of it.
        hand_object_labels: dict[int, str] = dict(self._object_class_ids)
        hand_object_labels[_BOTTLE_CLASS] = "bottle"
        # Deliberately every COCO class EXCEPT person, not just the configured
        # object_classes vocabulary: filtering the ROI search down to
        # hand_object_labels would mean an object outside that curated list
        # produces ZERO detections in the crop, not UNKNOWN_OBJECT -- silently
        # defeating the entire "honest unknown, not silent miss" point of
        # UNKNOWN_OBJECT (core/hand_perception.py's own docstring). A class
        # outside hand_object_labels still becomes UNKNOWN_OBJECT downstream
        # (HandPerceptionEngine.update's own label-mapping); only "definitely
        # not an object" (a hand crop that catches the person's own torso/face)
        # is excluded here.
        self._hand_class_filter = sorted(cid for cid in COCO_NAMES if cid != _PERSON_CLASS)
        self._hand_engine = HandPerceptionEngine(
            object_labels=hand_object_labels,
            association_threshold=float(config.get("hand_association_threshold", 0.55)),
            detection_confidence=float(config.get("hand_detection_confidence", 0.35)),
            unknown_object_confidence_floor=float(config.get("hand_unknown_object_floor", 0.15)),
        )
        # object_in_hand:{side} is the primary hand-anchored signal (drives
        # object_picked_up/object_put_down/object_transferred below); it is
        # DELIBERATELY separate from holding_bottle/holding_object:{label},
        # which stay driven by whichever of the legacy overlap test or this
        # engine's associations is more confident this frame (see
        # _combined_holding in _reason) -- fusion, not a replacement, per the
        # "keep the current detector as a secondary signal" requirement.
        for side in ("left", "right"):
            self._engine.add_rule(RuleSpec(
                detection=f"object_in_hand:{side}", severity="info",
                persist_s=float(config.get("hand_hold_confirm_s", 1.0)),
                min_frames=3, resolve_after_s=2.0, cooldown_s=holding_cooldown_s,
            ))

        # --- choking hazard: a held object on a closing trajectory toward the
        # baby's mouth region -- see _assess_choking_hazard for the risk model.
        # A SEPARATE, critical-severity signal from object_in_hand above (which
        # fires for ANY held object, held anywhere): this one requires the
        # object to actually be approaching the mouth, weighted toward small
        # objects, and is meant to interrupt someone immediately, not log
        # quietly like ordinary holding does.
        # NOT raised as part of the same false-alert tightening pass that
        # narrowed the mouth zone/trajectory factor above: hand_association_
        # threshold is deliberately LOWERED to 0.35 (see its own config.yaml
        # comment) because hardware testing found a REAL held object near the
        # face peaks around 0.38 association -- risk_score multiplies that
        # value directly, so raising this threshold much above ~0.4 would
        # start silently missing the exact near-mouth case this exists to
        # catch. Precision comes instead from confirm_s/min_frames below and
        # the trajectory/mouth-zone tightening above.
        #
        # The threshold is 0.30, and that number is arithmetic, not taste.
        # risk = association * size * proximity * trajectory and every factor
        # after the first is <= 1.0, so risk can NEVER exceed the association
        # score -- 0.38 in the field, per the hardware measurement above.
        # Measured end-to-end against that ceiling: a small object genuinely
        # held and genuinely closing on the mouth scores 0.380 at the mouth
        # and 0.348 a tenth of a baby-diagonal out; an object with no
        # observed closing trajectory tops out at 0.212 even at a
        # (field-unrealistic) 0.85 association. The previous 0.40 sat ABOVE
        # the physical ceiling, so this critical alert could not fire at all.
        self._choking_hazard_risk_threshold = float(config.get("choking_hazard_risk_threshold", 0.30))
        for side in ("left", "right"):
            self._engine.add_rule(RuleSpec(
                detection=f"choking_hazard:{side}", severity="critical",
                # Bound to the SAME number, because _reason passes
                # assessment.risk_score as this rule's engine confidence.
                # Left unset it inherited EventEngine's 0.50 default, which
                # became the real gate and silently overrode the configured
                # threshold entirely -- a second, invisible bar above the
                # 0.38 ceiling. Tying them together means the configured
                # threshold is the only gate there is.
                min_confidence=self._choking_hazard_risk_threshold,
                # Widened from 0.4s/3 frames: a genuinely closing trajectory
                # sustained for closer to a second is meaningfully stronger
                # evidence than three frames' worth (~0.1-0.3s of real time)
                # without giving up much real-world response latency.
                persist_s=float(config.get("choking_hazard_confirm_s", 0.8)),
                min_frames=4, resolve_after_s=3.0,
                cooldown_s=float(config.get("choking_hazard_cooldown_s", 6.0)),
            ))
        # This frame's per-hand risk breakdown, for get_debug_state() -- see
        # ChokingHazardAssessment for why the full breakdown is kept, not just
        # a pass/fail bit.
        self._last_choking_assessments: dict[str, ChokingHazardAssessment] = {}

        # --- who is the baby? See InfantIdentifier. Everything infant-specific
        # (currently choking-hazard risk scoring, the only thing that reasons
        # about the child's own geometry rather than "the person in frame")
        # goes through this, and it is allowed to answer "I don't know".
        self._infant_identifier = InfantIdentifier(
            [z for z in self._zones if z.kind == "safe"],
            min_containment=float(config.get("infant_zone_min_containment", INFANT_ZONE_MIN_CONTAINMENT)),
            min_confidence=float(config.get("infant_identification_min_confidence", INFANT_ID_MIN_CONFIDENCE)),
            min_margin=float(config.get("infant_identification_min_margin", INFANT_ID_MIN_MARGIN)),
            min_observation_s=float(
                config.get("infant_min_observation_s", INFANT_NO_ZONE_MIN_OBSERVATION_S)
            ),
            reacquire_s=float(config.get("infant_reacquire_s", INFANT_REACQUIRE_S)),
        )
        self._last_infant_identification = InfantIdentification(
            box=None, identified=False, confidence=0.0,
            reason="no frame processed yet", signals={},
        )
        # Declining to score has to be VISIBLE or it is just a quieter version
        # of the bug it replaces. People in frame with none of them identifiable
        # as the infant means choking-hazard scoring is paused, which the
        # operator needs told -- and person_absent explicitly does NOT cover it,
        # because the frame is not person-absent. Long persist_s and a long
        # cooldown on purpose: a caregiver lifting the baby out of the crib for
        # a nappy change is a normal minute of not-knowing, not an alert.
        #
        # The warning MUST arrive before scoring can silently resume. Both this
        # and infant_reacquire_s are independently settable from config, and
        # nothing else compares them -- so a deployment could set the warning
        # longer than the quarantine and get a window in which the module has
        # started scoring choking hazards against a person it was not confident
        # about, while still reporting nothing. That is the exact silent
        # degradation this alert exists to prevent, reintroduced through a YAML
        # file. Clamped rather than accepted, and said out loud: a config that
        # cannot do what it asks for should not fail quietly either.
        reacquire_s = self._infant_identifier.reacquire_s
        warn_s = float(config.get("infant_unidentified_warn_s", 20.0))
        if warn_s >= reacquire_s - _WARN_BEFORE_REACQUIRE_MARGIN_S:
            clamped = max(1.0, reacquire_s - _WARN_BEFORE_REACQUIRE_MARGIN_S)
            log.warning(
                "infant_unidentified_warn_s=%.1fs is not comfortably shorter than "
                "infant_reacquire_s=%.1fs; clamping the warning to %.1fs so the operator "
                "is told scoring is paused before it can resume",
                warn_s, reacquire_s, clamped,
            )
            warn_s = clamped

        self._engine.add_rule(RuleSpec(
            detection="infant_unidentified", severity="warning",
            persist_s=warn_s,
            min_frames=10, occlusion_grace_s=2.0, resolve_after_s=5.0,
            cooldown_s=float(config.get("infant_unidentified_cooldown_s", 60.0)),
        ))

        # Per-hand memory the engine itself doesn't keep (it's stateless about
        # "events" on purpose -- see its module docstring): what's currently
        # believed to be in each hand, and a short-lived record of what was
        # JUST released, so a release immediately followed by the OTHER hand
        # confirming the SAME track id reports as one object_transferred
        # rather than a spurious put_down+pick_up pair.
        self._current_hold_label: dict[str, str] = {}
        self._current_hold_track_id: dict[str, Optional[int]] = {}
        self._recent_release: dict[int, tuple[str, float, str]] = {}
        self._transfer_window_s = float(config.get("object_transfer_window_s", 2.0))
        # Per-hand history of raw per-frame classifications, for smoothing (see
        # _smoothed_hold_label): a tight, close-up hand ROI crop classifies
        # right at the confidence margin, and a single frame's opinion flickers
        # between plausible classes (bottle/phone/cup) for what is one held
        # object -- found live, holding one bottle produced object_picked_up
        # events labelled phone, cup, and object across one session. The
        # per-hand key (not per-track) is deliberate: core.tracking.BoxTracker
        # only matches a new detection to an existing track when their labels
        # are EQUAL, so a classification flip doesn't relabel a track, it
        # fragments into a new one -- a per-track history would restart on
        # every flip, which is exactly the problem this exists to smooth over.
        self._hold_label_history: dict[str, deque[str]] = {
            "left": deque(maxlen=_HOLD_LABEL_HISTORY_WINDOW), "right": deque(maxlen=_HOLD_LABEL_HISTORY_WINDOW),
        }

        # --- per-frame state ---------------------------------------------------
        self._frame_index = 0
        self._last_boxes: list[tuple[int, int, int, int]] = []
        self._last_confidences: list[float] = []
        self._last_bottle_boxes: list[tuple[int, int, int, int]] = []
        self._last_bottle_confidences: list[float] = []
        self._last_object_boxes: dict[str, list[tuple[int, int, int, int]]] = {}
        self._last_object_confidences: dict[str, list[float]] = {}
        self._last_frame_size: tuple[int, int] = (0, 0)
        self._last_count = -1
        # Last three downsampled grayscale frames and their previous per-pixel
        # median, for _motion_energy's glitch filter.
        self._gray_window: deque = deque(maxlen=3)
        self._prev_gray_median: Optional[np.ndarray] = None
        self._last_motion = 0.0
        self._last_pose_proto = None
        self._last_pose_landmarks = None
        self._last_activity: Optional[ActivityState] = None
        self._last_hand_result: Optional[HandPerceptionResult] = None
        # Developer-only hand-perception diagnostics (a saved annotated frame and a
        # periodic stdout line). OFF unless `hand_debug: true` is set
        # explicitly. When on, the diagnostic writes a nursery frame to
        # data/. Unconditional, that broke config.yaml's privacy promise that
        # frames are never written to disk except as opt-in evidence.
        self._hand_debug = bool(config.get("hand_debug", False))
        self._hand_debug_snapshot_saved = False
        self._status = "watching"

    # ------------------------------------------------------------------ zones
    def _install_zones(self, zones: list[Zone]) -> None:
        """Make `zones` this module's zones, replacing the previous set in place.

        A zone whose name, kind and polygon are unchanged keeps its rule and
        any in-progress or confirmed state. A removed or redrawn zone has its
        rule, and every track and cooldown under it, dropped from the engine,
        so nothing stays latched to a polygon that no longer exists.
        """
        old_zones = list(self._zones)
        new_zones = list(zones)
        old_restricted = {z for z in old_zones if z.kind == "restricted"}
        new_restricted = {z for z in new_zones if z.kind == "restricted"}
        for zone in old_restricted - new_restricted:
            self._retire_zone_rule(f"zone_violation:{zone.name}")
        for zone in new_restricted - old_restricted:
            self._engine.add_rule(RuleSpec(
                detection=f"zone_violation:{zone.name}", severity="critical",
                persist_s=self._zone_confirm_s, min_frames=3, resolve_after_s=5.0,
                # No cooldown on a safety zone. The engine's default 30 s
                # refused even to START tracking a second entry for 30 s after
                # the first resolved. resolve_after_s already stops flapping.
                cooldown_s=0.0,
            ))
        old_safe = {z for z in old_zones if z.kind == "safe"}
        new_safe = {z for z in new_zones if z.kind == "safe"}
        if old_safe != new_safe:
            # safe_zone_exit aggregates every safe zone, so any change to the
            # set invalidates its state.
            self._retire_zone_rule("safe_zone_exit")
            if new_safe:
                self._engine.add_rule(RuleSpec(
                    detection="safe_zone_exit", severity="critical",
                    persist_s=self._zone_confirm_s, min_frames=3, resolve_after_s=5.0,
                    # No cooldown: a baby climbing out of the crib again shortly
                    # after being put back took ~29 s to alert instead of 2 s.
                    cooldown_s=0.0,
                ))
        kept_watches = {
            z.name: self._boundary_watch[z.name]
            for z in new_zones
            if z.kind == "boundary" and z in old_zones and z.name in self._boundary_watch
        }
        self._boundary_watch = {
            z.name: kept_watches.get(z.name) or BoundaryCrossing(self._zone_confirm_s)
            for z in new_zones if z.kind == "boundary"
        }
        self._zones = new_zones
        identifier = getattr(self, "_infant_identifier", None)
        if identifier is not None:
            identifier.safe_zones = [z for z in new_zones if z.kind == "safe"]

    def _retire_zone_rule(self, detection: str) -> None:
        """Withdraw a zone's rule. An alert confirmed under it is RESOLVED, not
        silently dropped -- reported on the next frame by process() -- so a zone
        redrawn in the app mid-violation does not leave the alert "active" in
        the app and dashboard for good."""
        transition = self._engine.retire_rule(detection)
        if transition is not None:
            self.__dict__.setdefault("_retired_zone_transitions", []).append(transition)

    def _take_retired_zone_events(self) -> list[Event]:
        """The resolutions queued by _retire_zone_rule, as events, once."""
        transitions = self.__dict__.pop("_retired_zone_transitions", None) or []
        events = []
        for tr in transitions:
            # "zone_violation:pool", "safe_zone_exit", "person_lingering:pool:7"
            base, _, rest = tr.detection.partition(":")
            zone = rest.split(":", 1)[0]
            events.append(Event.now(
                f"{base}_resolved", tr.duration_s, tr.confidence, self.name,
                f"zone={zone}" if zone else "",
            ))
        return events

    def set_zones(self, zones: list) -> None:
        """Replace the configured zones with the app-drawn ones. See VisionModule.set_zones.

        This is also how InfantIdentifier gets the user's crib. Its strongest
        identification signal used to be reachable only by editing config.yaml.
        """
        self._install_zones(list(zones or []))

    # ------------------------------------------------------------------ perception
    def _detect_people(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """YOLO person boxes (overridable in tests).

        Bottle boxes and any configured `object_classes` boxes ride along on
        the SAME detector pass (no added inference cost) and are recorded as
        a side effect (self._last_bottle_boxes / self._last_object_boxes) --
        the same pattern _last_confidences already uses, so subclasses and
        tests that override this method for its person-box return value keep
        working unchanged.
        """
        if self._model is None:
            self._model = get_yolo_model(self._weights)
        classes = sorted({_PERSON_CLASS, _BOTTLE_CLASS, *self._object_class_ids})
        results = self._model.predict(frame, verbose=False, classes=classes, conf=self._confidence_threshold)
        boxes, confidences, bottle_boxes, bottle_confidences = [], [], [], []
        object_boxes: dict[str, list[tuple[int, int, int, int]]] = {}
        object_confidences: dict[str, list[float]] = {}
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0]) if getattr(box, "cls", None) is not None else _PERSON_CLASS
                xyxy = tuple(int(v) for v in box.xyxy[0].tolist())
                conf = float(box.conf[0]) if getattr(box, "conf", None) is not None else 1.0
                if class_id == _BOTTLE_CLASS:
                    bottle_boxes.append(xyxy)
                    bottle_confidences.append(conf)
                elif class_id in self._object_class_ids:
                    label = self._object_class_ids[class_id]
                    object_boxes.setdefault(label, []).append(xyxy)
                    object_confidences.setdefault(label, []).append(conf)
                else:
                    boxes.append(xyxy)
                    confidences.append(conf)
        # Recorded alongside rather than returned, so subclasses and tests that
        # override this method for its boxes keep working unchanged.
        self._last_confidences = confidences
        self._last_bottle_boxes = bottle_boxes
        self._last_bottle_confidences = bottle_confidences
        self._last_object_boxes = object_boxes
        self._last_object_confidences = object_confidences
        return boxes

    def _motion_energy(self, frame: np.ndarray, boxes: Optional[list] = None) -> float:
        """Mean absolute inter-frame difference on a downsampled grayscale (0..1).

        With person `boxes`, it is measured only inside them (their union, on
        the same 160x120 difference image, so no extra cost). Stillness is a
        claim about the SUBJECT. Averaged over the whole frame, a crib mobile,
        a ceiling fan, a TV or a curtain kept the frame "moving" and made
        unusual_stillness unreachable for a motionless baby. With no boxes the
        whole frame is used, as before.

        Glitch-filtered with a per-pixel temporal median of the last three
        frames, compared against the previous median. One anomalous frame
        (exposure flicker, a dropped or garbled frame, an IR flash) used to
        produce two high raw differences, into it and back out, and each one
        restarted the stillness clock. A median of three never contains a lone
        outlier, wherever it falls in the window, so such a frame contributes
        nothing. A change that persists (movement, or a step that stays) moves
        the median one frame later. The cost is two elementwise min/max passes
        over 160x120. The first two frames, before a median exists, fall back
        to the raw difference.
        """
        small = cv2.resize(frame, (160, 120))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        window = self._gray_window
        if window and window[-1].shape != gray.shape:
            window.clear()
            self._prev_gray_median = None
        window.append(gray)
        if len(window) == 1:
            return 0.0
        mask = None
        if boxes:
            h, w = frame.shape[:2]
            sx, sy = 160.0 / max(w, 1), 120.0 / max(h, 1)
            mask = np.zeros(gray.shape, dtype=bool)
            for x1, y1, x2, y2 in boxes:
                c1, c2 = max(0, int(x1 * sx)), min(160, int(np.ceil(x2 * sx)))
                r1, r2 = max(0, int(y1 * sy)), min(120, int(np.ceil(y2 * sy)))
                if c2 > c1 and r2 > r1:
                    mask[r1:r2, c1:c2] = True
            if not mask.any():
                mask = None

        def _mean_diff(a: np.ndarray, b: np.ndarray) -> float:
            diff = np.abs(a - b)
            return float(diff[mask].mean() if mask is not None else diff.mean())

        if len(window) < 3:
            return _mean_diff(window[-1], window[-2])
        a, b, c = window
        median = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
        previous, self._prev_gray_median = self._prev_gray_median, median
        if previous is None:
            return _mean_diff(c, b)
        return _mean_diff(median, previous)

    def _update_activity(self, frame: np.ndarray, w: int, h: int, now: float) -> Optional[ActivityState]:
        """Run MediaPipe Pose and advance the rolling-window activity classifier
        (currently used for arm-flailing detection; overridable in tests)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb)
        if not results.pose_landmarks:
            self._last_pose_proto = None
            self._last_pose_landmarks = None
            # Tolerant of a brief dropout (core/activity.py's pose_lost, up to
            # POSE_LOST_GRACE_S) rather than an immediate reset(): fast, chaotic
            # motion is both what flailing detection exists to catch AND a
            # common cause of MediaPipe losing lock for a frame or two, so
            # treating every dropout as "the subject left" would blind the
            # window exactly when genuine distress motion needs it most.
            self._activity.pose_lost(now)
            return None
        self._last_pose_proto = results.pose_landmarks
        self._last_pose_landmarks = results.pose_landmarks.landmark
        aspect = w / max(h, 1)
        return self._activity.update(results.pose_landmarks.landmark, now=now, aspect=aspect)

    def _hand_diagnostics(self, frame: np.ndarray, hand_result: HandPerceptionResult, aspect: float) -> None:
        """Hand-perception ground truth for live tuning. Only runs when `hand_debug: true`.

        It writes an annotated full frame and the hand crops to data/ (once per
        module instance), and prints the per-hand association scores every 15th
        frame. Opt-in because the first writes footage of the nursery to disk.
        """
        # TEMPORARY diagnostic (remove once confirmed): ground truth for
        # what the ROI detector is actually looking at -- saved once
        # (not every frame) so this can't fill the disk on a long-running
        # device.
        if not self._hand_debug_snapshot_saved and hand_result.hands:
            self._hand_debug_snapshot_saved = True
            try:
                import os
                os.makedirs("data", exist_ok=True)
                snap = frame.copy()
                for hand in hand_result.hands:
                    hx1, hy1, hx2, hy2 = (int(v) for v in hand.box)
                    cv2.rectangle(snap, (hx1, hy1), (hx2, hy2), (255, 0, 255), 2)
                    cv2.putText(snap, hand.label, (hx1, max(12, hy1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
                cv2.imwrite("data/hand_debug_frame.jpg", snap)
                for hand in hand_result.hands:
                    hx1, hy1, hx2, hy2 = (int(v) for v in hand.box)
                    crop = frame[max(0, hy1):hy2, max(0, hx1):hx2]
                    if crop.size > 0:
                        cv2.imwrite(f"data/hand_debug_crop_{hand.label}.jpg", crop)
            except Exception as exc:  # noqa: BLE001 -- diagnostics must never crash the service
                log.debug("hand debug snapshot could not be written: %r", exc)
        # TEMPORARY diagnostic (remove once live association behavior is
        # confirmed): shows what the ROI detector actually found per
        # hand and the best (even sub-threshold) association score --
        # "nothing held" and "held but scored too low" look identical
        # from get_telemetry_snapshot's objects_in_hand count alone.
        if hand_result.hands and self._frame_index % 15 == 0:
            per_hand = []
            for hand in hand_result.hands:
                best = max(
                    (association_score(hand, o, aspect) for o in hand_result.objects),
                    default=None,
                )
                per_hand.append(f"{hand.label} roi_diag={hand.diagonal:.0f}px best_score={best}")
            objs = [(o.label, round(o.confidence, 2)) for o in hand_result.objects]
            print(f"sensordyme.hand_debug: {per_hand} objects={objs}", flush=True)

    # ------------------------------------------------------------------ reasoning
    def process(self, frame: np.ndarray) -> list[Event]:
        """Analyse one frame; returns its events."""
        return self._take_retired_zone_events() + self._process_frame(frame)

    def _process_frame(self, frame: np.ndarray) -> list[Event]:
        """One frame's work; see process()."""
        now = time.monotonic()
        self._frame_index += 1
        if self._frame_index % self._detect_every_n == 0 or self._last_count < 0:
            self._last_boxes = self._detect_people(frame)
        boxes = self._last_boxes
        self._last_motion = self._motion_energy(frame, boxes)
        h, w = frame.shape[:2]
        self._last_frame_size = (w, h)

        hand_result: Optional[HandPerceptionResult] = None
        if self._pose is not None and self._frame_index % self._pose_every_n == 0:
            self._last_activity = self._update_activity(frame, w, h, now)
            # Requires self._model, loaded lazily by _detect_people above -- on
            # the very first frame that always runs (self._last_count starts at
            # -1), so by the time we get here it's set unless a test/subclass
            # overrides _detect_people entirely (see its own docstring), in
            # which case hand perception simply doesn't run this frame and
            # holding_bottle/holding_object fall back to the legacy signal.
            if self._last_pose_landmarks is not None and self._model is not None:
                aspect = w / max(h, 1)
                hand_result = self._hand_engine.update(
                    self._last_pose_landmarks, frame, self._model, now, aspect,
                    coco_class_filter=self._hand_class_filter,
                )
                # Developer-only, opt-in (`hand_debug: true`). See __init__.
                if self._hand_debug:
                    self._hand_diagnostics(frame, hand_result, aspect)
        self._last_hand_result = hand_result

        return self._reason(
            boxes, self._last_motion, w, h, now, self._last_bottle_boxes, self._last_object_boxes,
            self._last_activity, hand_result,
        )

    def _reason(self, boxes: list, motion: float, w: int, h: int, now: float,
                bottle_boxes: list = (), object_boxes: Optional[dict] = None,
                activity_state: Optional[ActivityState] = None,
                hand_result: Optional[HandPerceptionResult] = None) -> list[Event]:
        """Pure decision layer (unit-testable without camera or model)."""
        object_boxes = object_boxes or {}
        events: list[Event] = []
        present = len(boxes) > 0

        # Person count changes (log-only context, mirrors security mode).
        if len(boxes) != self._last_count and self._last_count >= 0:
            events.append(Event.now(
                "person_count_change", 0.0, 0.9, self.name, f"count {self._last_count} -> {len(boxes)}"
            ))
        self._last_count = len(boxes)

        transitions = []
        # Restricted zones: someone's feet inside the zone.
        for zone in self._zones:
            if zone.kind != "restricted":
                continue
            inside = any(zone.contains_box(b, w, h) for b in boxes)
            transitions += self._engine.update(f"zone_violation:{zone.name}", inside, 0.9, now)

        # Safe zones: subject visible but outside every safe zone.
        safe_zones = [z for z in self._zones if z.kind == "safe"]
        if safe_zones:
            outside = present and not any(
                z.contains_box(b, w, h) for z in safe_zones for b in boxes
            )
            transitions += self._engine.update("safe_zone_exit", outside, 0.85, now)

        # Boundary zones ("Line" in the app): a settled change of which side
        # anyone's feet are on, in either direction, reported as a
        # zone_violation with "crossed" in its detail. They used to be
        # registered nowhere in this module, so a drawn line was ignored
        # without a word. Nobody visible is no observation, not a crossing.
        for zone in self._zones:
            if zone.kind != "boundary":
                continue
            inside = any(zone.contains_box(b, w, h) for b in boxes) if present else None
            crossing = self._boundary_watch[zone.name].update(inside, now)
            if crossing is not None:
                events.append(Event.now(
                    "zone_violation", 0.0, 0.85, self.name, f"zone={zone.name} crossed ({crossing})",
                ))

        # Stillness: subject visible with very little motion. Motion observed
        # WHILE the subject is visible is contradicting evidence. It drops an
        # unconfirmed stillness clock at once and holds the feed False past
        # resolve_after_s, so a confirmed one resolves (see
        # _stillness_motion_lockout_s in __init__). The subject not being
        # visible at all is missing evidence and sets no lockout, so a
        # detection dropout is bridged. `motion` from process() is already
        # glitch-filtered (see _motion_energy): a one-frame flash no longer
        # restarts the clock.
        if present and motion >= self._still_max_motion:
            self._stillness_locked_until = now + self._stillness_motion_lockout_s
            if self._engine.state_of("unusual_stillness") in (OBSERVED, DEVELOPING):
                self._engine.remove_rule("unusual_stillness")
                self._engine.add_rule(self._stillness_rule)
        elif self._stillness_locked_until is not None and now >= self._stillness_locked_until:
            self._stillness_locked_until = None
        still = present and motion < self._still_max_motion and self._stillness_locked_until is None
        transitions += self._engine.update("unusual_stillness", still, 0.8, now)
        # Activity bursts: large motion while visible (logged, never an alarm).
        transitions += self._engine.update("activity_burst", present and motion > 6 * self._still_max_motion, 0.7, now)

        # --- object identity: feed every bottle/object box through the tracker
        # first, so "holding" reasons about a persistent, identified item (with
        # a confidence built from detection quality + track stability) rather
        # than a bare box that resets every frame. Tracked boxes also persist
        # through a brief miss (within the tracker's own lost_grace_s), which
        # smooths a one-frame detector dropout the same way occlusion_grace_s
        # already smooths it at the event-lifecycle level -- two independent
        # layers of the same idea, not a substitute for either.
        aspect = w / max(h, 1)
        detections = [
            ("bottle", tuple(box), self._last_bottle_confidences[i] if i < len(self._last_bottle_confidences) else 1.0)
            for i, box in enumerate(bottle_boxes)
        ]
        for label in self._object_labels:
            label_confidences = self._last_object_confidences.get(label, [])
            for i, box in enumerate(object_boxes.get(label, ())):
                detections.append((
                    label, tuple(box), label_confidences[i] if i < len(label_confidences) else 1.0,
                ))
        # Only THIS frame's matched-or-new tracks, not `.tracks` (every track
        # still alive within the tracker's own lost_grace_s): a track not
        # matched this frame keeps its last box FROZEN in place, and testing
        # overlap against a frozen box would keep "holding" true using a
        # position that hasn't actually been re-observed -- exactly the kind
        # of stale-state bug the per-label cooldown fix above was written to
        # eliminate, reintroduced at a different layer if this weren't careful.
        matched_this_frame = self._item_tracker.update(detections, now, aspect)
        tracks_by_label: dict[str, list] = {}
        for track in matched_this_frame:
            tracks_by_label.setdefault(track.label, []).append(track)

        def _holding(label: str) -> tuple[bool, float]:
            """(is holding, fused confidence) for one label's tracked items --
            overlap with the child decides presence; detection confidence AND
            track stability (age/hit-count, see TrackedBox.stability) decide
            HOW confident, replacing what used to be a flat 0.7 regardless of
            whether the item had been reliably tracked for a second or had
            just barely crossed the detector's own confidence floor."""
            holding = False
            confidence = 0.5
            for track in tracks_by_label.get(label, []):
                if any(iou(b, track.box) > 0 for b in boxes):
                    holding = True
                    confidence = max(confidence, min(1.0, 0.3 + 0.4 * track.confidence + 0.3 * track.stability))
            return holding, confidence

        def _corroborated(label: str, box) -> bool:
            """Does the EXISTING full-frame detector also see this class near
            here this frame? Sensor fusion between the two independent object
            signals, not a replacement of one by the other."""
            candidates = bottle_boxes if label == "bottle" else object_boxes.get(label, ())
            return any(iou(b, box) > 0 for b in candidates)

        def _combined_holding(label: str) -> tuple[bool, float]:
            """OR-fused "is holding" from two independent signals: the ORIGINAL
            full-frame-detection-overlaps-child's-box approximation (works even
            when Pose/hands aren't visible), and the NEW hand-anchored
            association (higher precision -- knows WHICH hand, doesn't depend
            on the child's whole-body box). Either alone is enough to flag
            holding -- both already document that "holding" here is an
            approximation, not proof of grip; when both agree, the stronger
            confidence wins, boosted further by _corroborated's bonus."""
            legacy_held, legacy_confidence = _holding(label)
            hand_held, hand_confidence = False, 0.0
            if hand_result is not None:
                for obj_track, score in hand_result.associations.values():
                    if obj_track.label != label:
                        continue
                    confidence = min(1.0, score + 0.15) if _corroborated(label, obj_track.box) else score
                    if not hand_held or confidence > hand_confidence:
                        hand_held, hand_confidence = True, confidence
            held = legacy_held or hand_held
            confidence = max(legacy_confidence if legacy_held else 0.0, hand_confidence if hand_held else 0.0)
            return held, (confidence if held else 0.5)

        # Bottle overlapping the child's box (or associated with a hand): an
        # approximation of "holding", not proof (a bottle propped beside them
        # in a bouncer would also match the legacy signal) -- the same
        # box-overlap approximation core/rules.py's `holding` predicate already
        # uses and discloses. Bare bottle presence elsewhere in frame is NOT
        # this signal on purpose: "bottle detected" alone isn't meaningful.
        holding_bottle, bottle_confidence = _combined_holding("bottle")
        transitions += self._engine.update("holding_bottle", holding_bottle, bottle_confidence, now)

        # Same fused signal, generalized to every other configured class
        # (phone, cup, food, ...) -- see DEFAULT_OBJECT_CLASSES. Each label gets
        # its OWN engine key (holding_object:<label>) and is updated every frame
        # regardless of whether that label was seen at all this frame -- a phone
        # AND a cup can both be held at once, each independently confirms/
        # resolves/cools down, and picking up a different object right after
        # putting one down is a fresh observation, not suppressed by the first
        # object's own cooldown (see holding_cooldown_s above).
        for label in self._object_labels:
            holding, confidence = _combined_holding(label)
            transitions += self._engine.update(f"holding_object:{label}", holding, confidence, now)

        # Hand-anchored pickup/put-down/transfer: a strictly per-HAND signal
        # (which hand, honest UNKNOWN_OBJECT when classification isn't
        # confident) that holding_bottle/holding_object above cannot express --
        # those are per-LABEL and silent about which hand, and never fire at
        # all for an unrecognized class. With no hand_result this frame (pose
        # disabled, or no hand visible), this section reports nothing and
        # holding_bottle/holding_object still work via their legacy fallback.
        self._recent_release = {
            track_id: v for track_id, v in self._recent_release.items()
            if now - v[1] <= self._transfer_window_s
        }
        # WHO IS THE BABY. Computed ONCE per frame and shared by both hands
        # below. See InfantIdentifier: positive identification from crib-zone
        # geometry, temporal persistence, size/position stability and relative
        # scale -- and an explicit, reported "I do not know" when no person in
        # frame earns the label, in place of the old smallest-box guess that
        # silently scored an adult.
        identification = self._infant_identifier.update(boxes, self._last_confidences, w, h, now)
        self._last_infant_identification = identification
        baby_box = identification.box
        no_baby_reason = (
            "no baby detected in frame this frame" if not present
            else f"declined to score: {identification.reason}"
        )
        # Visible degradation, not silence -- see the rule's registration.
        transitions += self._engine.update(
            "infant_unidentified", present and not identification.identified, 0.9, now,
        )
        choking_assessments: dict[str, ChokingHazardAssessment] = {}
        for side in ("left", "right"):
            assoc = hand_result.associations.get(f"{side}_hand") if hand_result is not None else None
            held = assoc is not None
            confidence = 0.0
            if held:
                obj_track, confidence = assoc
                self._hold_label_history[side].append(obj_track.label)
                label = _smoothed_hold_label(self._hold_label_history[side])
                if label != UNKNOWN_OBJECT and _corroborated(label, obj_track.box):
                    confidence = min(1.0, confidence + 0.15)
                self._current_hold_label[side] = label
                self._current_hold_track_id[side] = obj_track.track_id
            else:
                # Nothing held: stale classification history must not bias
                # whatever gets picked up next, same reasoning as this
                # module's other per-subject resets on loss of the subject.
                self._hold_label_history[side].clear()
            transitions += self._engine.update(f"object_in_hand:{side}", held, confidence, now)

            # Choking hazard: reuses the SAME association this frame (no
            # re-detection), scored against the baby's mouth region. Gated on
            # `held` up front -- an empty hand near the face never reaches
            # risk scoring at all, which is the product's core distinction
            # ("do not simply alert whenever a hand is near the baby's face").
            hand_track = None
            if held and hand_result is not None:
                hand_track = next((h for h in hand_result.hands if h.label == f"{side}_hand"), None)
            assessment = _assess_choking_hazard(
                side, assoc, hand_track, baby_box, aspect, no_baby_reason=no_baby_reason,
            )
            choking_assessments[side] = assessment
            transitions += self._engine.update(
                f"choking_hazard:{side}",
                assessment.held and assessment.risk_score >= self._choking_hazard_risk_threshold,
                assessment.risk_score,
                now,
            )
        self._last_choking_assessments = choking_assessments

        # Human-object interaction beyond simple overlap: a tracked item's
        # TRAJECTORY closing on the child, before it ever overlaps, is a real,
        # lower-confidence, log-only signal ("about to be picked up") that a
        # single-frame overlap test can't see at all. Requires actual motion
        # toward the child (TrackedBox.approaching), not just proximity, and a
        # minimum speed so a barely-jittering stationary item never qualifies.
        if boxes:
            child_x = sum((b[0] + b[2]) / 2 for b in boxes) / len(boxes)
            child_y = sum((b[1] + b[3]) / 2 for b in boxes) / len(boxes)
            for label in self._all_item_labels:
                approaching = False
                for track in tracks_by_label.get(label, []):
                    if any(iou(b, track.box) > 0 for b in boxes):
                        continue  # already overlapping -- that's holding_*'s signal, not this one
                    speed = track.velocity(aspect)
                    if (
                        speed is not None and speed > self._approaching_min_speed
                        and track.approaching((child_x, child_y), aspect)
                    ):
                        approaching = True
                transitions += self._engine.update(f"object_approaching:{label}", approaching, 0.5, now)
        else:
            for label in self._all_item_labels:
                transitions += self._engine.update(f"object_approaching:{label}", False, 0.0, now)

        if self._expect_presence:
            transitions += self._engine.update("person_absent", not present, 0.9, now)

        # Frantic/flailing arm movement: independent of the object/zone/stillness
        # reasoning above, fed from the SAME rolling-window pose classifier
        # fall_detection.py's activity recognizer already uses for waving/hand-
        # raised -- see core/activity.py's flailing thresholds for what actually
        # gates it (peak wrist speed/acceleration AND a direction-reversal count,
        # not a two-frame position delta).
        ready = bool(activity_state and activity_state.ready)
        flailing_present = ready and activity_state.flailing.present
        flailing_confidence = activity_state.flailing.confidence if ready else 0.0
        transitions += self._engine.update("flailing", flailing_present, flailing_confidence, now)

        _object_typed = {"holding_object", "object_approaching"}
        for tr in transitions:
            base, _, detail_suffix = tr.detection.partition(":")
            if base == "object_in_hand":
                side = detail_suffix
                label = self._current_hold_label.get(side, UNKNOWN_OBJECT)
                track_id = self._current_hold_track_id.get(side)
                if tr.state == CONFIRMED:
                    recent = self._recent_release.get(track_id) if track_id is not None else None
                    if recent is not None and recent[0] != side:
                        from_side = recent[0]
                        events.append(Event.now(
                            "object_transferred", tr.duration_s, tr.confidence, self.name,
                            f"object={label} {from_side}->{side}",
                        ))
                        self._recent_release.pop(track_id, None)
                    else:
                        events.append(Event.now(
                            "object_picked_up", tr.duration_s, tr.confidence, self.name,
                            f"object={label} hand={side}",
                        ))
                elif tr.state == RESOLVED:
                    if track_id is not None:
                        self._recent_release[track_id] = (side, now, label)
                    events.append(Event.now(
                        "object_put_down", tr.duration_s, tr.confidence, self.name,
                        f"object={label} hand={side}",
                    ))
                continue
            if base == "infant_unidentified":
                # Deliberately worded for the person reading a notification,
                # not a log: what has stopped working and what they can do.
                if tr.state == CONFIRMED:
                    events.append(Event.now(
                        "infant_unidentified", tr.duration_s, tr.confidence, self.name,
                        "Cannot tell which person in view is the baby -- choking-hazard "
                        f"scoring is paused ({self._last_infant_identification.reason})",
                    ))
                elif tr.state == RESOLVED:
                    events.append(Event.now(
                        "infant_unidentified_resolved", tr.duration_s, tr.confidence, self.name,
                        "the baby is identifiable again",
                    ))
                continue
            if base == "choking_hazard":
                side = detail_suffix
                assessment = self._last_choking_assessments.get(side)
                label = assessment.object_label if assessment else UNKNOWN_OBJECT
                if tr.state == CONFIRMED:
                    # Kept short on purpose: this text goes verbatim into the push/SMS
                    # notification body (cloud/app.py's _notification_detail prefers a
                    # module's own signals text over its generic templates), which is
                    # read in a moment of real urgency, not a debug log. The full
                    # risk/distance breakdown lives in get_debug_state() instead.
                    events.append(Event.now(
                        "choking_hazard", tr.duration_s, tr.confidence, self.name,
                        f"Small object detected near baby's mouth (object={label}, {side} hand)",
                    ))
                elif tr.state == RESOLVED:
                    events.append(Event.now(
                        "choking_hazard_resolved", tr.duration_s, tr.confidence, self.name,
                        f"object={label} hand={side}",
                    ))
                continue
            if tr.state == CONFIRMED:
                if base in _object_typed:
                    prefix = f"object={detail_suffix} "
                elif detail_suffix:
                    prefix = f"zone={detail_suffix} "
                else:
                    prefix = ""
                events.append(Event.now(
                    base, tr.duration_s, tr.confidence, self.name,
                    prefix + f"confirmed after {tr.duration_s:.1f}s",
                ))
            elif tr.state == RESOLVED:
                if base in _object_typed:
                    detail = f"object={detail_suffix}"
                else:
                    detail = f"zone={detail_suffix}" if detail_suffix else ""
                events.append(Event.now(f"{base}_resolved", tr.duration_s, tr.confidence, self.name, detail))
            # observed/developing transitions are engine-internal breadcrumbs; the
            # dashboard timeline gets only meaningful events.

        active = self._engine.active_detections()
        # Drawn on the video, so it describes rather than alarms: no "ALERT".
        self._status = ("detected: " + ", ".join(a.split(":")[-1] for a in active)) if active else (
            "watching" if present else "no one in view"
        )
        return events

    # ------------------------------------------------------------------ display
    def annotate(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        for zone in self._zones:
            pts = np.array([[int(x * w), int(y * h)] for x, y in zone.polygon], dtype=np.int32)
            # Orange, not red, for restricted zones: a zone outline is a fixed
            # part of the picture and must not read as an alarm.
            color = {"restricted": (43, 106, 255), "boundary": (0, 165, 255)}.get(zone.kind, (0, 200, 0))
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(frame, zone.name, tuple(int(v) for v in pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        identification = self._last_infant_identification
        for (x1, y1, x2, y2) in self._last_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
        # WHICH box the module believes is the baby, drawn distinctly -- the
        # single most important thing to be able to check by eye, and the thing
        # nobody could see back when the smallest box silently won.
        if identification.identified and identification.box is not None:
            bx1, by1, bx2, by2 = identification.box
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 3)
            cv2.putText(frame, f"BABY {identification.confidence:.2f}", (bx1, max(12, by1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        elif self._last_boxes:
            cv2.putText(frame, "BABY NOT IDENTIFIED - choking scoring paused",
                        (10, min(frame.shape[0] - 10, 55)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
        cv2.putText(frame, self._status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 180, 0), 2)
        return frame

    def annotate_debug(self, frame: np.ndarray) -> np.ndarray:
        """Adds the pose skeleton and live flailing kinematics on top of `annotate`."""
        frame = self.annotate(frame)
        if self._last_pose_proto is not None:
            mp.solutions.drawing_utils.draw_landmarks(
                frame, self._last_pose_proto, mp.solutions.pose.POSE_CONNECTIONS
            )
        if self._last_activity is not None and self._last_activity.ready:
            state = self._last_activity
            color = (0, 165, 255) if state.flailing.present else (0, 220, 220)
            signals = ", ".join(
                f"{k}={v}" for k, v in state.signals.items()
                if "peak_speed" in k or "reversals" in k
            )
            cv2.putText(frame, f"flailing={state.flailing.present} {signals}",
                        (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            if state.flailing.present:
                cv2.putText(frame, "FLAILING", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        for track in self._item_tracker.tracks:
            x1, y1, x2, y2 = track.box
            speed = track.velocity()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
            label = f"#{track.track_id} {track.label} s={track.stability:.2f}"
            if speed is not None:
                label += f" v={speed:.2f}"
            cv2.putText(frame, label, (x1, min(frame.shape[0] - 4, y2 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        if self._last_hand_result is not None:
            held_object_ids = {obj.track_id for obj, _ in self._last_hand_result.associations.values()}
            for hand in self._last_hand_result.hands:
                x1, y1, x2, y2 = (int(v) for v in hand.box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.putText(frame, f"{hand.label}#{hand.track_id}", (x1, max(12, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
            for obj in self._last_hand_result.objects:
                x1, y1, x2, y2 = (int(v) for v in obj.box)
                held = obj.track_id in held_object_ids
                color = (0, 255, 0) if held else ((0, 165, 255) if obj.label == UNKNOWN_OBJECT else (0, 120, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if held else 1)
                cv2.putText(frame, f"{obj.label}#{obj.track_id} c={obj.confidence:.2f}",
                            (x1, min(frame.shape[0] - 4, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            for hand_label, (obj_track, score) in self._last_hand_result.associations.items():
                hand = next((h for h in self._last_hand_result.hands if h.label == hand_label), None)
                if hand is None:
                    continue
                hx, hy = (int(v) for v in hand.centroid)
                ox, oy = (int(v) for v in obj_track.centroid)
                cv2.line(frame, (hx, hy), (ox, oy), (0, 255, 255), 2)
                mx, my = (hx + ox) // 2, (hy + oy) // 2
                cv2.putText(frame, f"HELD {obj_track.label} {score:.2f}", (mx, max(12, my - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        return frame

    def is_alert_active(self) -> bool:
        return bool(self._engine.active_detections())

    def close(self) -> None:
        """Release the MediaPipe Pose graph (leaked per preset switch otherwise)."""
        if self._pose is not None:
            try:
                self._pose.close()
            except Exception as exc:  # noqa: BLE001 - closing twice must be harmless
                log.debug("pose graph close failed (harmless): %r", exc)

    def capability_status(self) -> dict:
        """The detector, and Pose only when `enable_pose` built it."""
        caps = {"objects": Capability()}
        if self._pose is not None:
            caps["pose"] = Capability()
        return caps

    def get_detections(self) -> DetectionFrame:
        """People seen in the most recent *detection* frame, for custom rules.

        This module only runs YOLO every `detect_every_n_frames`, reusing the last
        boxes in between, so on a skipped frame these are the boxes the module is
        itself reasoning about — deliberately the same view, not a fresher one.

        Confidence falls back to 1.0 for boxes set without it (tests and
        subclasses that stub `_detect_people`), matching how the module treats
        its own detections: as certain enough to act on.
        """
        width, height = self._last_frame_size
        detections = [
            Detection(
                label="person",
                confidence=self._last_confidences[i] if i < len(self._last_confidences) else 1.0,
                box=tuple(float(v) for v in box),
            )
            for i, box in enumerate(self._last_boxes)
        ]
        # Activity labels (currently just "flailing"), same pattern
        # fall_detection.py uses: a custom rule can target them exactly like an
        # object class, with no special case in the rule engine.
        if self._last_activity is not None and self._last_activity.ready:
            for attribute in self._last_activity.active():
                detections.append(Detection(label=attribute.name, confidence=attribute.confidence))
        return DetectionFrame(width=width, height=height, detections=tuple(detections))

    def get_telemetry_snapshot(self) -> Optional[dict]:
        flailing = self._last_activity.flailing if self._last_activity else None
        choking_risk_max = max(
            (a.risk_score for a in self._last_choking_assessments.values()), default=0.0,
        )
        return {
            "person_count": max(self._last_count, 0),
            "motion_energy": round(self._last_motion, 4),
            "active_alerts": len(self._engine.active_detections()),
            "flailing": bool(flailing and flailing.present),
            "flailing_confidence": round(flailing.confidence, 3) if flailing else 0.0,
            "hands_visible": len(self._last_hand_result.hands) if self._last_hand_result else 0,
            "objects_in_hand": len(self._last_hand_result.associations) if self._last_hand_result else 0,
            "choking_hazard_risk_max": round(choking_risk_max, 3),
            "choking_hazard_active": any(
                d.startswith("choking_hazard:") for d in self._engine.active_detections()
            ),
            # Logged every interval so "the alert never fired" can be told
            # apart from "the module could not tell which box was the baby, so
            # it never scored anything" -- the exact ambiguity that let the
            # wrong-target defect live in the field. See InfantIdentifier.
            "infant_identified": bool(self._last_infant_identification.identified),
            "infant_identification_confidence": round(
                self._last_infant_identification.confidence, 3
            ),
        }

    def get_debug_state(self) -> Optional[dict]:
        """Full, human-readable snapshot of choking-hazard risk scoring: what
        object was seen, whether it was associated with a hand, distance to
        the mouth region, movement direction, the risk score, and why an
        alert was or wasn't triggered -- one entry per hand.

        Developer/debug use only (main.py --debug), same as every other
        module's get_debug_state -- never sent to the cloud or end-user
        notification text. get_telemetry_snapshot above carries the single
        max risk number into the logged CSV stream; this carries the full
        per-hand reasoning behind it.
        """
        active = set(self._engine.active_detections())
        per_hand = {}
        for side, assessment in self._last_choking_assessments.items():
            track = None
            if self._last_hand_result is not None:
                for obj_track, _score in self._last_hand_result.associations.values():
                    if obj_track.track_id == assessment.object_track_id:
                        track = obj_track
                        break
            if assessment.approaching is True:
                direction = "toward mouth"
            elif assessment.approaching is False:
                speed = track.velocity() if track is not None else None
                direction = "away from / not toward mouth" if (speed or 0) > 0.05 else "stationary"
            else:
                direction = "unknown (insufficient trail)"
            triggered = f"choking_hazard:{side}" in active
            per_hand[side] = {
                "object_detected": assessment.held,
                "object_label": assessment.object_label,
                "associated_with_hand": assessment.held,
                "distance_to_mouth_norm": assessment.distance_to_mouth_norm,
                "movement_direction": direction,
                "size_factor": assessment.size_factor,
                "association_confidence": assessment.association_confidence,
                "risk_score": assessment.risk_score,
                "risk_threshold": self._choking_hazard_risk_threshold,
                "alert_triggered": triggered,
                "reason": assessment.reason if not triggered else "risk >= threshold, sustained",
            }
        identification = self._last_infant_identification
        return {
            "choking_hazard": per_hand,
            # WHO the risk above was (or was not) scored against, and why --
            # without this the risk numbers are unreadable, because a 0.0 could
            # mean "no hazard" or "scored against the wrong person" (it used to
            # mean the latter far more often than anyone could see).
            "infant_identification": {
                "identified": identification.identified,
                "box": identification.box,
                "track_id": identification.track_id,
                "confidence": identification.confidence,
                "reason": identification.reason,
                "people_in_frame": identification.people_in_frame,
                "eligible_candidates": identification.eligible,
                "rejected": list(identification.rejected),
                "safe_zones_configured": len(self._infant_identifier.safe_zones),
                "candidates": identification.signals.get("candidates", []),
            },
            "active_alerts": sorted(active),
        }
