"""The shared tracker's motion prediction, tentative patience, and the measured-
but-off option (two-stage association), plus a small
benchmark regression: the default tracker must keep beating the old matcher on
identity switches and false tracks (docs/research/TRACKING_BENCHMARK.md).

Synthetic scenes only: association logic, not detector accuracy."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.tracking_benchmark import _ObjectTrackerAdapter, run_one
from benchmarks.tracking_scenarios import render, scenarios
from core.tracking import ObjectTracker
from evaluation.tracking_metrics import aggregate, evaluate


def _person(cx: float, y2: float = 600.0, h: float = 280.0) -> tuple[float, float, float, float]:
    w = 0.38 * h
    return (cx - w / 2, y2 - h, cx + w / 2, y2)


def _cross(tracker: ObjectTracker, miss_from: int = 99, miss_to: int = -1) -> list[tuple[int, int]]:
    """Two people walk past each other at the same depth; return (left-walker id, right-walker id) per run."""
    out = []
    for k in range(40):
        t = k * 0.1
        a, b = _person(100 + 30 * k, 600), _person(1300 - 30 * k, 610)
        dets = [] if miss_from <= k <= miss_to else [("person", a, 0.8), ("person", b, 0.8)]
        ids = tracker.update(dets, t)
        if dets:
            out.append((ids[0], ids[1]))
    return out


def test_crossing_people_keep_their_ids_with_motion_and_swap_without_it_through_a_gap():
    # A two-run detector gap right at the crossing: the old matcher re-attaches each
    # box to whichever last-seen box is nearest, which is the other person's.
    with_motion = _cross(ObjectTracker(), miss_from=19, miss_to=21)
    assert len({p[0] for p in with_motion}) == 1 and len({p[1] for p in with_motion}) == 1
    without = _cross(ObjectTracker(motion=False, tentative_patience=None), miss_from=19, miss_to=21)
    assert len({p[0] for p in without}) > 1, "the old matcher swaps (that is the bug motion fixes)"


def test_motion_is_damped_and_a_stopped_person_is_matched_where_they_stopped():
    tr = ObjectTracker()
    for k in range(10):
        tr.update([("person", _person(200 + 40 * k), 0.8)], k * 0.1)
    (tid,) = tr.update([("person", _person(560), 0.8)], 0.95)
    # stopped dead while undetected for 0.9 s: damped extrapolation still finds them where they stopped
    (again,) = tr.update([("person", _person(560), 0.8)], 1.85)
    assert again == tid


def test_a_one_run_flicker_does_not_coast_and_a_confirmed_track_does():
    tr = ObjectTracker()
    (flicker,) = tr.update([("person", _person(300), 0.3)], 0.0)
    tr.update([], 0.1)
    assert flicker not in {t.track_id for t in tr.tracks()}, "tentative track dropped after one miss"
    tr.update([("person", _person(800), 0.8)], 0.2)
    (tid,) = tr.update([("person", _person(800), 0.8)], 0.3)
    tr.update([], 0.4)
    tr.update([], 0.5)
    assert tid in {t.track_id for t in tr.tracks() if t.confirmed}, "confirmed track coasts through misses"
    (again,) = tr.update([("person", _person(800), 0.8)], 0.6)
    assert again == tid


def test_tentative_patience_none_keeps_the_old_coasting():
    tr = ObjectTracker(tentative_patience=None)
    (flicker,) = tr.update([("person", _person(300), 0.3)], 0.0)
    tr.update([], 0.1)
    assert flicker in {t.track_id for t in tr.tracks()}


def test_two_stage_lets_a_low_score_box_continue_a_track_and_optionally_start_none():
    tr = ObjectTracker(two_stage=True, low_births=False)
    tr.update([("person", _person(400), 0.8)], 0.0)
    (tid,) = tr.update([("person", _person(410), 0.8)], 0.1)
    (low,) = tr.update([("person", _person(420), 0.2)], 0.2)       # occluded: low score, same person
    assert low == tid
    ids = tr.update([("person", _person(420), 0.8), ("person", _person(1000), 0.3)], 0.3)
    assert ids[0] == tid and ids[1] is None, "a lone low-score box starts no track with low_births=False"


def test_options_are_validated():
    with pytest.raises(ValueError, match="tentative_patience"):
        ObjectTracker(tentative_patience=0)
    with pytest.raises(TypeError):
        ObjectTracker(assignment="hungarian")  # type: ignore[call-arg]  # removed: measured worse


def test_metrics_count_a_swap_and_a_fragment():
    gt = [{1: (0, 0, 10, 10), 2: (50, 0, 60, 10)}] * 3 + [{1: (0, 0, 10, 10)}]
    hyp = [{7: (0, 0, 10, 10), 8: (50, 0, 60, 10)}, {8: (0, 0, 10, 10), 7: (50, 0, 60, 10)}, {}, {8: (0, 0, 10, 10)}]
    m = evaluate(gt, hyp)
    assert m.id_switches == 2 and m.fragmentations == 1 and m.misses == 2


def test_the_default_tracker_beats_the_old_matcher_on_the_benchmark():
    scenes = [render(sc, seed) for seed in range(3) for sc in scenarios(np.random.default_rng(seed))]

    def pooled(**kw):
        return aggregate([run_one(lambda: _ObjectTrackerAdapter(**kw), s, 0.25)[0] for s in scenes])

    old = pooled(motion=False, tentative_patience=None)
    new = pooled()
    assert new["id_switches"] < old["id_switches"]
    assert new["false_tracks"] < old["false_tracks"]
    assert new["idf1"] > old["idf1"]
    assert new["misses"] <= old["misses"] * 1.03


def test_device_config_reaches_the_tracker_and_a_typo_never_stops_the_device():
    from core import perception as pc

    engine = pc.PerceptionEngine(tracking={"motion": False, "tentative_patience": None})
    assert engine.tracker.motion is False and engine.tracker.tentative_patience is None
    assert engine.tracking_config_error is None
    bad = pc.PerceptionEngine(tracking={"motoin": False})
    assert bad.tracker.motion is True and "motoin" in (bad.tracking_config_error or "")
    worse = pc.PerceptionEngine(tracking={"tentative_patience": 0})
    assert worse.tracker.tentative_patience == 1 and worse.tracking_config_error


def test_person_tracker_motion_keeps_crossing_people_apart_through_a_gap():
    from core.keypoints import from_detection_box
    from core.tracking import PersonTracker

    def run(tracker):
        firsts = set()
        for k in range(40):
            if 19 <= k <= 21:
                tracker.update([], k * 0.1)
                continue
            a, b = _person(100 + 30 * k, 600), _person(1300 - 30 * k, 610)
            tracked = tracker.update([from_detection_box(a), from_detection_box(b)], k * 0.1)
            left = min(tracked, key=lambda t: t.skeleton.center_of_mass()[0] if k < 20 else -t.skeleton.center_of_mass()[0])
            firsts.add(left.track_id)
        return firsts

    assert len(run(PersonTracker())) == 1
    assert len(run(PersonTracker(motion=False))) > 1
