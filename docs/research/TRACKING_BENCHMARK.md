# Shared object tracker: benchmark and decision (2026-12-10)

**Decision:** the device's shared `ObjectTracker` (core/tracking.py) now predicts
motion (constant velocity, alpha-beta filtered centre, damped extrapolation) and
drops a tentative track after one missed detector run. ByteTrack's two-stage
association is an option, **off** by default; Hungarian assignment was measured
(row C, from commit 10103e1) and then removed from the device code, since it was
worse and would have made scipy a direct device dependency. No new runtime dependency.

## Method

* `benchmarks/tracking_scenarios.py`: 9 synthetic scene families (two people
  crossing at the same depth and at different depths, walking behind a pillar,
  a fast child changing direction, sit -> lie -> get up, a "coat on a chair"
  detected as a person on and off, a dim room, the detector throttled to 3 Hz,
  and a group of five wandering), each rendered over 20 seeds: 180 sequences,
  ~22,000 detector runs. Noise model in the module docstring (occlusion-driven
  misses and low scores, jitter, random and persistent false boxes, low scores
  for real people in dim scenes).
* `evaluation/tracking_metrics.py`: CLEAR-MOT (MOTA, ID switches,
  fragmentation), IDF1, mostly tracked/lost, plus `false_tracks` and
  `continuity`. Cross-checked against py-motmetrics 1.4.0 on 27 sequences:
  identical switches, fragmentations, MOTA, IDF1, FP and misses.
* Hypotheses scored are what consumers see: detections returned with a
  confirmed track id. Latency is per `update()` on an Apple M5 (Python 3.11).
* Reproduce: `python -m benchmarks.tracking_benchmark --seeds 20 --out benchmarks/results/tracking_2026-12-10.json`
  (the supervision reference row needs `supervision==0.26.1`, research venv only).

## Results (detector at conf >= 0.25, as the device runs today)

| Tracker | ID sw | Frag | False tracks | Misses | FP | MOTA | IDF1 | Continuity | µs/update (p95) |
|---|---|---|---|---|---|---|---|---|---|
| A previous matcher (greedy IoU/centre) | 200 | 2572 | 144 | 5064 | 1480 | 0.824 | 0.805 | 0.781 | 90 (255) |
| B + motion | 103 | 2562 | 155 | 5067 | 1465 | 0.827 | 0.859 | 0.832 | 104 (297) |
| C + motion + Hungarian | 204 | 2563 | 138 | 5069 | 1499 | 0.823 | 0.807 | 0.787 | 122 (332) |
| D + motion + two-stage | 133 | 2539 | 39 | 5096 | 1179 | 0.832 | 0.854 | 0.824 | 116 (311) |
| E + motion + two-stage, no low-score births (ByteTrack) | 91 | 2423 | **0** | 5399 | 10 | **0.856** | **0.876** | 0.833 | 97 (270) |
| **F + motion + tentative patience 1 (new default)** | **96** | 2558 | 34 | 5109 | 1266 | 0.831 | 0.866 | **0.837** | 97 (276) |
| G + motion + two-stage + tentative patience 1 | 110 | 2517 | 21 | 5168 | 1108 | 0.833 | 0.860 | 0.830 | 106 (285) |
| supervision 0.26.1 ByteTrack (reference) | 191 | 2259 | 12 | 8133 | 510 | 0.769 | 0.776 | 0.695 | 815 (1427) |

With the detector also returning boxes down to 0.10, F gives 66 switches (A:
165), IDF1 0.896 (A: 0.817). Full per-scene tables are in the results JSON.

## Why F and not ByteTrack (E)

* E is best on false tracks and MOTA because a box below 0.5 never starts a
  track. That also means a real person who only ever scores below 0.5 (dim
  room, partly visible) never gets an id: +7 % misses in the dim scene, +10 %
  in the busy room, and an occupancy dwell or zone rule could never fire for
  them. It also changes what consumers get (low-score detections with no id).
  The false "coat" track it removes is already filtered by each consumer's own
  confidence floor. Re-evaluate E once real device footage can calibrate the
  0.5 threshold.
* Hungarian (C) is consistently worse: the cost mixes IoU and centre distance,
  and minimising the total trades a good overlapping match for two mediocre
  ones. Greedy cheapest-first is the better assignment for this cost.
* Two-stage (D, G) only pays when the detector returns low-score boxes, and in
  the busy room it costs switches (a confident box claims a neighbour's track
  in the first stage).
* supervision's ByteTrack misses far more here (frame-count based Kalman, its
  activation threshold, and it never activated on the small fast child) and is
  ~8x slower in Python. It stays a Mac-side reference, not a dependency.
* Motion alone (B) regressed the fast child's IDF1 (overshoot on direction
  changes) and a stopped-while-undetected person (fixed by damping the
  extrapolation, tau 0.5 s); `tests/test_tracking_motion.py` pins both.

## Limits (read before quoting a number)

* Synthetic: these numbers measure association under an assumed detector, not
  the real DAMO-YOLO .hef, real occlusion or real people. The public real-video
  MOT benchmarks are non-commercial; the real check is replay of consented,
  annotated device footage through the same metrics (the hard-negative pipeline
  in `dataops/` records ID switches for exactly this).
* Pi 5 latency not measured (Pi unreachable). On the Mac the new default costs
  ~0.1 ms per detector run; even 5x slower on the Pi is ~0.5 ms against a
  detector run of tens of milliseconds.
* PersonTracker (occupancy's per-person lingering identity) got the same damped
  motion prediction (rows P1 -> P2: switches 271 -> 207, IDF1 0.782 -> 0.827,
  continuity 0.765 -> 0.800, misses unchanged; its many "false tracks" are by
  design: it has no confirmation step, lingering needs 30 s of dwell). BoxTracker
  (hands, baby items) is unchanged.
