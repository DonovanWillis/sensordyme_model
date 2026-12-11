"""Tracker benchmark: identity switches, fragmentation, false tracks, continuity,
latency and memory, for the device's tracker and candidates, on the synthetic
scenes in benchmarks/tracking_scenarios.py (read its docstring for what that
does and does not measure).

    python -m benchmarks.tracking_benchmark --seeds 20 --out benchmarks/results/tracking.json

Two detector regimes, because ByteTrack's main idea needs one of them:
  * conf>=0.25: what the device's detector returns today (it runs at the lowest
    confidence any consumer asks for, 0.25 by default)
  * conf>=0.10: the detector also returning low-score boxes, so a tracker can use
    them to keep an occluded person's identity (ByteTrack's second stage)

Hypotheses scored are what consumers see: every detection that came back with a
CONFIRMED track id. `supervision.ByteTrack` (MIT) is included as the reference
implementation when it is importable (Mac research venv only, never the device).
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np

from benchmarks.tracking_scenarios import Rendered, render, scenarios
from core.tracking import ObjectTracker
from evaluation.tracking_metrics import TrackingMetrics, aggregate, evaluate

Det = tuple[str, tuple[float, float, float, float], float]


class _ObjectTrackerAdapter:
    def __init__(self, **kw) -> None:
        self.tracker = ObjectTracker(**kw)

    def update(self, dets: list[Det], now: float) -> dict[int, tuple]:
        ids = self.tracker.update(dets, now)
        confirmed = {t.track_id for t in self.tracker.tracks() if t.confirmed}
        return {i: d[1] for i, d in zip(ids, dets, strict=True) if i is not None and i in confirmed}


class _PersonTrackerAdapter:
    """occupancy's per-person tracker (lingering identity), fed box-derived skeletons as occupancy does."""

    def __init__(self, **kw) -> None:
        from core.tracking import PersonTracker

        self.tracker = PersonTracker(**kw)

    def update(self, dets: list[Det], now: float) -> dict[int, tuple]:
        from core.keypoints import from_detection_box

        skeletons = [from_detection_box(box) for _label, box, _conf in dets if _label == "person"]
        boxes = {id(s): box for s, (_l, box, _c) in zip(skeletons, dets, strict=False)}
        return {t.track_id: boxes[id(t.skeleton)] for t in self.tracker.update(skeletons, now)
                if id(t.skeleton) in boxes}


class _SupervisionByteTrack:
    def __init__(self, rate_hz: float) -> None:
        import supervision as sv

        self.sv = sv
        # lost_track_buffer is in 30 fps frames, scaled by frame_rate/30: 60 -> 2 s, matching the device's grace.
        self.tracker = sv.ByteTrack(track_activation_threshold=0.25, lost_track_buffer=60,
                                    minimum_matching_threshold=0.8, frame_rate=max(1, round(rate_hz)),
                                    minimum_consecutive_frames=2)

    def update(self, dets: list[Det], now: float) -> dict[int, tuple]:
        del now
        sv = self.sv
        if dets:
            xyxy = np.array([d[1] for d in dets], dtype=float)
            conf = np.array([d[2] for d in dets], dtype=float)
        else:
            xyxy, conf = np.zeros((0, 4)), np.zeros(0)
        out = self.tracker.update_with_detections(sv.Detections(xyxy=xyxy, confidence=conf,
                                                                class_id=np.zeros(len(dets), dtype=int)))
        return {int(t): tuple(float(v) for v in b) for b, t in zip(out.xyxy, out.tracker_id, strict=True)
                if t is not None and t >= 0}


def candidates(rate_hz: float) -> dict[str, Callable[[], object]]:
    def a(**kw):
        base = {"motion": False, "two_stage": False, "tentative_patience": None}
        return lambda: _ObjectTrackerAdapter(**{**base, **kw})

    out: dict[str, Callable[[], object]] = {
        "A previous device matcher (greedy IoU/centre)": a(),
        "B + motion": a(motion=True),
        "D + motion + two-stage": a(motion=True, two_stage=True),
        "E + motion + two-stage, no low births (ByteTrack)": a(motion=True, two_stage=True, low_births=False),
        "F + motion + tentative patience 1 (NEW DEFAULT)": a(motion=True, tentative_patience=1),
        "G + motion + two-stage + tentative patience 1": a(motion=True, two_stage=True, tentative_patience=1),
    }
    out["P1 PersonTracker (occupancy lingering), previous"] = lambda: _PersonTrackerAdapter(motion=False)
    out["P2 PersonTracker + motion (NEW DEFAULT)"] = lambda: _PersonTrackerAdapter(motion=True)
    try:
        import supervision  # noqa: F401

        out["supervision.ByteTrack (reference)"] = lambda: _SupervisionByteTrack(rate_hz)
    except ImportError:
        pass
    return out


def run_one(make: Callable[[], object], scene: Rendered, min_conf: float) -> tuple[TrackingMetrics, list[float]]:
    tracker = make()
    hyp, lat = [], []
    for t, dets in zip(scene.times, scene.detections, strict=True):
        inputs = [(label, box, conf) for label, box, conf, _gt in dets if conf >= min_conf]
        started = time.perf_counter()
        out = tracker.update(inputs, t)  # type: ignore[attr-defined]
        lat.append((time.perf_counter() - started) * 1e6)
        hyp.append(out)
    return evaluate(scene.gt, hyp), lat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    scenes = [render(sc, seed) for seed in range(args.seeds) for sc in scenarios(np.random.default_rng(seed))]
    rates = {s.name: round(1.0 / (s.times[1] - s.times[0])) for s in scenes}
    report: dict = {"seeds": args.seeds, "sequences": len(scenes), "python": platform.python_version(),
                    "machine": platform.machine(), "results": {}}
    for regime, min_conf in (("conf>=0.25", 0.25), ("conf>=0.10", 0.10)):
        for name in candidates(10.0):
            per_scene: dict[str, list[TrackingMetrics]] = {}
            latencies: list[float] = []
            tracemalloc.start()
            for scene in scenes:
                make = candidates(rates[scene.name])[name]
                metrics, lat = run_one(make, scene, min_conf)
                per_scene.setdefault(scene.name, []).append(metrics)
                latencies += lat
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            everything = [m for ms in per_scene.values() for m in ms]
            latencies.sort()
            report["results"].setdefault(regime, {})[name] = {
                "overall": aggregate(everything),
                "by_scene": {k: {kk: v for kk, v in aggregate(ms).items()
                                 if kk in ("id_switches", "fragmentations", "false_tracks", "misses",
                                           "false_positives", "mota", "idf1", "continuity")}
                             for k, ms in per_scene.items()},
                "update_us": {"mean": round(statistics.fmean(latencies), 1),
                              "p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
                              "max": round(latencies[-1], 1)},
                "peak_traced_kib": round(peak / 1024, 1),
            }
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    for regime, rows in report["results"].items():
        print(f"\n== detector {regime}: {report['sequences']} sequences")
        print(f"{'tracker':52s} {'IDSW':>5s} {'Frag':>5s} {'FalseTr':>7s} {'Miss':>6s} {'FP':>5s} "
              f"{'MOTA':>6s} {'IDF1':>6s} {'Cont':>6s} {'us/upd':>7s} {'p95':>6s}")
        for name, r in rows.items():
            o = r["overall"]
            print(f"{name:52s} {o['id_switches']:5d} {o['fragmentations']:5d} {o['false_tracks']:7d} "
                  f"{o['misses']:6d} {o['false_positives']:5d} {o['mota']:6.3f} {o['idf1']:6.3f} "
                  f"{o['continuity']:6.3f} {r['update_us']['mean']:7.1f} {r['update_us']['p95']:6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
