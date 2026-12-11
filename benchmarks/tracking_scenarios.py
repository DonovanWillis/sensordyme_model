"""Synthetic multi-person scenes with ground truth, for the tracker benchmark.

Why synthetic: the public MOT benchmarks with real footage (MOT17/MOT20,
DanceTrack) are licensed non-commercial, and SensorDyme has no consented,
annotated in-home video yet. A scene here is a few people moving on a 1280x720
image plane, rendered as the boxes a detector would return, with a stated noise
model. That makes every number reproducible (seeded) and lets each failure mode
be isolated, but it measures ASSOCIATION only, under an assumed detector: it is
not evidence about the real detector, real occlusion, or real people. The real
check is replay of recorded, consented, annotated device footage.

Noise model (per detector run):
  * the person in front (lower feet in the image) occludes the one behind; a
    fixed "pillar" occludes too. Visible fraction v: v < 0.3 -> missed;
    v < 0.65 -> confidence drops to U(0.10, 0.35) (the low-score detections
    ByteTrack's second stage exists for); otherwise U(0.55, 0.92)
  * a base miss rate (5 %, 15 % in `dim` scenes); in `dim` scenes a fully
    visible person scores U(0.30, 0.70), so "low score" does not mean "clutter"
  * box jitter: N(0, 4 %) of box width/height on each edge
  * clutter: random one-run false "person" boxes (Poisson 0.04/run,
    conf U(0.25, 0.45)) and, in `clutter` scenes, a static object (a coat on a
    chair) detected as a person in ~40 % of runs at conf U(0.26, 0.40)
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

W, H = 1280.0, 720.0
Box = tuple[float, float, float, float]


@dataclass
class Person:
    pid: int
    waypoints: list[tuple[float, float, float]]   # (t, x_centre, y_feet)
    scale: float = 1.0                             # 0.55 for a child
    pose_track: list[tuple[float, str]] = field(default_factory=lambda: [(0.0, "stand")])

    def at(self, t: float) -> tuple[float, float] | None:
        pts = self.waypoints
        if t < pts[0][0] or t > pts[-1][0]:
            return None
        for (t0, x0, y0), (t1, x1, y1) in itertools.pairwise(pts):
            if t0 <= t <= t1:
                a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
        return pts[-1][1], pts[-1][2]

    def pose(self, t: float) -> str:
        current = "stand"
        for t0, p in self.pose_track:
            if t >= t0:
                current = p
        return current

    def box(self, t: float) -> Box | None:
        pos = self.at(t)
        if pos is None:
            return None
        x, y = pos
        height = (0.55 * y - 40.0) * self.scale          # perspective: nearer = larger
        width = 0.38 * height
        pose = self.pose(t)
        if pose == "sit":
            height *= 0.62
            width *= 1.15
        elif pose == "lie":
            height, width = 0.32 * height, 1.05 * height
        return (x - width / 2, y - height, x + width / 2, y)


@dataclass
class Scenario:
    name: str
    people: list[Person]
    duration_s: float = 15.0
    rate_hz: float = 10.0
    dim: bool = False
    clutter: bool = False
    pillar: tuple[float, float] | None = None     # x-range of a full-height occluder


@dataclass
class Rendered:
    name: str
    seed: int
    times: list[float]
    gt: list[dict[int, Box]]
    detections: list[list[tuple[str, Box, float, int | None]]]   # (label, box, conf, gt id or None)


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _visible_fraction(pid: int, boxes: dict[int, Box], pillar: tuple[float, float] | None) -> float:
    me = boxes[pid]
    area = _area(me)
    if area <= 0:
        return 0.0
    # Rasterise coarsely: fraction of the box not covered by occluders in front.
    xs = np.linspace(me[0], me[2], 16)
    ys = np.linspace(me[1], me[3], 24)
    gx, gy = np.meshgrid(xs, ys)
    covered = np.zeros_like(gx, dtype=bool)
    for other, ob in boxes.items():
        if other == pid or ob[3] <= me[3]:     # only people whose feet are lower (nearer) occlude
            continue
        covered |= (gx >= ob[0]) & (gx <= ob[2]) & (gy >= ob[1]) & (gy <= ob[3])
    if pillar is not None:
        covered |= (gx >= pillar[0]) & (gx <= pillar[1])
    return float(1.0 - covered.mean())


def _box(a: np.ndarray) -> Box:
    return float(a[0]), float(a[1]), float(a[2]), float(a[3])


def render(sc: Scenario, seed: int) -> Rendered:
    rng = np.random.default_rng(seed)
    times = [i / sc.rate_hz for i in range(int(sc.duration_s * sc.rate_hz))]
    gt_frames: list[dict[int, Box]] = []
    det_frames: list[list[tuple[str, Box, float, int | None]]] = []
    base_miss = 0.15 if sc.dim else 0.05
    coat = (905.0, 330.0, 985.0, 520.0)
    for t in times:
        boxes = {p.pid: b for p in sc.people if (b := p.box(t)) is not None}
        boxes = {pid: b for pid, b in boxes.items() if b[2] > 0 and b[0] < W}
        gt_frames.append(boxes)
        dets: list[tuple[str, Box, float, int | None]] = []
        for pid, b in boxes.items():
            v = _visible_fraction(pid, boxes, sc.pillar)
            if v < 0.3 or rng.random() < base_miss:
                continue
            if v < 0.65:
                conf = rng.uniform(0.10, 0.35)
            elif sc.dim:      # a real person in a dim room often scores below 0.5
                conf = rng.uniform(0.30, 0.70)
            else:
                conf = rng.uniform(0.55, 0.92)
            w, h = b[2] - b[0], b[3] - b[1]
            jitter = rng.normal(0.0, 0.04, 4) * np.array([w, h, w, h])
            dets.append(("person", _box(np.array(b) + jitter), float(conf), pid))
        for _ in range(rng.poisson(0.04)):
            h = rng.uniform(150, 380)
            x, y = rng.uniform(100, W - 100), rng.uniform(h + 10, H - 5)
            dets.append(("person", (x - 0.19 * h, y - h, x + 0.19 * h, y), float(rng.uniform(0.25, 0.45)), None))
        if sc.clutter and rng.random() < 0.4:
            jitter = rng.normal(0.0, 0.03, 4) * 80
            dets.append(("person", _box(np.array(coat) + jitter), float(rng.uniform(0.26, 0.40)), None))
        det_frames.append([dets[i] for i in rng.permutation(len(dets))])
    return Rendered(sc.name, seed, times, gt_frames, det_frames)


def _walk(pid: int, start: tuple[float, float], end: tuple[float, float], t0: float, t1: float, **kw) -> Person:
    return Person(pid, [(t0, *start), (t1, *end)], **kw)


def scenarios(rng: np.random.Generator) -> list[Scenario]:
    """One draw of every scene family; the benchmark repeats this over seeds."""
    j = lambda s: float(rng.uniform(-s, s))  # noqa: E731 - small jitter on scene geometry
    out = [
        # Two people walk past each other at nearly the same depth: the classic swap.
        Scenario("cross_same_depth", [
            _walk(1, (80, 560 + j(10)), (1200, 575 + j(10)), 0.5, 12.0 + j(1)),
            _walk(2, (1200, 585 + j(10)), (80, 570 + j(10)), 0.5, 12.5 + j(1)),
        ]),
        # One passes in front of the other: the far one is occluded for ~1 s.
        Scenario("cross_depth", [
            _walk(1, (80, 690 + j(10)), (1200, 690 + j(10)), 0.5, 11.0 + j(1)),
            _walk(2, (1200, 520 + j(10)), (80, 520 + j(10)), 0.5, 13.0 + j(1)),
        ]),
        # Walking behind a pillar (furniture, a door frame).
        Scenario("pillar", [_walk(1, (60, 600 + j(20)), (1220, 610 + j(20)), 0.5, 10.0 + j(1))],
                 pillar=(560.0 + j(30), 690.0 + j(30))),
        # A child running and changing direction: fast relative to its own size.
        Scenario("fast_child", [Person(1, [(0.5, 150, 600), (2.0, 900, 620), (3.2, 300, 650),
                                            (4.5, 1100, 600), (6.0, 200, 630), (7.5, 1000, 660)], scale=0.55)]),
        # Walk in, sit, lie down (a fall-like change of box shape), get up, leave.
        Scenario("sit_lie", [Person(1, [(0.5, 100, 600), (4.0, 640, 620), (11.0, 640, 620), (14.5, 1200, 600)],
                                    pose_track=[(0.0, "stand"), (4.5, "sit"), (7.0, "lie"), (10.0, "sit"),
                                                (11.0, "stand")])]),
        # A false "person" (a coat on a chair) detected on and off, plus a real person.
        Scenario("clutter", [_walk(1, (1200, 640), (80, 620), 1.0, 13.0)], clutter=True),
        # A dim room: more misses.
        Scenario("dim_cross", [
            _walk(1, (80, 690), (1200, 690), 0.5, 11.0 + j(1)),
            _walk(2, (1200, 540), (80, 540), 0.5, 13.0 + j(1)),
        ], dim=True),
        # The detector throttled to 3 Hz (a hot Pi): bigger jumps between runs.
        Scenario("cross_depth_3hz", [
            _walk(1, (80, 690 + j(10)), (1200, 690 + j(10)), 0.5, 11.0 + j(1)),
            _walk(2, (1200, 520 + j(10)), (80, 520 + j(10)), 0.5, 13.0 + j(1)),
        ], rate_hz=3.0),
    ]
    # A busy room: five people wandering with pauses.
    group = []
    for pid in range(1, 6):
        t, pts = 0.0, []
        x, y = float(rng.uniform(150, 1130)), float(rng.uniform(460, 700))
        while t < 15.0:
            pts.append((t, x, y))
            x = float(np.clip(x + rng.normal(0, 260), 80, 1200))
            y = float(np.clip(y + rng.normal(0, 70), 450, 710))
            step = float(rng.uniform(1.2, 2.8))
            t = t + step
            if rng.random() < 0.3:            # pause
                pts.append((t, pts[-1][1], pts[-1][2]))
                t += float(rng.uniform(0.5, 2.0))
        group.append(Person(pid, pts))
    out.append(Scenario("group_of_five", group))
    return out


def speed_px_s(person: Person) -> float:
    pts = person.waypoints
    dist = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in itertools.pairwise(pts))
    return dist / max(1e-6, pts[-1][0] - pts[0][0])
