"""Multi-object tracking metrics: CLEAR-MOT (MOTA, ID switches, fragmentation)
and IDF1, computed from per-frame ground truth and tracker output.

Definitions follow the standard ones (Bernardin & Stiefelhagen 2008 for
CLEAR-MOT; Ristani et al. 2016 for IDF1) and py-motmetrics' conventions, which
this module was cross-checked against (docs/research/TRACKING_BENCHMARK.md):

* per frame, a ground-truth object and a hypothesis can match only if their
  IoU >= `iou_threshold` (0.5 by default)
* each object's last correspondence (even across frames where it was missed)
  is kept while still valid; the rest are assigned by minimum total (1 - IoU)
  (Hungarian)
* an ID switch is a ground-truth object matched to a different hypothesis id
  than the one it was last matched to (gaps in between do not reset it)
* a fragmentation is a ground-truth trajectory whose tracked status goes
  tracked -> untracked -> tracked again (counted per resumption)
* IDF1 is the F1 of identity-consistent detections under the best one-to-one
  mapping of ground-truth ids to hypothesis ids over the whole sequence, where a
  pair is identity-consistent in every frame its boxes overlap >= the threshold
  (independently of the per-frame CLEAR-MOT assignment)

Two SensorDyme-oriented additions, reported next to the standard ones:

* `false_tracks`: hypothesis ids that never matched ground truth for at least
  half of their detections (a "person" that was never there: the tracking
  analogue of a false alert)
* `continuity`: mean over ground-truth objects of the fraction of their frames
  covered by their single dominant hypothesis id (1.0 = one unbroken identity
  for the whole visit; what dwell timers and zone membership depend on)

Inputs are plain data: one dict per frame, `{gt_id: box}` and `{hyp_id: box}`,
boxes as (x1, y1, x2, y2). Nothing here knows about any tracker.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

Box = tuple[float, float, float, float]
Frame = Mapping[int, Box]


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class TrackingMetrics:
    frames: int
    gt_objects: int
    gt_detections: int
    hyp_detections: int
    matches: int
    false_positives: int
    misses: int
    id_switches: int
    fragmentations: int
    mota: float
    motp_iou: float
    idf1: float
    idp: float
    idr: float
    mostly_tracked: int
    mostly_lost: int
    false_tracks: int
    hyp_ids: int
    continuity: float

    def as_dict(self) -> dict:
        out = asdict(self)
        for key in ("mota", "motp_iou", "idf1", "idp", "idr", "continuity"):
            out[key] = round(out[key], 4)
        return out


def evaluate(gt_frames: Sequence[Frame], hyp_frames: Sequence[Frame], iou_threshold: float = 0.5) -> TrackingMetrics:
    if len(gt_frames) != len(hyp_frames):
        raise ValueError("ground truth and hypotheses must cover the same frames")

    last_match: dict[int, int] = {}       # gt id -> hyp id it was last matched to
    tracked_state: dict[int, bool] = {}   # gt id -> tracked in the latest frame it appeared
    ever_tracked: dict[int, bool] = defaultdict(bool)
    gt_frames_seen: dict[int, int] = defaultdict(int)
    gt_frames_tracked: dict[int, int] = defaultdict(int)
    pair_frames: dict[tuple[int, int], int] = defaultdict(int)   # (gt, hyp) -> frames matched
    overlap_frames: dict[tuple[int, int], int] = defaultdict(int)  # (gt, hyp) -> frames IoU >= thr (IDF1)
    hyp_det_count: dict[int, int] = defaultdict(int)
    hyp_matched_count: dict[int, int] = defaultdict(int)

    matches = fps = misses = switches = frags = 0
    iou_sum = 0.0
    gt_total = hyp_total = 0

    for gt, hyp in zip(gt_frames, hyp_frames, strict=True):
        gt_total += len(gt)
        hyp_total += len(hyp)
        for h in hyp:
            hyp_det_count[h] += 1
        for g, gb in gt.items():
            for h, hb in hyp.items():
                if iou(gb, hb) >= iou_threshold:
                    overlap_frames[(g, h)] += 1
        matched: dict[int, int] = {}
        # 1. re-establish each object's last correspondence while still valid
        for g in gt:
            h = last_match.get(g)
            if h is not None and h in hyp and h not in matched.values() and iou(gt[g], hyp[h]) >= iou_threshold:
                matched[g] = h
        # 2. Hungarian over the rest
        free_g = [g for g in gt if g not in matched]
        used_h = set(matched.values())
        free_h = [h for h in hyp if h not in used_h]
        if free_g and free_h:
            cost = np.ones((len(free_g), len(free_h)))
            for i, g in enumerate(free_g):
                for j, h in enumerate(free_h):
                    overlap = iou(gt[g], hyp[h])
                    if overlap >= iou_threshold:
                        cost[i, j] = 1.0 - overlap
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols, strict=True):
                if cost[i, j] < 1.0:
                    matched[free_g[i]] = free_h[j]
        # 3. tally
        for g, h in matched.items():
            if g in last_match and last_match[g] != h:
                switches += 1
            last_match[g] = h
            iou_sum += iou(gt[g], hyp[h])
            pair_frames[(g, h)] += 1
            hyp_matched_count[h] += 1
        for g in gt:
            gt_frames_seen[g] += 1
            is_tracked = g in matched
            if is_tracked:
                gt_frames_tracked[g] += 1
                if ever_tracked[g] and tracked_state.get(g) is False:
                    frags += 1
                ever_tracked[g] = True
            tracked_state[g] = is_tracked
        matches += len(matched)
        misses += len(gt) - len(matched)
        fps += len(hyp) - len(matched)

    # IDF1: one-to-one gt id <-> hyp id mapping maximising identity-true positives
    gt_ids = sorted(gt_frames_seen)
    hyp_ids = sorted(hyp_det_count)
    idtp = 0
    if gt_ids and hyp_ids:
        weights = np.zeros((len(gt_ids), len(hyp_ids)))
        for (g, h), n in overlap_frames.items():
            weights[gt_ids.index(g), hyp_ids.index(h)] = n
        rows, cols = linear_sum_assignment(-weights)
        idtp = int(sum(weights[r, c] for r, c in zip(rows, cols, strict=True)))
    idf1 = 2 * idtp / (gt_total + hyp_total) if gt_total + hyp_total else 1.0
    idp = idtp / hyp_total if hyp_total else 1.0
    idr = idtp / gt_total if gt_total else 1.0

    coverage = {g: gt_frames_tracked[g] / gt_frames_seen[g] for g in gt_ids}
    dominant = {}
    for g in gt_ids:
        best = max((n for pair, n in pair_frames.items() if pair[0] == g), default=0)
        dominant[g] = best / gt_frames_seen[g]

    return TrackingMetrics(
        frames=len(gt_frames), gt_objects=len(gt_ids), gt_detections=gt_total, hyp_detections=hyp_total,
        matches=matches, false_positives=fps, misses=misses, id_switches=switches, fragmentations=frags,
        mota=1.0 - (misses + fps + switches) / gt_total if gt_total else 1.0,
        motp_iou=iou_sum / matches if matches else 0.0,
        idf1=idf1, idp=idp, idr=idr,
        mostly_tracked=sum(1 for v in coverage.values() if v >= 0.8),
        mostly_lost=sum(1 for v in coverage.values() if v < 0.2),
        false_tracks=sum(1 for h in hyp_ids if hyp_matched_count[h] < 0.5 * hyp_det_count[h]),
        hyp_ids=len(hyp_ids),
        continuity=sum(dominant.values()) / len(dominant) if dominant else 1.0,
    )


def aggregate(results: Sequence[TrackingMetrics]) -> dict:
    """Pool counts over sequences (the standard way to report a benchmark)."""
    keys = ("frames", "gt_objects", "gt_detections", "hyp_detections", "matches", "false_positives", "misses",
            "id_switches", "fragmentations", "mostly_tracked", "mostly_lost", "false_tracks", "hyp_ids")
    pooled: dict[str, float] = {k: sum(getattr(r, k) for r in results) for k in keys}
    gt = pooled["gt_detections"]
    pooled["mota"] = round(1.0 - (pooled["misses"] + pooled["false_positives"] + pooled["id_switches"]) / gt, 4) if gt else 1.0
    # IDF1 pooled by identity-true-positive counts
    idtp = sum(r.idf1 * (r.gt_detections + r.hyp_detections) / 2 for r in results)
    denom = gt + pooled["hyp_detections"]
    pooled["idf1"] = round(2 * idtp / denom, 4) if denom else 1.0
    objs = sum(r.gt_objects for r in results)
    pooled["continuity"] = round(sum(r.continuity * r.gt_objects for r in results) / objs, 4) if objs else 1.0
    return pooled
