"""COCO-protocol detection and keypoint metrics in plain numpy (no pycocotools needed).

Why a second implementation: the device venv has no pycocotools, and pycocotools
gives AP but not the one number the product actually runs at -- precision and
recall at a single confidence threshold. Every AP this module computes is
cross-checked against pycocotools on real data (research/cv_eval/evaluate.py
``--crosscheck``) and on hand-built cases (tests/test_cv_eval_metrics.py).

Conventions (identical to pycocotools COCOeval, area range "all"):
  * boxes are COCO ``[x, y, w, h]`` in pixels;
  * a crowd ground truth (``iscrowd=1``) is never a miss and absorbs any number
    of detections; IoU against it is intersection / detection area;
  * per image and class only the ``max_dets`` highest-scoring detections count;
  * a detection is matched greedily, in descending score, to the unmatched
    non-crowd truth of highest IoU >= the threshold (crowd only if none);
  * AP is the 101-point interpolated area under the monotone precision envelope.

Keypoints use the same machinery with OKS (object keypoint similarity) in place
of IoU; a truth with no labelled keypoints is ignored, as in COCOeval.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)

#: COCO-17 keypoint sigmas (pycocotools cocoeval.py), in COCO keypoint order.
COCO_KPT_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
                            1.07, 1.07, .87, .87, .89, .89]) / 10.0
COCO_KPT_NAMES = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
                  "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
                  "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")


# ----------------------------------------------------------------- similarity
def box_iou(dets: np.ndarray, gts: np.ndarray, iscrowd: Sequence[bool]) -> np.ndarray:
    """(D, G) IoU of xywh boxes; against a crowd truth, intersection / detection area."""
    dets = np.asarray(dets, dtype=np.float64).reshape(-1, 4)
    gts = np.asarray(gts, dtype=np.float64).reshape(-1, 4)
    if len(dets) == 0 or len(gts) == 0:
        return np.zeros((len(dets), len(gts)))
    dx1, dy1 = dets[:, 0:1], dets[:, 1:2]
    dx2, dy2 = dx1 + dets[:, 2:3], dy1 + dets[:, 3:4]
    gx1, gy1 = gts[:, 0], gts[:, 1]
    gx2, gy2 = gx1 + gts[:, 2], gy1 + gts[:, 3]
    iw = np.clip(np.minimum(dx2, gx2) - np.maximum(dx1, gx1), 0, None)
    ih = np.clip(np.minimum(dy2, gy2) - np.maximum(dy1, gy1), 0, None)
    inter = iw * ih
    d_area = dets[:, 2:3] * dets[:, 3:4]
    g_area = gts[:, 2] * gts[:, 3]
    crowd = np.asarray(iscrowd, dtype=bool).reshape(1, -1)
    union = np.where(crowd, d_area, d_area + g_area - inter)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out


def oks(dets: np.ndarray, gts: np.ndarray, gt_areas: Sequence[float], gt_boxes: np.ndarray,
        sigmas: np.ndarray = COCO_KPT_SIGMAS) -> np.ndarray:
    """(D, G) object keypoint similarity, exactly as pycocotools computeOks.

    ``dets``: (D, K*3) x, y, score; ``gts``: (G, K*3) x, y, visibility. A truth
    with no labelled keypoint is scored by distance to its box (COCOeval's rule,
    which only matters for ignored truths).
    """
    out = np.zeros((len(dets), len(gts)))
    if len(dets) == 0 or len(gts) == 0:
        return out
    dets = np.asarray(dets, dtype=np.float64).reshape(len(dets), -1)
    gts = np.asarray(gts, dtype=np.float64).reshape(len(gts), -1)
    var = (2 * sigmas) ** 2
    for j, g in enumerate(gts):
        xg, yg, vg = g[0::3], g[1::3], g[2::3]
        k1 = np.count_nonzero(vg > 0)
        bx, by, bw, bh = gt_boxes[j]
        x0, x1, y0, y1 = bx - bw, bx + 2 * bw, by - bh, by + 2 * bh
        for i, d in enumerate(dets):
            xd, yd = d[0::3], d[1::3]
            if k1 > 0:
                dx, dy = xd - xg, yd - yg
            else:
                dx = np.maximum(0, x0 - xd) + np.maximum(0, xd - x1)
                dy = np.maximum(0, y0 - yd) + np.maximum(0, yd - y1)
            e = (dx ** 2 + dy ** 2) / var / (gt_areas[j] + np.spacing(1)) / 2
            if k1 > 0:
                e = e[vg > 0]
            out[i, j] = np.sum(np.exp(-e)) / e.shape[0]
    return out


# ------------------------------------------------------------------- matching
@dataclass
class ImageMatch:
    """Per-detection outcome at each threshold: matched (T, D) and ignored (T, D)."""
    scores: np.ndarray
    matched: np.ndarray
    ignored: np.ndarray
    n_truth: int  # non-ignored truths


def match_image(scores: Sequence[float], sim: np.ndarray, gt_ignore: Sequence[bool],
                gt_crowd: Sequence[bool], thresholds: Sequence[float], max_dets: int = 100) -> ImageMatch:
    """Greedy COCOeval matching of one image's detections of one class.

    ``sim``: (D, G) IoU or OKS. ``gt_ignore`` truths are never misses and a
    detection matched to one is ignored. ``gt_crowd`` truths may absorb several
    detections (only crowds can be ignored-and-reusable in detection; in the
    keypoint task an ignored truth is a crowd or has no keypoints).
    """
    scores = np.asarray(scores, dtype=np.float64)
    g_ign = np.asarray(gt_ignore, dtype=bool)
    g_crowd = np.asarray(gt_crowd, dtype=bool)
    sim = np.asarray(sim, dtype=np.float64).reshape(len(scores), len(g_ign))
    order = np.argsort(-scores, kind="mergesort")[:max_dets]
    g_order = np.argsort(g_ign, kind="mergesort")  # non-ignored truths first
    scores = scores[order]
    sim = sim[order][:, g_order]
    g_ign, g_crowd = g_ign[g_order], g_crowd[g_order]
    n_t, n_d, n_g = len(thresholds), len(scores), len(g_order)
    matched = np.zeros((n_t, n_d), dtype=bool)
    ignored = np.zeros((n_t, n_d), dtype=bool)
    for ti, t in enumerate(thresholds):
        gt_taken = np.zeros(n_g, dtype=bool)
        for di in range(n_d):
            best_iou, m = min(t, 1 - 1e-10), -1
            for gi in range(n_g):
                if gt_taken[gi] and not g_crowd[gi]:
                    continue
                if m > -1 and not g_ign[m] and g_ign[gi]:
                    break
                if sim[di, gi] < best_iou:
                    continue
                best_iou, m = sim[di, gi], gi
            if m == -1:
                continue
            gt_taken[m] = True
            matched[ti, di] = True
            ignored[ti, di] = g_ign[m]
    return ImageMatch(scores, matched, ignored, int(np.count_nonzero(~g_ign)))


def accumulate(matches: Iterable[ImageMatch], recall_points: np.ndarray = RECALL_POINTS) -> dict:
    """AP per threshold (101-point), final recall per threshold, and the raw curve inputs."""
    matches = list(matches)
    n_truth = sum(m.n_truth for m in matches)
    n_t = matches[0].matched.shape[0] if matches else len(IOU_THRESHOLDS)
    if n_truth == 0:
        return {"n_truth": 0, "ap": [None] * n_t, "recall": [None] * n_t}
    scores = np.concatenate([m.scores for m in matches]) if matches else np.zeros(0)
    order = np.argsort(-scores, kind="mergesort")
    tp = np.concatenate([m.matched & ~m.ignored for m in matches], axis=1)[:, order]
    keep = ~np.concatenate([m.ignored for m in matches], axis=1)[:, order]
    aps, recalls = [], []
    for t in range(n_t):
        tps = tp[t][keep[t]]
        fps = ~tps
        ctp, cfp = np.cumsum(tps), np.cumsum(fps)
        if len(ctp) == 0:
            aps.append(0.0)
            recalls.append(0.0)
            continue
        rc = ctp / n_truth
        pr = ctp / np.maximum(ctp + cfp, np.spacing(1))
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        idx = np.searchsorted(rc, recall_points, side="left")
        q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
        aps.append(float(q.mean()))
        recalls.append(float(rc[-1]))
    return {"n_truth": n_truth, "ap": aps, "recall": recalls}


# --------------------------------------------------------- detection front end
Box = tuple[float, float, float, float]


@dataclass
class ClassEval:
    category_id: int
    n_truth: int
    ap: list  # per IoU threshold
    recall: list

    @property
    def ap50(self) -> Optional[float]:
        return self.ap[0]

    @property
    def ap50_95(self) -> Optional[float]:
        return None if self.ap[0] is None else float(np.mean(self.ap))


def group(gt: Mapping, results: Sequence[Mapping], image_ids: Optional[Iterable[int]] = None):
    """Index COCO ground truth and results by (image_id, category_id)."""
    ids = set(image_ids) if image_ids is not None else {im["id"] for im in gt["images"]}
    g: dict[tuple[int, int], list] = {}
    for a in gt["annotations"]:
        if a["image_id"] in ids:
            g.setdefault((a["image_id"], a["category_id"]), []).append(a)
    d: dict[tuple[int, int], list] = {}
    for r in results:
        if r["image_id"] in ids:
            d.setdefault((r["image_id"], r["category_id"]), []).append(r)
    return ids, g, d


def evaluate_detections(gt: Mapping, results: Sequence[Mapping], category_ids: Sequence[int],
                        image_ids: Optional[Iterable[int]] = None,
                        image_ids_per_class: Optional[Mapping[int, Iterable[int]]] = None,
                        thresholds: Sequence[float] = tuple(IOU_THRESHOLDS),
                        max_dets: int = 100) -> dict[int, ClassEval]:
    """COCO bbox AP per class. ``image_ids_per_class`` restricts a class to the
    images where it is exhaustively labelled (Open Images' verified labels)."""
    ids, g, d = group(gt, results, image_ids)
    out = {}
    for c in category_ids:
        img_ids = ids if image_ids_per_class is None else ids & set(image_ids_per_class.get(c, ()))
        ms = []
        for i in sorted(img_ids):  # COCOeval's image order: ties in score break the same way
            gts, dts = g.get((i, c), []), d.get((i, c), [])
            if not gts and not dts:
                continue
            crowd = [bool(a.get("iscrowd", 0)) for a in gts]
            sim = box_iou(np.array([r["bbox"] for r in dts]).reshape(-1, 4),
                          np.array([a["bbox"] for a in gts]).reshape(-1, 4), crowd)
            ms.append(match_image([r["score"] for r in dts], sim, crowd, crowd, thresholds, max_dets))
        acc = accumulate(ms) if ms else {"n_truth": 0, "ap": [None] * len(thresholds),
                                         "recall": [None] * len(thresholds)}
        out[c] = ClassEval(c, acc["n_truth"], acc["ap"], acc["recall"])
    return out


@dataclass
class OperatingPoint:
    threshold: float
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> Optional[float]:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> Optional[float]:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    def as_dict(self) -> dict:
        return {"threshold": self.threshold, "tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": self.precision, "recall": self.recall}


def operating_point(gt: Mapping, results: Sequence[Mapping], category_id: int, threshold: float,
                    iou: float = 0.5, image_ids: Optional[Iterable[int]] = None,
                    keep: Optional[Callable[[Mapping], bool]] = None, max_dets: int = 100) -> OperatingPoint:
    """Precision and recall of the detections scoring >= ``threshold`` (one IoU).

    A detection matched to a crowd truth is neither TP nor FP. ``keep`` drops
    detections before matching (a second-stage verifier's verdict).
    """
    ids, g, d = group(gt, results, image_ids)
    tp = fp = fn = 0
    for i in ids:
        gts = g.get((i, category_id), [])
        dts = sorted(d.get((i, category_id), []), key=lambda r: -r["score"])[:max_dets]
        dts = [r for r in dts if r["score"] >= threshold and (keep is None or keep(r))]
        if not gts and not dts:
            continue
        crowd = [bool(a.get("iscrowd", 0)) for a in gts]
        sim = box_iou(np.array([r["bbox"] for r in dts]).reshape(-1, 4),
                      np.array([a["bbox"] for a in gts]).reshape(-1, 4), crowd)
        m = match_image([r["score"] for r in dts], sim, crowd, crowd, [iou], max_dets)
        n_tp = int(np.count_nonzero(m.matched[0] & ~m.ignored[0]))
        tp += n_tp
        fp += int(np.count_nonzero(~m.matched[0]))
        fn += m.n_truth - n_tp
    return OperatingPoint(threshold, tp, fp, fn)


def pooled(ops: Iterable[OperatingPoint]) -> OperatingPoint:
    ops = list(ops)
    return OperatingPoint(ops[0].threshold if ops else 0.0, sum(o.tp for o in ops), sum(o.fp for o in ops),
                          sum(o.fn for o in ops))


def mean_defined(xs: Iterable[Optional[float]]) -> Optional[float]:
    vals = [x for x in xs if x is not None]
    return float(np.mean(vals)) if vals else None


# ------------------------------------------------------------------- keypoints
def evaluate_keypoints(gt: Mapping, results: Sequence[Mapping], category_id: int = 1,
                       image_ids: Optional[Iterable[int]] = None,
                       thresholds: Sequence[float] = tuple(IOU_THRESHOLDS), max_dets: int = 20) -> dict:
    """COCO keypoint AP/AR (OKS), area range "all", maxDets 20 -- COCOeval's keypoint default."""
    ids, g, d = group(gt, results, image_ids)
    ms = []
    for i in ids:
        gts, dts = g.get((i, category_id), []), d.get((i, category_id), [])
        if not gts and not dts:
            continue
        ign = [bool(a.get("iscrowd", 0)) or a.get("num_keypoints", 0) == 0 for a in gts]
        crowd = [bool(a.get("iscrowd", 0)) for a in gts]
        dts = sorted(dts, key=lambda r: -r["score"])[:max_dets]
        n_k = 3 * len(COCO_KPT_SIGMAS)
        sim = oks(np.array([r["keypoints"] for r in dts], dtype=np.float64).reshape(len(dts), n_k),
                  np.array([a["keypoints"] for a in gts], dtype=np.float64).reshape(len(gts), n_k),
                  [a["area"] for a in gts], np.array([a["bbox"] for a in gts]).reshape(-1, 4))
        ms.append(match_image([r["score"] for r in dts], sim, ign, crowd, thresholds, max_dets))
    acc = accumulate(ms)
    ap = acc["ap"]
    return {"n_truth": acc["n_truth"], "AP": mean_defined(ap), "AP50": ap[0], "AP75": ap[5],
            "AR": mean_defined(acc["recall"]), "AR50": acc["recall"][0], "per_threshold_ap": ap}


def keypoint_hits(pred: Sequence[float], truth: Sequence[float], area: float,
                  sigmas: np.ndarray = COCO_KPT_SIGMAS, min_similarity: float = 0.5) -> list[Optional[bool]]:
    """Per keypoint: None if not labelled in the truth, else whether the prediction's
    own OKS term exp(-d^2 / (2 s^2 k^2)) reaches ``min_similarity`` (0.5 = PCK-like)."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(truth, dtype=np.float64).reshape(-1, 3)
    var = (2 * sigmas) ** 2
    d2 = (p[:, 0] - t[:, 0]) ** 2 + (p[:, 1] - t[:, 1]) ** 2
    sim = np.exp(-d2 / var / (area + np.spacing(1)) / 2)
    return [None if t[k, 2] <= 0 else bool(sim[k] >= min_similarity) for k in range(len(t))]
