"""Grounding DINO as a Mac-side SECOND-STAGE VERIFIER of the device detector, measured on COCO.

    T=$SENSORDYME_DATA_ROOT/tools/cveval-venv/bin/python
    $T -m research.cv_eval.verifier \
        --detector damo-t-coco-val2017-commercial/results_legacy.json \
        --verifier gdino-tiny-coco-val2017-commercial/results.json \
        --out research/cv_eval/results/verifier_gdino_on_damo_coco.json

The question: for detector boxes NEAR the operating threshold, does asking
Grounding DINO "is there a <class> here?" remove false positives at a small
cost in recall?

Rule. A detector box with score in the review band [band_lo, band_hi) is kept
only if Grounding DINO -- run once on the full frame with the class list as the
prompt -- has a box of the same class with IoU >= ``match_iou`` and score >= tau.
Boxes scoring >= band_hi are kept unconditionally; below band_lo, dropped.
  * "filter": band_lo = 0.25 (the device default): fewer alarms, same threshold;
  * "rescue": band_lo < 0.25: let verified low-confidence boxes in as well.

tau (and the band) are chosen on the EVEN image ids and reported on the ODD
ones, so the reported effect is not tuned on the data it is measured on.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Optional

import numpy as np

from research.cv_eval import common as cm
from research.cv_eval import metrics as mt

BASE_THRESHOLD = 0.25
TAUS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)
BANDS = ((0.25, 0.35), (0.25, 0.5), (0.25, 1.01), (0.15, 0.35), (0.15, 0.5), (0.1, 0.5))
MATCH_IOU = 0.5


def support_scores(det_results: list[dict], ver_results: list[dict], match_iou: float = MATCH_IOU) -> list[float]:
    """For each detector box: the best verifier score of the same class at IoU >= match_iou (0 if none)."""
    ver = defaultdict(list)
    for r in ver_results:
        ver[(r["image_id"], r["category_id"])].append(r)
    out = []
    for r in det_results:
        cands = ver.get((r["image_id"], r["category_id"]), [])
        if not cands:
            out.append(0.0)
            continue
        iou = mt.box_iou(np.array([r["bbox"]]), np.array([c["bbox"] for c in cands]), [False] * len(cands))[0]
        ok = iou >= match_iou
        out.append(float(max((c["score"] for c, k in zip(cands, ok, strict=True) if k), default=0.0)))
    return out


def apply(det_results: list[dict], support: list[float], band: tuple[float, float], tau: float) -> list[dict]:
    lo, hi = band
    return [r for r, s in zip(det_results, support, strict=True)
            if r["score"] >= hi or (r["score"] >= lo and s >= tau)]


def pooled_op(gt: dict, results: list[dict], cat_ids: list[int], threshold: float,
              image_ids: Optional[list[int]] = None) -> dict:
    per = {c: mt.operating_point(gt, results, c, threshold, image_ids=image_ids) for c in cat_ids}
    pooled = mt.pooled(per.values())
    return {"pooled": pooled.as_dict(), "per_class": {c: o.as_dict() for c, o in per.items()}}


def evaluate_rule(gt, det, support, cat_ids, band, tau, image_ids) -> dict:
    kept = apply(det, support, band, tau)
    return pooled_op(gt, kept, cat_ids, 0.0, image_ids)


def f1(p: Optional[float], r: Optional[float]) -> float:
    return 0.0 if not p or not r else 2 * p * r / (p + r)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detector", required=True)
    p.add_argument("--verifier", required=True)
    p.add_argument("--max-recall-loss", type=float, default=0.01,
                   help="selection: largest FP cut whose pooled recall loss on the tuning half is <= this")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    gt_path = cm.coco_gt("instances")
    gt = cm.load_json(gt_path)
    id_of = {c["name"]: c["id"] for c in gt["categories"]}
    name_of = {v: k for k, v in id_of.items()}
    cat_ids = [id_of[n] for n in cm.SD_CLASSES]
    ver = cm.load_json(cm.EVAL_DIR / a.verifier)
    ver_images = {r["image_id"] for r in ver}
    all_ids = sorted(im["id"] for im in gt["images"])
    det = [r for r in cm.load_json(cm.EVAL_DIR / a.detector) if r["category_id"] in set(cat_ids)]
    support = support_scores(det, ver)
    tune = [i for i in all_ids if i % 2 == 0]
    test = [i for i in all_ids if i % 2 == 1]

    def baseline(ids):
        return pooled_op(gt, [r for r in det if r["score"] >= BASE_THRESHOLD], cat_ids, 0.0, ids)

    base_tune, base_test = baseline(tune), baseline(test)
    sweep = []
    for band in BANDS:
        for tau in TAUS:
            o = evaluate_rule(gt, det, support, cat_ids, band, tau, tune)["pooled"]
            b = base_tune["pooled"]
            sweep.append({"band": band, "tau": tau, "tune": o, "fp_cut": 1 - o["fp"] / max(1, b["fp"]),
                          "recall_change": o["recall"] - b["recall"], "precision_change": o["precision"] - b["precision"],
                          "f1": f1(o["precision"], o["recall"])})

    def choose(filter_only: bool):
        cands = [s for s in sweep if (s["band"][0] == BASE_THRESHOLD) == filter_only
                 and s["recall_change"] >= -a.max_recall_loss]
        if filter_only:
            return max(cands, key=lambda s: (s["fp_cut"], s["recall_change"]), default=None)
        return max(cands, key=lambda s: s["f1"], default=None)

    chosen = {"filter": choose(True), "rescue": choose(False)}
    report = {"detector": a.detector, "verifier": a.verifier, "ground_truth": cm.rel(gt_path),
              "verifier_images": len(ver_images), "classes": [name_of[c] for c in cat_ids],
              "base_threshold": BASE_THRESHOLD, "match_iou": MATCH_IOU,
              "split": "tau/band chosen on even image ids (tune), reported on odd image ids (test)",
              "selection": {"filter": f"max FP cut with pooled recall loss <= {a.max_recall_loss} on tune",
                            "rescue": f"max pooled F1 with recall loss <= {a.max_recall_loss} on tune (band_lo < 0.25)"},
              "baseline": {"tune": base_tune["pooled"], "test": base_test["pooled"]},
              "sweep_on_tune": sweep, "chosen": {}}
    for kind, s in chosen.items():
        if s is None:
            report["chosen"][kind] = None
            continue
        t = evaluate_rule(gt, det, support, cat_ids, tuple(s["band"]), s["tau"], test)
        b = base_test
        per_class = {}
        for c in cat_ids:
            bo, vo = b["per_class"][c], t["per_class"][c]
            if bo["tp"] + bo["fn"] == 0:
                continue
            per_class[name_of[c]] = {"baseline": bo, "verified": vo}
        n_reviewed = sum(1 for r, _s in zip(det, support, strict=True) if r["image_id"] % 2 == 1
                         and s["band"][0] <= r["score"] < s["band"][1])
        report["chosen"][kind] = {
            "band": s["band"], "tau": s["tau"], "test": t["pooled"], "baseline_test": b["pooled"],
            "fp_removed": b["pooled"]["fp"] - t["pooled"]["fp"], "tp_lost": b["pooled"]["tp"] - t["pooled"]["tp"],
            "fp_cut_fraction": 1 - t["pooled"]["fp"] / max(1, b["pooled"]["fp"]),
            "recall_change": t["pooled"]["recall"] - b["pooled"]["recall"],
            "precision_change": t["pooled"]["precision"] - b["pooled"]["precision"],
            "boxes_sent_to_verifier_on_test": n_reviewed,
            "images_on_test": len(test), "per_class_test": per_class}
    # The control: does simply RAISING the detector threshold buy the same precision for less recall?
    control = []
    for thr in np.round(np.arange(0.25, 0.80, 0.025), 3):
        o = pooled_op(gt, [r for r in det if r["score"] >= thr], cat_ids, 0.0, test)["pooled"]
        control.append({"threshold": float(thr), "precision": o["precision"], "recall": o["recall"],
                        "tp": o["tp"], "fp": o["fp"]})
    report["threshold_only_on_test"] = control
    for c in report["chosen"].values():
        if c:
            same = [x for x in control if x["precision"] is not None and x["precision"] >= c["test"]["precision"]]
            best = max(same, key=lambda x: x["recall"], default=None)
            c["threshold_only_at_same_precision"] = best
            c["recall_advantage_over_threshold_only"] = None if best is None else c["test"]["recall"] - best["recall"]
    cm.write_json(a.out, report)
    print("baseline test", base_test["pooled"])
    for c in report["chosen"].values():
        if c:
            print("threshold-only at same precision:", c["threshold_only_at_same_precision"])
    for kind, c in report["chosen"].items():
        if c:
            print(kind, "band", c["band"], "tau", c["tau"], "test", c["test"], "fp_removed", c["fp_removed"],
                  "tp_lost", c["tp_lost"])


if __name__ == "__main__":
    main()
