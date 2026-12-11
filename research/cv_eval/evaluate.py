"""Score COCO-format detection results: per-class AP50 / AP50-95 and operating points.

    T=$SENSORDYME_DATA_ROOT/tools/cveval-venv/bin/python
    $T -m research.cv_eval.evaluate --dataset coco --results damo-t-coco-val2017-commercial/results_legacy.json \
        --out research/cv_eval/results/damo_t_coco_legacy.json
    $T -m research.cv_eval.evaluate --dataset oi --results damo-t-oi7-sd-v1/results_legacy.json --out ...

``--results`` is relative to ``<data root>/evaluation/``. AP comes from
pycocotools (the reference) AND from research/cv_eval/metrics.py; the report
records both and the largest disagreement, so a metric bug cannot hide.
Operating points (precision/recall at one confidence, IoU 0.50) come from
metrics.py only: pycocotools has no such number.

Open Images: the subset is not exhaustively labelled, so each class is scored
only on the images where it was verified (present, or human-verified absent);
group-of boxes are COCO crowd boxes. That makes the OI numbers comparable in
spirit to the Open Images protocol, not identical to it (OI also expands the
class hierarchy and scores group-of boxes as one hit).
"""

from __future__ import annotations

import argparse
import contextlib
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import numpy as np

from research.cv_eval import common as cm
from research.cv_eval import metrics as mt

OPERATING_THRESHOLDS = (0.25,)  # HailoYOLO.predict default conf
#: The product's shipped per-class gates (config.yaml driver_attention), reported next to 0.25.
PRODUCT_GATES = {"cell phone": 0.20, "person": 0.50}


def pycoco_per_class(gt_path: Path, results: list[dict], cat_ids: Sequence[int],
                     img_ids_per_class: Optional[dict[int, list[int]]] = None) -> dict[int, dict]:
    """{cat: {ap50, ap50_95, recall}} from pycocotools (area all, maxDets 100)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
        dt = gt.loadRes(results) if results else None
    out: dict[int, dict] = {}
    groups = ([(list(cat_ids), None)] if img_ids_per_class is None
              else [([c], img_ids_per_class.get(c, [])) for c in cat_ids])
    for cats, imgs in groups:
        if dt is None or (imgs is not None and not imgs):
            out.update({c: {"ap50": None, "ap50_95": None, "recall": None} for c in cats})
            continue
        ev = COCOeval(gt, dt, "bbox")
        ev.params.catIds = cats
        if imgs is not None:
            ev.params.imgIds = imgs
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
            ev.accumulate()
        prec = ev.eval["precision"]  # T, R, K, A, M
        rec = ev.eval["recall"]      # T, K, A, M
        for k, c in enumerate(ev.params.catIds):  # COCOeval sorts catIds: index by ITS order
            p = prec[:, :, k, 0, 2]
            if (p < 0).all():
                out[c] = {"ap50": None, "ap50_95": None, "recall": None}
                continue
            ap_t = [float(np.mean(p[t][p[t] > -1])) if (p[t] > -1).any() else 0.0 for t in range(p.shape[0])]
            out[c] = {"ap50": ap_t[0], "ap50_95": float(np.mean(ap_t)), "recall": float(rec[0, k, 0, 2])}
    return out


def evaluate(dataset: str, results: list[dict], class_names: Optional[Sequence[str]] = None,
             thresholds: Sequence[float] = OPERATING_THRESHOLDS, with_pycoco: bool = True,
             only_images: Optional[Sequence[int]] = None) -> dict:
    """``only_images``: the images the model was actually run on (a subset run)."""
    if dataset == "coco":
        gt_path = cm.coco_gt("instances")
    else:
        gt_path = cm.OI_INSTANCES
    gt = cm.load_json(gt_path)
    name_of = {c["id"]: c["name"] for c in gt["categories"]}
    id_of = {v: k for k, v in name_of.items()}
    if class_names is None:
        class_names = [n for n in cm.SD_CLASSES if n in id_of] if dataset == "coco" else \
            [n for n in id_of if not n.startswith("extra:")]
    cat_ids = [id_of[n] for n in class_names if n in id_of]
    per_class_imgs = cm.oi_verified_images(gt) if dataset == "oi" else None
    if only_images is not None:
        keep = set(only_images)
        if per_class_imgs is None:
            per_class_imgs = {c: sorted(keep) for c in cat_ids}
        else:
            per_class_imgs = {c: [i for i in v if i in keep] for c, v in per_class_imgs.items()}
    ours = mt.evaluate_detections(gt, results, cat_ids, image_ids_per_class=per_class_imgs)
    ref = pycoco_per_class(gt_path, results, cat_ids, per_class_imgs) if with_pycoco else {}

    rows, max_diff = [], 0.0
    for c in cat_ids:
        e = ours[c]
        imgs = None if per_class_imgs is None else per_class_imgs.get(c, [])
        row = {"class": name_of[c], "category_id": c, "n_truth": e.n_truth,
               "n_images": len(gt["images"]) if imgs is None else len(imgs),
               "ap50": e.ap50, "ap50_95": e.ap50_95, "max_recall_iou50": e.recall[0]}
        for t in sorted(set(thresholds) | ({PRODUCT_GATES[name_of[c]]} if name_of[c] in PRODUCT_GATES else set())):
            op = mt.operating_point(gt, results, c, t, image_ids=imgs)
            row[f"op@{t:.2f}"] = op.as_dict()
        if c in ref:
            row["pycocotools"] = ref[c]
            for k in ("ap50", "ap50_95"):
                if ref[c][k] is not None and row[k] is not None:
                    max_diff = max(max_diff, abs(ref[c][k] - row[k]))
        rows.append(row)

    overall = {"classes": len(rows), "classes_with_truth": sum(r["n_truth"] > 0 for r in rows),
               "mAP50": mt.mean_defined(r["ap50"] for r in rows if r["n_truth"] > 0),
               "mAP50_95": mt.mean_defined(r["ap50_95"] for r in rows if r["n_truth"] > 0)}
    if ref:
        overall["pycocotools_mAP50"] = mt.mean_defined(ref[c]["ap50"] for c in cat_ids if ours[c].n_truth > 0)
        overall["pycocotools_mAP50_95"] = mt.mean_defined(ref[c]["ap50_95"] for c in cat_ids
                                                          if ours[c].n_truth > 0)
        overall["max_abs_diff_ours_vs_pycocotools"] = max_diff
    for t in thresholds:
        pooled = mt.pooled(mt.OperatingPoint(t, r[f"op@{t:.2f}"]["tp"], r[f"op@{t:.2f}"]["fp"],
                                             r[f"op@{t:.2f}"]["fn"]) for r in rows)
        overall[f"pooled_op@{t:.2f}"] = pooled.as_dict()
        overall[f"macro_precision@{t:.2f}"] = mt.mean_defined(r[f"op@{t:.2f}"]["precision"] for r in rows
                                                              if r["n_truth"] > 0)
        overall[f"macro_recall@{t:.2f}"] = mt.mean_defined(r[f"op@{t:.2f}"]["recall"] for r in rows
                                                           if r["n_truth"] > 0)
    return {"dataset": dataset, "ground_truth": cm.rel(gt_path), "images": len(gt["images"]),
            "iou_for_operating_points": 0.5, "overall": overall, "per_class": rows}


def coco80_overall(results: list[dict]) -> dict:
    """pycocotools mAP over all 80 classes (to compare with the published DAMO-YOLO-T number)."""
    gt_path = cm.coco_gt("instances")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
        ev = COCOeval(gt, gt.loadRes(results), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {"AP50_95": float(ev.stats[0]), "AP50": float(ev.stats[1]), "AP75": float(ev.stats[2]),
            "AP_small": float(ev.stats[3]), "AP_medium": float(ev.stats[4]), "AP_large": float(ev.stats[5])}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("coco", "oi"), required=True)
    p.add_argument("--results", required=True, help="relative to <data root>/evaluation/")
    p.add_argument("--classes", nargs="*", default=None)
    p.add_argument("--thresholds", type=float, nargs="*", default=list(OPERATING_THRESHOLDS))
    p.add_argument("--coco80", action="store_true", help="also report pycocotools COCO-80 mAP")
    p.add_argument("--image-ids", default=None,
                   help="JSON list of the image ids the run covered (relative to <data root>/evaluation/)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res_path = cm.EVAL_DIR / a.results
    results = cm.load_json(res_path)
    only = cm.load_json(cm.EVAL_DIR / a.image_ids) if a.image_ids else None
    report = evaluate(a.dataset, results, a.classes, a.thresholds, only_images=only)
    report["image_ids"] = a.image_ids
    report["results"] = cm.rel(res_path)
    report["results_sha256"] = cm.sha256_file(res_path)
    if a.coco80 and a.dataset == "coco":
        report["coco80_pycocotools"] = coco80_overall(results)
    cm.write_json(a.out, report)
    o = report["overall"]
    print(f"{a.results}: mAP50={o['mAP50']:.4f} mAP50-95={o['mAP50_95']:.4f} "
          f"diff_vs_pycoco={o.get('max_abs_diff_ours_vs_pycocotools')}")
    for r in report["per_class"]:
        op = r["op@0.25"]
        ap50 = "-" if r["ap50"] is None else f"{r['ap50']:.3f}"
        print(f"  {r['class']:<14} n={r['n_truth']:<5} AP50={ap50} "
              f"P@.25={op['precision']} R@.25={op['recall']}")


if __name__ == "__main__":
    main()
