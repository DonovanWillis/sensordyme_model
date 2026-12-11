"""Cross-check AP with Roboflow ``supervision``'s MeanAveragePrecision (research venv only).

    T=$SENSORDYME_DATA_ROOT/tools/cveval-venv/bin/python
    $T -m research.cv_eval.sv_crosscheck --results damo-t-coco-val2017-commercial/results_reference.json \
        --out research/cv_eval/results/sv_crosscheck_damo_t_coco_reference.json

A third, independent AP implementation on the same predictions and ground
truth (crowd flags and annotation areas passed through ``Detections.data``), next
to pycocotools and research/cv_eval/metrics.py. supervision is a research and
debugging tool here: it never enters the Pi runtime (its install pulls
opencv/matplotlib/scipy and it is not in requirements-device.txt).
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from research.cv_eval import common as cm
from research.cv_eval import metrics as mt


def to_detections(rows: list[dict], *, is_gt: bool):
    import supervision as sv

    if not rows:
        return sv.Detections.empty()
    xywh = np.array([r["bbox"] for r in rows], dtype=np.float64)
    xyxy = np.concatenate([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]], axis=1)
    cls = np.array([r["category_id"] for r in rows], dtype=int)
    if is_gt:
        return sv.Detections(xyxy=xyxy, class_id=cls,
                             data={"iscrowd": np.array([r.get("iscrowd", 0) for r in rows], dtype=np.int64),
                                   "area": np.array([r["area"] for r in rows], dtype=np.float64)})
    return sv.Detections(xyxy=xyxy, class_id=cls, confidence=np.array([r["score"] for r in rows]))


def main(argv: list[str] | None = None) -> None:
    import supervision as sv
    from supervision.metrics import MeanAveragePrecision

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    gt_path = cm.coco_gt("instances")
    gt = cm.load_json(gt_path)
    id_of = {c["name"]: c["id"] for c in gt["categories"]}
    sd = {id_of[n] for n in cm.SD_CLASSES}
    res = [r for r in cm.load_json(cm.EVAL_DIR / a.results) if r["category_id"] in sd]
    g_by, d_by = defaultdict(list), defaultdict(list)
    for x in gt["annotations"]:
        if x["category_id"] in sd:
            g_by[x["image_id"]].append(x)
    for r in res:
        d_by[r["image_id"]].append(r)
    ids = sorted(im["id"] for im in gt["images"])
    metric = MeanAveragePrecision()
    metric.update([to_detections(d_by[i], is_gt=False) for i in ids], [to_detections(g_by[i], is_gt=True) for i in ids])
    out = metric.compute()
    ours = mt.evaluate_detections(gt, res, sorted(sd))
    sv_per_class = {int(c): [float(v) for v in ap] for c, ap in zip(out.matched_classes, out.ap_per_class, strict=True)}
    rows = []
    name_of = {v: k for k, v in id_of.items()}
    for c in sorted(sd):
        if ours[c].n_truth == 0 or c not in sv_per_class:
            continue
        rows.append({"class": name_of[c], "ours_ap50": ours[c].ap50, "sv_ap50": sv_per_class[c][0],
                     "ours_ap50_95": ours[c].ap50_95, "sv_ap50_95": float(np.mean(sv_per_class[c]))})
    report = {"results": a.results, "supervision": sv.__version__, "classes": len(rows),
              "sv_map50": float(out.map50), "sv_map50_95": float(out.map50_95),
              "ours_map50": mt.mean_defined(r["ours_ap50"] for r in rows),
              "ours_map50_95": mt.mean_defined(r["ours_ap50_95"] for r in rows),
              "max_abs_diff_ap50": max(abs(r["ours_ap50"] - r["sv_ap50"]) for r in rows),
              "max_abs_diff_ap50_95": max(abs(r["ours_ap50_95"] - r["sv_ap50_95"]) for r in rows),
              "per_class": rows}
    cm.write_json(a.out, report)
    print({k: v for k, v in report.items() if k != "per_class"})


if __name__ == "__main__":
    main()
