"""FiftyOne curation: load a COCO-format dataset + model predictions, evaluate, surface mistakes.

Runs in the tools venv, NOT the project venv (FiftyOne + its MongoDB are heavy):

    export SENSORDYME_DATA_ROOT=~/SensorDyme-Data      # optional; this is the default
    T=$SENSORDYME_DATA_ROOT/tools/fiftyone-venv/bin/python
    PYTHONPATH=. $T -m dataops.fo_curate \
        --images raw/coco2017/2017/val2017 \
        --gt processed/coco2017/val/instances_val2017_commercial.json \
        --predictions evaluation/damo_t_coco_val50.json --run coco-val50-damo-t

Paths are relative to the data root. What it does, headless:
  1. builds a (non-persistent) FiftyOne dataset of the images that have predictions,
     ground truth restricted to the predicted categories (so other classes are not
     counted as misses);
  2. ``evaluate_detections`` (COCO protocol, IoU 0.5, mAP);
  3. tags and lists: false positives (confident: score >= --fp-conf), false negatives,
     low-confidence predictions (--low band), duplicate predictions (same class, IoU >= --dup-iou),
     and writes ``evaluation/fiftyone/<run>/{report.json, review.jsonl, labelstudio_tasks.json}``.
The review list is what goes to Label Studio (dataops/labelstudio_smoke.py shows the round trip).
``--app`` launches the FiftyOne App on localhost for a human (not needed for the pipeline).

Privacy: FIFTYONE_DO_NOT_TRACK is forced on (FiftyOne otherwise sends usage analytics),
and the database lives under tools/fiftyone-db in the data root.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Optional

os.environ["FIFTYONE_DO_NOT_TRACK"] = "true"

from dataops import paths

os.environ.setdefault("FIFTYONE_DATABASE_DIR", str(paths.sub("tools", "fiftyone-db")))


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw, ih = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)), max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def build(images: Path, gt: dict, preds: list[dict], name: str, image_ids: Optional[set] = None):
    """``image_ids``: every image the model was run on (from ``<predictions>.meta.json``), so an
    image with zero predictions still contributes its false negatives."""
    import fiftyone as fo  # pyright: ignore[reportMissingImports] - tools venv only

    cats = {c["id"]: c["name"] for c in gt["categories"]}
    pred_cats = {p["category_id"] for p in preds}
    by_img_gt: dict = {}
    for a in gt["annotations"]:
        if a["category_id"] in pred_cats:
            by_img_gt.setdefault(a["image_id"], []).append(a)
    by_img_pred: dict = {}
    for p in preds:
        by_img_pred.setdefault(p["image_id"], []).append(p)
    if fo.dataset_exists(name):
        fo.delete_dataset(name)
    ds = fo.Dataset(name)
    samples = []
    for im in gt["images"]:
        if im["id"] not in by_img_pred and im["id"] not in (image_ids or set()):
            continue
        w, h = im["width"], im["height"]

        def det(a, score=None, _w=w, _h=h):
            x, y, bw, bh = a["bbox"]
            kw = {"confidence": score} if score is not None else {"iscrowd": int(a.get("iscrowd", 0))}
            return fo.Detection(label=cats[a["category_id"]], bounding_box=[x / _w, y / _h, bw / _w, bh / _h], **kw)

        samples.append(fo.Sample(
            filepath=str(images / im["file_name"]), coco_id=im["id"],
            ground_truth=fo.Detections(detections=[det(a) for a in by_img_gt.get(im["id"], [])]),
            predictions=fo.Detections(detections=[det(p, p["score"]) for p in by_img_pred.get(im["id"], [])])))
    ds.add_samples(samples)
    return ds


def curate(ds, run: str, *, fp_conf: float, low: tuple[float, float], dup_iou: float) -> dict:
    from fiftyone import ViewField as F  # pyright: ignore[reportMissingImports] - tools venv only

    results = ds.evaluate_detections("predictions", gt_field="ground_truth", eval_key="eval", iou=0.5,
                                     compute_mAP=True, iscrowd="iscrowd")
    review = []
    counts: Counter = Counter()
    for s in ds.iter_samples(autosave=True):
        tags = set()
        rel = paths.relative(Path(s.filepath))
        preds = s.predictions.detections if s.predictions else []
        for d in preds:
            reason = None
            if d.eval == "fp" and d.confidence >= fp_conf:
                reason = "false_positive"
            elif low[0] <= d.confidence < low[1]:
                reason = "low_confidence"
            if reason:
                tags.add(reason)
                counts[reason] += 1
                review.append({"image": rel, "coco_id": s.coco_id, "reason": reason, "label": d.label,
                               "confidence": round(d.confidence, 3), "bbox_rel": d.bounding_box})
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                if preds[i].label == preds[j].label and _iou(preds[i].bounding_box,
                                                             preds[j].bounding_box) >= dup_iou:
                    tags.add("duplicate_detection")
                    counts["duplicate_detection"] += 1
                    review.append({"image": rel, "coco_id": s.coco_id, "reason": "duplicate_detection",
                                   "label": preds[i].label, "bbox_rel": [preds[i].bounding_box,
                                                                         preds[j].bounding_box]})
        for g in (s.ground_truth.detections if s.ground_truth else []):
            if g.eval == "fn" and not g.iscrowd:
                tags.add("false_negative")
                counts["false_negative"] += 1
                review.append({"image": rel, "coco_id": s.coco_id, "reason": "false_negative",
                               "label": g.label, "bbox_rel": g.bounding_box})
        s.tags = sorted(set(s.tags) | tags)
    fp_view = ds.filter_labels("predictions", (F("eval") == "fp") & (F("confidence") >= fp_conf))
    out = paths.sub("evaluation", "fiftyone", run)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "run": run, "samples": len(ds), "mAP@[.5:.95]": round(results.mAP(), 4),
        "per_class": {k: {m: round(v, 4) if isinstance(v, float) else v for m, v in d.items()}
                      for k, d in results.report().items()},
        "tp": ds.sum("eval_tp"), "fp": ds.sum("eval_fp"), "fn": ds.sum("eval_fn"),
        "confident_fp_samples": len(fp_view), "review_items": dict(counts),
        "sample_tags": ds.count_sample_tags(),
        "thresholds": {"fp_conf": fp_conf, "low": list(low), "dup_iou": dup_iou, "iou": 0.5},
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "review.jsonl").write_text("".join(json.dumps(r) + "\n" for r in review))
    tasks = {}
    for r in review:  # one Label Studio task per image; model output rides along as a prediction
        t = tasks.setdefault(r["image"], {"data": {"image": f"/data/local-files/?d={r['image']}",
                                                   "reasons": []}, "predictions": []})
        t["data"]["reasons"].append(r["reason"])
    (out / "labelstudio_tasks.json").write_text(json.dumps(list(tasks.values()), indent=1))
    return report


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--images", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--fp-conf", type=float, default=0.5)
    p.add_argument("--low", default="0.25,0.5")
    p.add_argument("--dup-iou", type=float, default=0.7)
    p.add_argument("--app", action="store_true", help="launch the FiftyOne App and block")
    args = p.parse_args(argv)
    root = paths.data_root()
    gt = json.loads((root / args.gt).read_text())
    preds = json.loads((root / args.predictions).read_text())
    meta = (root / args.predictions).with_suffix(".meta.json")
    ran_on = set(json.loads(meta.read_text())["image_ids"]) if meta.exists() else None
    ds = build(root / args.images, gt, preds, f"sd-{args.run}", ran_on)
    lo, hi = (float(x) for x in args.low.split(","))
    report = curate(ds, args.run, fp_conf=args.fp_conf, low=(lo, hi), dup_iou=args.dup_iou)
    print(json.dumps({k: report[k] for k in ("run", "samples", "mAP@[.5:.95]", "tp", "fp", "fn",
                                             "confident_fp_samples", "review_items")}, indent=1))
    if args.app:
        import fiftyone as fo  # pyright: ignore[reportMissingImports] - tools venv only

        fo.launch_app(ds, address="127.0.0.1").wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
