"""MediaPipe Pose (the device's pose model) on COCO val2017 person keypoints.

    P=.venv/bin/python                                   # the device venv: mediapipe 0.10.18
    $P -m research.cv_eval.pose_mediapipe run --run mediapipe-pose-coco-val2017-single
    T=$SENSORDYME_DATA_ROOT/tools/cveval-venv/bin/python # adds the pycocotools cross-check
    $T -m research.cv_eval.pose_mediapipe score --run mediapipe-pose-coco-val2017-single \
        --out research/cv_eval/results/mediapipe_pose_coco.json

Evaluation set: product-usable COCO val2017 images (commercial_safe +
commercial_eval_only) with exactly ONE person annotation, not a crowd, with at
least one labelled keypoint. MediaPipe Pose is a single-person model, so
multi-person images would measure the wrong thing.

Configuration as on the device (modules/fall_detection.py): legacy solutions
API, model_complexity 1 (default), min_detection_confidence 0.5; static_image_mode
True because these are independent photos, not a video stream (the device runs
tracking mode on video). Two input modes:
  full  the whole image (what the device sees: the camera frame)
  crop  the person's ground-truth box enlarged 1.25x -- an upper bound for a
        two-stage "person detector then pose" pipeline; it uses GT localisation.

MediaPipe's 33 landmarks map to COCO-17 by name (nose, eyes, ears, shoulders,
elbows, wrists, hips, knees, ankles). MediaPipe's eye landmarks are the eye
centres, and its hips sit nearer the pelvis than COCO's hip annotation; any
systematic offset shows up in the per-keypoint median error.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from research.cv_eval import common as cm
from research.cv_eval import metrics as mt

#: COCO-17 keypoint -> MediaPipe Pose landmark index.
MP_TO_COCO = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
CROP_SCALE = 1.25
FALL_KEYPOINTS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee",
                  "left_ankle", "right_ankle")


def eval_set() -> tuple[dict, list[dict]]:
    """(keypoint GT restricted to the product-usable images, [single-person annotation])."""
    gt = cm.load_json(cm.coco_gt("person_keypoints"))
    by_img: dict[int, list] = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    picked = [anns[0] for _i, anns in sorted(by_img.items())
              if len(anns) == 1 and not anns[0]["iscrowd"] and anns[0]["num_keypoints"] > 0]
    return gt, picked


def landmarks_to_coco(landmarks, w: int, h: int, x0: float = 0.0, y0: float = 0.0,
                      sx: float = 1.0, sy: float = 1.0) -> tuple[list[float], list[float]]:
    """MediaPipe normalised landmarks (of a w x h input) -> COCO-17 [x, y, 1]*17 in image pixels, visibilities."""
    kps, vis = [], []
    for i in MP_TO_COCO:
        lm = landmarks[i]
        kps += [x0 + lm.x * w * sx, y0 + lm.y * h * sy, 1.0]
        vis.append(float(lm.visibility))
    return kps, vis


def crop_box(bbox, w: int, h: int, scale: float = CROP_SCALE) -> tuple[int, int, int, int]:
    x, y, bw, bh = bbox
    cx, cy = x + bw / 2, y + bh / 2
    side_w, side_h = bw * scale, bh * scale
    x1, y1 = max(0, int(cx - side_w / 2)), max(0, int(cy - side_h / 2))
    x2, y2 = min(w, int(np.ceil(cx + side_w / 2))), min(h, int(np.ceil(cy + side_h / 2)))
    return x1, y1, x2, y2


def run(a) -> None:
    import cv2
    import mediapipe as mp

    gt, picked = eval_set()
    if a.limit:
        picked = picked[:a.limit]
    files = {im["id"]: im["file_name"] for im in gt["images"]}
    out_dir = cm.EVAL_DIR / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    preds: dict[str, list] = {"full": [], "crop": []}
    lat: dict[str, list] = {"full": [], "crop": []}
    no_pose = {"full": 0, "crop": 0}
    pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.5)
    started = time.time()
    for n, ann in enumerate(picked):
        bgr = cv2.imread(str(cm.COCO_IMAGES / files[ann["image_id"]]))
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for mode in ("full", "crop"):
            if mode == "full":
                img, x0, y0 = rgb, 0, 0
            else:
                x1, y1, x2, y2 = crop_box(ann["bbox"], w, h)
                img, x0, y0 = np.ascontiguousarray(rgb[y1:y2, x1:x2]), x1, y1
            t0 = time.perf_counter()
            res = pose.process(img)
            lat[mode].append((time.perf_counter() - t0) * 1e3)
            if res.pose_landmarks is None:
                no_pose[mode] += 1
                continue
            kps, vis = landmarks_to_coco(res.pose_landmarks.landmark, img.shape[1], img.shape[0], x0, y0)
            preds[mode].append({"image_id": ann["image_id"], "category_id": 1, "keypoints": [round(v, 2) for v in kps],
                                "score": round(float(np.mean(vis)), 5), "visibility": [round(v, 4) for v in vis]})
        if n % 100 == 0:
            print(f"{n}/{len(picked)} {time.time() - started:.0f}s", flush=True)
    for mode, res in preds.items():
        cm.write_json(out_dir / f"results_{mode}.json", res, indent=None)
    timing = {mode: {"process_ms": cm.percentiles(v[2:])} for mode, v in lat.items()}
    timing["peak_rss_mb"] = round(cm.peak_rss_mb(), 1)
    timing["load_average_at_end"] = [round(x, 1) for x in __import__("os").getloadavg()]
    cm.write_json(out_dir / "timing.json", timing)
    cm.run_record(
        out_dir, run=a.run, kind="pose_inference",
        model={"id": "mediapipe_pose", "package": f"mediapipe {mp.__version__}",
               "graph": "solutions.pose, model_complexity=1 (pose_landmark_full), bundled in the wheel"},
        backend={"device": "Mac CPU (TFLite XNNPACK)"},
        dataset=cm.manifest_ref(cm.COCO_MANIFEST), ground_truth=cm.rel(cm.coco_gt("person_keypoints")),
        images=len(picked), no_pose_returned=no_pose,
        selection="product-usable images with exactly one person annotation (non-crowd, >=1 labelled keypoint)",
        thresholds={"min_detection_confidence": 0.5, "static_image_mode": True, "crop_scale": CROP_SCALE},
        score="mean MediaPipe visibility of the 17 mapped landmarks", timing=timing,
        granularity="image-level keypoints (not fall events)")
    print("done", no_pose, timing)


def score(a) -> None:
    gt, picked = eval_set()
    run_dir = cm.EVAL_DIR / a.run
    picked_ids = {p["image_id"] for p in cm.load_json(run_dir / "results_full.json")} | \
        {p["image_id"] for p in cm.load_json(run_dir / "results_crop.json")}
    rec = cm.load_json(run_dir / "run_record.json")
    picked = picked[:rec["images"]]
    ids = [p["image_id"] for p in picked]
    gt_sub = {**gt, "images": [im for im in gt["images"] if im["id"] in set(ids)],
              "annotations": list(picked)}
    report: dict = {"run": a.run, "images": len(ids), "selection": rec["selection"],
                    "images_with_any_prediction": len(picked_ids), "no_pose_returned": rec["no_pose_returned"],
                    "timing": rec["timing"], "modes": {}}
    by_id = {p["image_id"]: p for p in picked}
    for mode in ("full", "crop"):
        res = cm.load_json(run_dir / f"results_{mode}.json")
        oks_eval = mt.evaluate_keypoints(gt_sub, res)
        entry = {"ours": oks_eval}
        try:
            import contextlib
            import io

            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval

            tmp = run_dir / "gt_single.json"
            cm.write_json(tmp, gt_sub, indent=None)
            with contextlib.redirect_stdout(io.StringIO()):
                coco = COCO(str(tmp))
                ev = COCOeval(coco, coco.loadRes([{k: v for k, v in r.items() if k != "visibility"} for r in res]),
                              "keypoints")
                ev.params.imgIds = ids
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            entry["pycocotools"] = dict(zip(["AP", "AP50", "AP75", "AP_medium", "AP_large", "AR", "AR50", "AR75",
                                             "AR_medium", "AR_large"], map(float, ev.stats), strict=True))
        except ImportError:
            entry["pycocotools"] = None
        # per keypoint: located (OKS term >= 0.5), and located AND visibility >= 0.5
        hits = {k: [0, 0, 0] for k in mt.COCO_KPT_NAMES}  # labelled, located, located&visible
        errs: dict[str, list] = {k: [] for k in mt.COCO_KPT_NAMES}
        offs: dict[str, list] = {k: [] for k in mt.COCO_KPT_NAMES}  # signed (dx, dy) / sqrt(area)
        pred_by_id = {r["image_id"]: r for r in res}
        for i in ids:
            g = by_id[i]
            r = pred_by_id.get(i)
            h = mt.keypoint_hits(r["keypoints"], g["keypoints"], g["area"]) if r else [None if v <= 0 else False
                                                                                        for v in g["keypoints"][2::3]]
            for k, name in enumerate(mt.COCO_KPT_NAMES):
                if h[k] is None:
                    continue
                hits[name][0] += 1
                hits[name][1] += int(h[k])
                hits[name][2] += int(h[k] and r is not None and r["visibility"][k] >= 0.5)
                if r is not None:
                    d = np.hypot(r["keypoints"][3 * k] - g["keypoints"][3 * k],
                                 r["keypoints"][3 * k + 1] - g["keypoints"][3 * k + 1])
                    norm = np.sqrt(max(g["area"], 1.0))
                    errs[name].append(d / norm)
                    offs[name].append(((r["keypoints"][3 * k] - g["keypoints"][3 * k]) / norm,
                                       (r["keypoints"][3 * k + 1] - g["keypoints"][3 * k + 1]) / norm))
        entry["per_keypoint"] = {
            k: {"labelled": v[0], "located_rate": round(v[1] / v[0], 4) if v[0] else None,
                "located_and_visible_rate": round(v[2] / v[0], 4) if v[0] else None,
                "median_error_over_sqrt_area": round(float(np.median(errs[k])), 4) if errs[k] else None,
                "median_signed_dy_over_sqrt_area": round(float(np.median([o[1] for o in offs[k]])), 4)
                if offs[k] else None,
                "located_rate_when_a_pose_was_returned": round(
                    sum(e <= np.sqrt(-2 * np.log(0.5)) * 2 * s for e in errs[k]) / len(errs[k]), 4)
                if errs[k] else None}
            for k, v, s in ((k, v, mt.COCO_KPT_SIGMAS[n]) for n, (k, v) in enumerate(hits.items()))}
        full_body = [i for i in ids if by_id[i]["num_keypoints"] >= 10]
        entry["full_body_subset"] = {"images": len(full_body), "rule": ">= 10 labelled keypoints",
                                     **{k: v for k, v in mt.evaluate_keypoints(gt_sub, res, image_ids=full_body).items()
                                        if k != "per_threshold_ap"}}
        fall = [hits[k] for k in FALL_KEYPOINTS]
        entry["fall_keypoints_located_rate"] = round(sum(f[1] for f in fall) / max(1, sum(f[0] for f in fall)), 4)
        report["modes"][mode] = entry
    cm.write_json(a.out, report)
    for mode, e in report["modes"].items():
        print(mode, {k: round(v, 4) if isinstance(v, float) else v for k, v in e["ours"].items()
                     if k != "per_threshold_ap"}, "pycoco AP", e["pycocotools"] and round(e["pycocotools"]["AP"], 4))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", required=True)
    r.add_argument("--limit", type=int, default=None)
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    main()
