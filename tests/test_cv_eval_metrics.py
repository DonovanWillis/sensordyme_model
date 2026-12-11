"""research/cv_eval/metrics.py: COCO-protocol AP, operating points and OKS.

Hand-computed cases always run; the randomised comparison against pycocotools
runs wherever pycocotools is installed (the research venv, see
research/cv_eval/README.md) and is skipped in the device venv.
"""

from __future__ import annotations

import contextlib
import io
import math
import random

import numpy as np
import pytest

from research.cv_eval import metrics as mt


def _gt(boxes, crowd=None, image_id=1, cat=1):
    crowd = crowd or [0] * len(boxes)
    anns = [{"id": n + 1, "image_id": image_id, "category_id": cat, "bbox": list(b), "area": b[2] * b[3],
             "iscrowd": c} for n, (b, c) in enumerate(zip(boxes, crowd, strict=True))]
    return {"images": [{"id": image_id, "width": 100, "height": 100}], "annotations": anns,
            "categories": [{"id": cat, "name": "thing"}]}


def _det(box, score, image_id=1, cat=1):
    return {"image_id": image_id, "category_id": cat, "bbox": list(box), "score": score}


def test_iou_plain_and_crowd():
    iou = mt.box_iou(np.array([[0, 0, 10, 10]]), np.array([[5, 0, 10, 10], [0, 0, 100, 100]]), [False, True])
    assert iou[0, 0] == pytest.approx(50 / 150)
    assert iou[0, 1] == pytest.approx(1.0)  # crowd: intersection / detection area


def test_perfect_detection_is_ap_one():
    gt = _gt([(10, 10, 20, 20), (50, 50, 30, 30)])
    res = [_det((10, 10, 20, 20), 0.9), _det((50, 50, 30, 30), 0.8)]
    e = mt.evaluate_detections(gt, res, [1])[1]
    assert e.ap50 == pytest.approx(1.0) and e.ap50_95 == pytest.approx(1.0)


def test_false_positive_ranked_first_halves_ap():
    gt = _gt([(10, 10, 20, 20)])
    res = [_det((60, 60, 20, 20), 0.9), _det((10, 10, 20, 20), 0.8)]
    e = mt.evaluate_detections(gt, res, [1])[1]
    assert e.ap50 == pytest.approx(0.5)


def test_true_positive_ranked_first_keeps_ap_one():
    gt = _gt([(10, 10, 20, 20)])
    res = [_det((10, 10, 20, 20), 0.9), _det((60, 60, 20, 20), 0.8)]
    assert mt.evaluate_detections(gt, res, [1])[1].ap50 == pytest.approx(1.0)


def test_iou_threshold_separates_ap50_from_ap75():
    gt = _gt([(0, 0, 100, 100)])
    res = [_det((0, 0, 100, 67), 0.9)]  # IoU 0.67
    e = mt.evaluate_detections(gt, res, [1])[1]
    assert e.ap[0] == pytest.approx(1.0)
    assert e.ap[5] == 0.0  # 0.75
    assert e.ap50_95 == pytest.approx(0.4)  # hits at 0.50, 0.55, 0.60, 0.65


def test_crowd_absorbs_detections_and_is_never_a_miss():
    gt = _gt([(10, 10, 20, 20), (0, 50, 100, 50)], crowd=[0, 1])
    res = [_det((10, 10, 20, 20), 0.5), _det((5, 55, 10, 10), 0.9), _det((40, 60, 10, 10), 0.95)]
    e = mt.evaluate_detections(gt, res, [1])[1]
    assert e.n_truth == 1 and e.ap50 == pytest.approx(1.0)
    op = mt.operating_point(gt, res, 1, 0.25)
    assert (op.tp, op.fp, op.fn) == (1, 0, 0)


def test_duplicate_detection_is_a_false_positive():
    gt = _gt([(10, 10, 20, 20)])
    res = [_det((10, 10, 20, 20), 0.9), _det((11, 10, 20, 20), 0.8)]
    op = mt.operating_point(gt, res, 1, 0.5)
    assert (op.tp, op.fp, op.fn) == (1, 1, 0)
    assert op.precision == 0.5 and op.recall == 1.0


def test_operating_point_threshold_and_verifier_filter():
    gt = _gt([(10, 10, 20, 20), (60, 60, 20, 20)])
    res = [_det((10, 10, 20, 20), 0.9), _det((60, 60, 20, 20), 0.2), _det((0, 70, 10, 10), 0.3)]
    op = mt.operating_point(gt, res, 1, 0.25)
    assert (op.tp, op.fp, op.fn) == (1, 1, 1)
    kept = mt.operating_point(gt, res, 1, 0.25, keep=lambda r: r["score"] > 0.5)
    assert (kept.tp, kept.fp, kept.fn) == (1, 0, 1)


def test_max_dets_truncates_low_scores():
    gt = _gt([(10, 10, 20, 20)])
    res = [_det((60, 60, 5, 5), 0.9 - i * 0.01) for i in range(3)] + [_det((10, 10, 20, 20), 0.1)]
    assert mt.evaluate_detections(gt, res, [1], max_dets=3)[1].ap50 == 0.0
    assert mt.evaluate_detections(gt, res, [1], max_dets=4)[1].ap50 == pytest.approx(0.25)


def test_class_without_truth_has_undefined_ap():
    gt = _gt([(10, 10, 20, 20)])
    e = mt.evaluate_detections(gt, [_det((0, 0, 5, 5), 0.9, cat=2)], [2])[2]
    assert e.ap50 is None and e.ap50_95 is None


def test_per_class_image_restriction_ignores_unverified_images():
    gt = _gt([(10, 10, 20, 20)])
    gt["images"].append({"id": 2, "width": 100, "height": 100})
    res = [_det((10, 10, 20, 20), 0.5), _det((10, 10, 20, 20), 0.9, image_id=2)]
    assert mt.evaluate_detections(gt, res, [1])[1].ap50 == pytest.approx(0.5)
    assert mt.evaluate_detections(gt, res, [1], image_ids_per_class={1: [1]})[1].ap50 == pytest.approx(1.0)


# ------------------------------------------------------------------ keypoints
def _kp_gt(kps, area=1000.0, image_id=1, num=None):
    flat = [v for k in kps for v in k]
    return {"id": image_id, "image_id": image_id, "category_id": 1, "keypoints": flat, "area": area,
            "bbox": [0, 0, 50, 50], "iscrowd": 0, "num_keypoints": num if num is not None else
            sum(k[2] > 0 for k in kps)}


def test_oks_identical_is_one_and_matches_formula():
    kps = [(10.0 + i, 20.0 + i, 2) for i in range(17)]
    gt = _kp_gt(kps)
    same = np.array([[v for k in kps for v in (k[0], k[1], 1.0)]])
    assert mt.oks(same, np.array([gt["keypoints"]]), [gt["area"]], np.array([gt["bbox"]]))[0, 0] == pytest.approx(1)
    shifted = same.copy()
    shifted[0, 0::3] += 3.0  # every keypoint 3 px right
    want = np.mean(np.exp(-9.0 / (2 * gt["area"] * (2 * mt.COCO_KPT_SIGMAS) ** 2)))
    got = mt.oks(shifted, np.array([gt["keypoints"]]), [gt["area"]], np.array([gt["bbox"]]))[0, 0]
    assert got == pytest.approx(want)


def test_oks_uses_only_labelled_keypoints():
    kps = [(10.0, 10.0, 2)] + [(0.0, 0.0, 0)] * 16
    gt = _kp_gt(kps)
    pred = np.array([[10.0, 10.0, 1.0] + [99.0, 99.0, 1.0] * 16])
    assert mt.oks(pred, np.array([gt["keypoints"]]), [gt["area"]], np.array([gt["bbox"]]))[0, 0] == pytest.approx(1)


def test_keypoint_eval_ignores_truth_without_keypoints():
    gt = {"images": [{"id": 1}], "categories": [{"id": 1, "name": "person"}],
          "annotations": [_kp_gt([(10.0, 10.0, 2)] * 17), {**_kp_gt([(0.0, 0.0, 0)] * 17, num=0), "id": 2}]}
    res = [{"image_id": 1, "category_id": 1, "keypoints": [10.0, 10.0, 1.0] * 17, "score": 0.9}]
    r = mt.evaluate_keypoints(gt, res)
    assert r["n_truth"] == 1 and r["AP"] == pytest.approx(1.0) and r["AR"] == pytest.approx(1.0)


def test_keypoint_hits():
    truth = [10.0, 10.0, 2] + [0.0, 0.0, 0] + [30.0, 30.0, 1] + [0.0, 0.0, 0] * 14
    pred = [10.0, 10.0, 1] + [5.0, 5.0, 1] + [80.0, 80.0, 1] + [0.0, 0.0, 0] * 14
    hits = mt.keypoint_hits(pred, truth, area=1000.0)
    assert hits[0] is True and hits[1] is None and hits[2] is False


# ---------------------------------------------------- against the reference
def _random_case(seed: int):
    rng = random.Random(seed)
    images, anns, res = [], [], []
    for i in range(1, 41):
        images.append({"id": i, "width": 200, "height": 200})
        for c in (1, 2):
            for _ in range(rng.randint(0, 4)):
                x, y, w, h = rng.uniform(0, 150), rng.uniform(0, 150), rng.uniform(5, 50), rng.uniform(5, 50)
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "bbox": [x, y, w, h],
                             "area": w * h, "iscrowd": int(rng.random() < 0.08)})
                for _ in range(rng.randint(0, 2)):  # jittered hits, some duplicates
                    j = rng.uniform(-8, 8)
                    res.append({"image_id": i, "category_id": c, "bbox": [x + j, y - j, w * rng.uniform(.7, 1.3),
                                                                         h * rng.uniform(.7, 1.3)],
                                "score": round(rng.random(), 4)})
            for _ in range(rng.randint(0, 3)):  # pure false positives
                res.append({"image_id": i, "category_id": c, "bbox": [rng.uniform(0, 150), rng.uniform(0, 150),
                                                                     rng.uniform(5, 40), rng.uniform(5, 40)],
                            "score": round(rng.random(), 4)})
    return {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}, res


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_pycocotools_on_random_data(seed, tmp_path):
    pytest.importorskip("pycocotools")
    from research.cv_eval.evaluate import pycoco_per_class

    gt, res = _random_case(seed)
    path = tmp_path / "gt.json"
    import json

    path.write_text(json.dumps(gt))
    ref = pycoco_per_class(path, res, [2, 1])  # unsorted on purpose: COCOeval sorts catIds
    ours = mt.evaluate_detections(gt, res, [1, 2])
    for c in (1, 2):
        assert ours[c].ap50 == pytest.approx(ref[c]["ap50"], abs=1e-9)
        assert ours[c].ap50_95 == pytest.approx(ref[c]["ap50_95"], abs=1e-9)
        assert ours[c].recall[0] == pytest.approx(ref[c]["recall"], abs=1e-9)


def test_keypoint_ap_matches_pycocotools(tmp_path):
    pytest.importorskip("pycocotools")
    import json

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = random.Random(7)
    images, anns, res = [], [], []
    for i in range(1, 31):
        images.append({"id": i, "width": 300, "height": 300})
        for _ in range(rng.randint(0, 3)):
            x, y = rng.uniform(0, 200), rng.uniform(0, 200)
            kps = []
            for _k in range(17):
                v = rng.choice([0, 1, 2, 2])
                kps += [x + rng.uniform(0, 80), y + rng.uniform(0, 80), v] if v else [0, 0, 0]
            area = rng.uniform(800, 6000)
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1, "keypoints": kps, "area": area,
                         "bbox": [x, y, 80, 80], "iscrowd": 0, "num_keypoints": sum(v > 0 for v in kps[2::3])})
            if rng.random() < 0.8:
                pk = [kps[n] + (rng.gauss(0, 4) if n % 3 < 2 else 0) for n in range(51)]
                for n in range(2, 51, 3):
                    pk[n] = 1.0
                res.append({"image_id": i, "category_id": 1, "keypoints": pk, "score": rng.random()})
        if rng.random() < 0.3:
            res.append({"image_id": i, "category_id": 1, "score": rng.random(),
                        "keypoints": [v for _ in range(17) for v in (rng.uniform(0, 300), rng.uniform(0, 300), 1)]})
    gt = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}
    path = tmp_path / "kp.json"
    path.write_text(json.dumps(gt))
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(path))
        ev = COCOeval(coco, coco.loadRes(res), "keypoints")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    ours = mt.evaluate_keypoints(gt, res)
    # stats: 0 AP, 1 AP50, 2 AP75, 5 AR, 6 AR50
    assert ours["AP"] == pytest.approx(ev.stats[0], abs=1e-9)
    assert ours["AP50"] == pytest.approx(ev.stats[1], abs=1e-9)
    assert ours["AP75"] == pytest.approx(ev.stats[2], abs=1e-9)
    assert ours["AR"] == pytest.approx(ev.stats[5], abs=1e-9)
    assert not math.isnan(ours["AR50"])
