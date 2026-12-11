"""Run the production-equivalent DAMO-YOLO detector (float ONNX, Mac CPU) over an eval set.

    T=$SENSORDYME_DATA_ROOT/tools/cveval-venv/bin/python
    $T -m research.cv_eval.detect_damo --dataset coco --run damo-t-coco-val-commercial
    $T -m research.cv_eval.detect_damo --dataset oi   --run damo-t-oi7-sd-v1

What is "production-equivalent" here, and what it is not:
  * the ONNX is the Hailo Model Zoo's 2022-12-19 float export, the source the
    shipping ``damoyolo_tinynasL20_T.hef`` was compiled from; the graph is cut at
    the six head nodes the Model Zoo compiles, so the tensors are the ones the
    .hef returns;
  * preprocessing is the device's (core/accel.py HailoYOLO.predict): cv2 BGR,
    centred letterbox to 640x640, INTER_LINEAR, pad 114, then BGR->RGB uint8;
  * decoding is the device's own code: HailoYOLO._decode_raw, decoder "legacy"
    (shipped) and "reference" (the candidate fix, config accelerator.yolo_decoder);
  * it is NOT the INT8 .hef on a Hailo-8L: quantisation loss is not measured here.

Writes, under ``<data root>/evaluation/<run>/``: ``results_<decoder>.json`` (COCO
results format, category ids in the dataset's own category space),
``timing.json`` and ``run_record.json``.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from research.cv_eval import common as cm

ONNX_DEFAULT = cm.DATA_ROOT / "models/damo-yolo/2022-12-19/damoyolo_tinynasL20_T.onnx"
SIZE = 640
SCORE_FLOOR = 0.01  # AP is computed over everything above this; the device gate is 0.20-0.50
DECODERS = ("legacy", "reference")


def dataset_items(name: str, limit: int | None):
    """[(image_id, path)], {coco80 index: dataset category id}, gt path, manifest path."""
    from core.accel import COCO_NAMES

    if name == "coco":
        gt_path = cm.coco_gt("instances")
        gt = cm.load_json(gt_path)
        name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
        cat_map = {i: name_to_id[n] for i, n in COCO_NAMES.items()}
        items = [(im["id"], cm.COCO_IMAGES / im["file_name"]) for im in sorted(gt["images"], key=lambda x: x["id"])]
        manifest = cm.COCO_MANIFEST
    elif name == "oi":
        gt_path = cm.OI_INSTANCES
        gt = cm.load_json(gt_path)
        name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
        cat_map = {i: name_to_id[n] for i, n in COCO_NAMES.items() if n in name_to_id}
        items = [(im["id"], cm.OI_IMAGES / im["file_name"]) for im in sorted(gt["images"], key=lambda x: x["id"])]
        manifest = cm.OI_MANIFEST
    else:
        raise SystemExit(f"unknown dataset {name!r}")
    return items[:limit] if limit else items, cat_map, gt_path, manifest


class DeviceEquivalentDamo:
    def __init__(self, onnx_path: Path, threads: int = 0) -> None:
        import onnxruntime as ort

        from research.detector_bench.models import DamoYolo, _with_outputs

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        heads = _with_outputs(str(onnx_path), list(DamoYolo.HEAD_NODES))
        self.session = ort.InferenceSession(heads, opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.outputs = [o.name for o in self.session.get_outputs()]

    def preprocess(self, bgr: np.ndarray):
        import cv2

        from core.accel import letterbox_transform

        h, w = bgr.shape[:2]
        scale, left, top = letterbox_transform(w, h, SIZE, SIZE)
        new_w, new_h = round(w * scale), round(h * scale)
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w, pad_h = SIZE - new_w, SIZE - new_h
        lb = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT,
                                value=(114, 114, 114))
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        return rgb.transpose(2, 0, 1)[None].astype(np.float32), scale, left, top

    def infer(self, tensor: np.ndarray):
        return self.session.run(self.outputs, {self.input: tensor})

    @staticmethod
    def decode(outputs, decoder: str, scale: float, left: int, top: int, w: int, h: int, conf: float):
        """The device's HailoYOLO._decode_raw on these head tensors -> [(cls80, score, x1, y1, x2, y2)] pixels."""
        from core.accel import HailoYOLO
        from research.detector_bench.models import split_heads

        dev = HailoYOLO.__new__(HailoYOLO)
        dev._nms_iou = HailoYOLO._DEFAULT_NMS_IOU
        dev.decoder = decoder
        dev._extra_classes = {}
        raw, dev._scales = {}, []
        for box, cls, stride in split_heads(outputs, SIZE):
            raw[f"b{stride}"], raw[f"c{stride}"] = box[None], cls[None]
            dev._scales.append({"box": f"b{stride}", "cls": f"c{stride}", "grid": box.shape[0], "stride": stride})
        (result,) = dev._decode_raw(raw, scale, left, top, w, h, None, conf)
        return [(int(b.cls[0]), float(b.conf[0]), *map(float, b.xyxy[0])) for b in result.boxes]


def to_results(image_id: int, dets, cat_map: dict[int, int], max_dets: int = 100) -> list[dict]:
    out = []
    for c, s, x1, y1, x2, y2 in sorted(dets, key=lambda d: -d[1]):
        if c not in cat_map or x2 <= x1 or y2 <= y1:
            continue
        out.append({"image_id": image_id, "category_id": cat_map[c], "score": round(s, 5),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]})
    return out[:max_dets]


def main(argv: list[str] | None = None) -> None:
    import cv2

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("coco", "oi"), required=True)
    p.add_argument("--run", required=True, help="run name: output goes to <data root>/evaluation/<run>/")
    p.add_argument("--onnx", type=Path, default=ONNX_DEFAULT)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--threads", type=int, default=0, help="ORT intra-op threads (0 = ORT default)")
    p.add_argument("--warmup", type=int, default=10)
    a = p.parse_args(argv)

    items, cat_map, gt_path, manifest = dataset_items(a.dataset, a.limit)
    out_dir = cm.EVAL_DIR / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    model = DeviceEquivalentDamo(a.onnx, a.threads)
    results: dict[str, list[dict]] = {d: [] for d in DECODERS}
    t_pre, t_inf, t_post, t_total = [], [], [], []
    started = time.time()
    for n, (image_id, path) in enumerate(items):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"unreadable image {cm.rel(path)}")
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        tensor, scale, left, top = model.preprocess(bgr)
        t1 = time.perf_counter()
        outs = model.infer(tensor)
        t2 = time.perf_counter()
        dets = model.decode(outs, "legacy", scale, left, top, w, h, SCORE_FLOOR)
        t3 = time.perf_counter()
        results["legacy"].extend(to_results(image_id, dets, cat_map))
        results["reference"].extend(to_results(
            image_id, model.decode(outs, "reference", scale, left, top, w, h, SCORE_FLOOR), cat_map))
        if n >= a.warmup:
            t_pre.append((t1 - t0) * 1e3)
            t_inf.append((t2 - t1) * 1e3)
            t_post.append((t3 - t2) * 1e3)
            t_total.append((t3 - t0) * 1e3)
        if n % 500 == 0:
            print(f"{n}/{len(items)} {time.time() - started:.0f}s rss={cm.peak_rss_mb():.0f}MB", flush=True)
    for d, res in results.items():
        cm.write_json(out_dir / f"results_{d}.json", res, indent=None)
    timing = {"what": "per image, legacy decode, after warm-up; image decode (cv2.imread) excluded",
              "preprocess_ms": cm.percentiles(t_pre), "inference_ms": cm.percentiles(t_inf),
              "decode_ms": cm.percentiles(t_post), "total_ms": cm.percentiles(t_total),
              "peak_rss_mb": round(cm.peak_rss_mb(), 1), "wall_s": round(time.time() - started, 1),
              "load_average_at_end": [round(x, 1) for x in os.getloadavg()],
              "caveat": "shared machine: other jobs ran concurrently; use bench_latency.py for latency"}
    cm.write_json(out_dir / "timing.json", timing)
    import onnxruntime as ort

    cm.run_record(
        out_dir, run=a.run, kind="detector_inference",
        model={"id": "damo_yolo_tinynasl20_t_coco80", "artifact": cm.rel(a.onnx), "sha256": cm.sha256_file(a.onnx),
               "format": "onnx float32 (Hailo Model Zoo pretrained 2022-12-19), cut at the 6 compiled head nodes",
               "not": "not the INT8 .hef; not on a Hailo-8L"},
        backend={"runtime": f"onnxruntime {ort.__version__}", "provider": "CPUExecutionProvider",
                 "intra_op_threads": a.threads or "default"},
        dataset=cm.manifest_ref(manifest), ground_truth=cm.rel(gt_path), images=len(items),
        preprocessing="device: cv2 BGR, centred letterbox 640, INTER_LINEAR, pad 114, BGR->RGB",
        thresholds={"score_floor": SCORE_FLOOR, "nms_iou": 0.5, "max_dets_per_image": 100,
                    "device_default_conf": 0.25},
        decoders={d: f"results_{d}.json" for d in DECODERS}, timing=timing,
        granularity="image-level detection (not event-level)")
    print(f"done: {len(items)} images -> {cm.rel(out_dir)}; {timing['total_ms']}")


if __name__ == "__main__":
    main()
