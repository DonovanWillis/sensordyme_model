# ruff: noqa: S603 -- fixed argv (this module); no untrusted input
"""Mac CPU latency and peak RSS of the production-equivalent DAMO-YOLO ONNX, per image.

    T=$SENSORDYME_DATA_ROOT/tools/cveval-venv/bin/python
    $T -m research.cv_eval.bench_latency --images 200 --threads 1 4 0 \
        --out research/cv_eval/results/damo_t_mac_cpu_latency.json

Images are decoded up front (decode time is not the detector's); each thread
setting gets a fresh session in a fresh process so peak RSS is per setting.
Timed: device preprocessing + ONNX forward + device legacy decode at the
device default conf 0.25 (the decode cost depends on conf: AP runs decode at
0.01 and are slower). The machine's load average is recorded with every
measurement: the Mac is shared, and a loaded machine inflates p95.

This is NOT Pi latency and NOT Hailo latency (the INT8 .hef measured 22 ms mean
on the Hailo-8L: core/model_registry.yaml).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from research.cv_eval import common as cm


def child(n_images: int, threads: int) -> dict:
    import cv2

    from research.cv_eval.detect_damo import ONNX_DEFAULT, DeviceEquivalentDamo, dataset_items

    items, _cat_map, _gt, _m = dataset_items("coco", n_images)
    frames = [cv2.imread(str(p)) for _i, p in items]
    model = DeviceEquivalentDamo(ONNX_DEFAULT, threads)
    rss_loaded = cm.peak_rss_mb()
    load_before = os.getloadavg()
    for bgr in frames[:10]:  # warm-up
        t, s, left, top = model.preprocess(bgr)
        model.decode(model.infer(t), "legacy", s, left, top, bgr.shape[1], bgr.shape[0], 0.25)
    infer, total = [], []
    for bgr in frames:
        t0 = time.perf_counter()
        t, s, left, top = model.preprocess(bgr)
        t1 = time.perf_counter()
        outs = model.infer(t)
        t2 = time.perf_counter()
        model.decode(outs, "legacy", s, left, top, bgr.shape[1], bgr.shape[0], 0.25)
        t3 = time.perf_counter()
        infer.append((t2 - t1) * 1e3)
        total.append((t3 - t0) * 1e3)
    return {"threads": threads or "ort-default", "images": len(frames), "inference_ms": cm.percentiles(infer),
            "total_ms": cm.percentiles(total), "peak_rss_mb_incl_decoded_frames": round(cm.peak_rss_mb(), 1),
            "rss_mb_after_model_load_incl_frames": round(rss_loaded, 1),
            "load_average_before": [round(x, 1) for x in load_before],
            "load_average_after": [round(x, 1) for x in os.getloadavg()]}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=int, default=200)
    p.add_argument("--threads", type=int, nargs="*", default=[1, 4, 0])
    p.add_argument("--out")
    p.add_argument("--child", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.child is not None:
        print(json.dumps(child(a.images, a.child)))
        return
    runs = []
    for t in a.threads:
        out = subprocess.run([sys.executable, "-m", "research.cv_eval.bench_latency", "--images", str(a.images),
                              "--child", str(t)], capture_output=True, text=True, check=True, cwd=str(cm.REPO))
        runs.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(runs[-1])
    import onnxruntime as ort

    from research.cv_eval.detect_damo import ONNX_DEFAULT

    cm.write_json(a.out, {"model": "damo_yolo_tinynasl20_t_coco80 float ONNX", "sha256": cm.sha256_file(ONNX_DEFAULT),
                          "runtime": f"onnxruntime {ort.__version__} CPUExecutionProvider", "machine": cm.machine(),
                          "dataset": "first N product-usable COCO val2017 images (by id)",
                          "timed": "device preprocess + forward + device legacy decode at conf 0.25",
                          "runs": runs, "not": "not Pi CPU, not Hailo-8L"})


if __name__ == "__main__":
    main()
