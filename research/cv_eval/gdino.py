"""Grounding DINO (open-vocabulary detector), run LOCALLY on the Mac: never a cloud API.

    G=$SENSORDYME_DATA_ROOT/tools/gdino-venv/bin/python      # torch + transformers; not the device venv
    $G -m research.cv_eval.gdino --dataset coco --run gdino-tiny-coco-val2017-commercial --device mps
    $G -m research.cv_eval.gdino --dataset oi-extra --run gdino-tiny-oi7-extra --device mps --limit 1000

Model: ``IDEA-Research/grounding-dino-tiny`` (HuggingFace transformers port of
GroundingDINO Swin-T OGC), weights downloaded once into
``<data root>/models/grounding-dino-tiny/<rev>/`` and loaded from there with the
Hub switched off (HF_HUB_OFFLINE=1) -- nothing leaves the machine at run time.

Scoring follows GroundingDINO's own COCO evaluation: a class's score for a
query is the mean of the sigmoid token scores over the class name's tokens
(the "positive map"), and the top-K (query, class) pairs of the image are the
detections. No NMS (DETR-style set prediction).

Writes ``<data root>/evaluation/<run>/{results.json, timing.json, run_record.json}``.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import numpy as np

from research.cv_eval import common as cm

MODEL_REV = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
MODEL_DIR = cm.DATA_ROOT / "models/grounding-dino-tiny" / MODEL_REV[:7]
TOP_K = 300
SCORE_FLOOR = 0.01
OI_EXTRA = ("extra:door", "extra:window", "extra:stairs")
WINDOW_EXTRA = 400  # window-verified images added beyond those verified for door or stairs


def prompt_and_spans(names: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """'person . chair . ' plus each name's character span in it."""
    text, spans = "", []
    for n in names:
        spans.append((len(text), len(text) + len(n)))
        text += n + " . "
    return text.strip(), spans


def positive_map(offsets: list[tuple[int, int]], spans: list[tuple[int, int]], width: int) -> np.ndarray:
    """(classes, width): 1/n over the tokens that fall inside each class's span."""
    pm = np.zeros((len(spans), width), dtype=np.float32)
    for c, (s, e) in enumerate(spans):
        toks = [t for t, (a, b) in enumerate(offsets) if b > a and a >= s and b <= e and t < width]
        if not toks:
            raise ValueError(f"class span {s}:{e} has no tokens")
        pm[c, toks] = 1.0 / len(toks)
    return pm


def topk_detections(prob: np.ndarray, boxes_cxcywh: np.ndarray, pos_map: np.ndarray, w: int, h: int,
                    k: int = TOP_K, floor: float = SCORE_FLOOR) -> list[tuple[int, float, list[float]]]:
    """prob (Q, tokens) sigmoid, boxes (Q, 4) normalised -> [(class index, score, xywh pixels)]."""
    scores = prob @ pos_map.T  # (Q, C)
    flat = scores.ravel()
    k = min(k, flat.size)
    idx = np.argpartition(-flat, k - 1)[:k]
    idx = idx[np.argsort(-flat[idx])]
    out = []
    for i in idx:
        s = float(flat[i])
        if s < floor:
            break
        q, c = divmod(int(i), scores.shape[1])
        cx, cy, bw, bh = boxes_cxcywh[q]
        x1, y1 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
        x2, y2 = min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)
        if x2 > x1 and y2 > y1:
            out.append((c, s, [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]))
    return out


def dataset_items(name: str, limit: int | None):
    """[(image_id, path)], [class name], [dataset category id], gt path, manifest path."""
    if name == "coco":
        gt_path = cm.coco_gt("instances")
        gt = cm.load_json(gt_path)
        id_of = {c["name"]: c["id"] for c in gt["categories"]}
        names = list(cm.SD_CLASSES)
        items = [(im["id"], cm.COCO_IMAGES / im["file_name"]) for im in sorted(gt["images"], key=lambda x: x["id"])]
        manifest = cm.COCO_MANIFEST
    elif name == "oi-extra":
        gt_path = cm.OI_INSTANCES
        gt = cm.load_json(gt_path)
        id_of = {c["name"]: c["id"] for c in gt["categories"]}
        names = list(OI_EXTRA)
        verified = cm.oi_verified_images(gt)
        # Every door- and stairs-verified image (the scarce classes), plus an even
        # spread of window-verified ones: window alone has ~2000 verified images.
        keep = set(verified[id_of["extra:door"]]) | set(verified[id_of["extra:stairs"]])
        win = sorted(set(verified[id_of["extra:window"]]) - keep)
        keep |= set(win[::max(1, len(win) // WINDOW_EXTRA)][:WINDOW_EXTRA])
        items = [(im["id"], cm.OI_IMAGES / im["file_name"]) for im in sorted(gt["images"], key=lambda x: x["id"])
                 if im["id"] in keep]
        manifest = cm.OI_MANIFEST
    else:
        raise SystemExit(f"unknown dataset {name!r}")
    if limit and limit < len(items):  # an even spread, not the first N (ids follow file order)
        step = len(items) / limit
        items = [items[int(i * step)] for i in range(limit)]
    return items, names, [id_of[n] for n in names], gt_path, manifest


def prompt_names(names: list[str]) -> list[str]:
    return [n.removeprefix("extra:") for n in names]


class GroundingDino:
    def __init__(self, model_dir: Path, device: str) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(str(model_dir))
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(str(model_dir)).to(device).eval()

    def sync(self) -> None:
        if self.device == "mps":
            self.torch.mps.synchronize()

    def __call__(self, image, text: str):
        """-> prob (Q, tokens) float32 numpy, boxes (Q, 4) cxcywh normalised, token offsets."""
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            out = self.model(**inputs)
        prob = out.logits[0].sigmoid().float().cpu().numpy()
        boxes = out.pred_boxes[0].float().cpu().numpy()
        return prob, boxes


def write_image_ids(dataset: str, run: str, limit: int | None = None) -> None:
    """Re-derive a finished run's image list (deterministic) for one that predates image_ids.json."""
    items = dataset_items(dataset, limit)[0]
    cm.write_json(cm.EVAL_DIR / run / "image_ids.json", [i for i, _p in items], indent=None)


def main(argv: list[str] | None = None) -> None:
    from PIL import Image

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("coco", "oi-extra"), required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    a = p.parse_args(argv)

    items, names, cat_ids, gt_path, manifest = dataset_items(a.dataset, a.limit)
    text, spans = prompt_and_spans(prompt_names(names))
    model = GroundingDino(a.model_dir, a.device)
    enc = model.processor.tokenizer(text, return_offsets_mapping=True)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    out_dir = cm.EVAL_DIR / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    results, t_total, t_model = [], [], []
    mps_peak = 0
    started = time.time()
    pm = None
    for n, (image_id, path) in enumerate(items):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        t0 = time.perf_counter()
        prob, boxes = model(image, text)
        model.sync()
        t1 = time.perf_counter()
        if pm is None:
            pm = positive_map(offsets, spans, prob.shape[1])
        for c, s, xywh in topk_detections(prob, boxes, pm, w, h):
            results.append({"image_id": image_id, "category_id": cat_ids[c], "score": round(s, 5), "bbox": xywh})
        t2 = time.perf_counter()
        if n >= a.warmup:
            t_model.append((t1 - t0) * 1e3)
            t_total.append((t2 - t0) * 1e3)
        if a.device == "mps":
            mps_peak = max(mps_peak, model.torch.mps.driver_allocated_memory())
            if n % 10 == 0:  # the caching allocator otherwise grows with every new image size
                model.torch.mps.empty_cache()
        if n % 100 == 0:
            print(f"{n}/{len(items)} {time.time() - started:.0f}s rss={cm.peak_rss_mb():.0f}MB "
                  f"mps={mps_peak / 2**20:.0f}MB", flush=True)
    cm.write_json(out_dir / "results.json", results, indent=None)
    cm.write_json(out_dir / "image_ids.json", [i for i, _p in items], indent=None)
    timing = {"what": "per image: processor (resize to 800 short side, max 1333) + forward + top-K; "
                      "image file decode excluded; after warm-up",
              "device": a.device, "model_forward_ms": cm.percentiles(t_model), "total_ms": cm.percentiles(t_total),
              "peak_rss_mb": round(cm.peak_rss_mb(), 1),
              "mps_driver_allocated_peak_mb": round(mps_peak / 2 ** 20, 1) if a.device == "mps" else None,
              "wall_s": round(time.time() - started, 1), "load_average_at_end": [round(x, 1) for x in os.getloadavg()],
              "caveat": "shared machine: other jobs ran concurrently"}
    cm.write_json(out_dir / "timing.json", timing)
    import torch
    import transformers

    weights = a.model_dir / "model.safetensors"
    cm.run_record(
        out_dir, run=a.run, kind="open_vocabulary_detector_inference",
        model={"id": "grounding-dino-tiny", "hub_repo": "IDEA-Research/grounding-dino-tiny", "revision": MODEL_REV,
               "artifact": cm.rel(weights), "sha256": cm.sha256_file(weights),
               "licence": "Apache-2.0 (model card + code); training data O365/GoldG/Cap4M -- see docs"},
        backend={"torch": torch.__version__, "transformers": transformers.__version__, "device": a.device,
                 "precision": "float32", "network": "offline (HF_HUB_OFFLINE=1)"},
        dataset=cm.manifest_ref(manifest), ground_truth=cm.rel(gt_path), images=len(items),
        prompt=text, classes=dict(zip(names, cat_ids, strict=True)),
        thresholds={"top_k_per_image": TOP_K, "score_floor": SCORE_FLOOR, "nms": "none"},
        timing=timing, granularity="image-level detection (not event-level)")
    print(f"done: {len(items)} images; {timing['total_ms']}")


if __name__ == "__main__":
    main()
