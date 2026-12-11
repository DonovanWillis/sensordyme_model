"""Predictions in COCO results format from the shipping detector's float source (DAMO-YOLO-T ONNX, CPU).

    python -m dataops.predict_coco --dataset coco2017-val --limit 50 --out evaluation/damo_t_coco_val50.json

Reuses research/detector_bench (the same checkpoint, preprocessing and decoder the
detector bench measured; Apache-2.0, Hailo Model Zoo 2022-12-19). Only the
classes the bench decodes (person, cell phone) are emitted. Images are taken from
the dataset's commercial-safe subset, in id order, so the run is reproducible.
Output: ``[{"image_id", "category_id", "bbox": [x, y, w, h], "score"}]`` plus a
``.meta.json`` naming the model sha256 and the image ids.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from dataops import paths
from dataops.download import SpaceGuard, fetch, reserve_bytes

CKPT = "damoyolo_tinynasL20_T"
COCO_IDS = {"person": 1, "phone": 77}


def checkpoint() -> Path:
    import zipfile

    from research.detector_bench.bench import CHECKPOINTS

    meta = CHECKPOINTS[CKPT]
    d = paths.sub("models", "damo-yolo", "2022-12-19")
    archive = d / Path(meta["url"]).name
    fetch(meta["url"], archive, guard=SpaceGuard(paths.data_root(), reserve_bytes()), extract_factor=1.5)
    onnx = d / meta["member"]
    if not onnx.exists():
        with zipfile.ZipFile(archive) as z:
            member = next(n for n in z.namelist() if n.endswith(meta["member"]))
            onnx.write_bytes(z.read(member))
    return onnx


def run(dataset: str, limit: int, out: Path, conf: float = 0.05) -> dict:
    from PIL import Image

    from dataops.download import hash_file
    from research.detector_bench import models as dm

    if dataset != "coco2017-val":
        raise SystemExit("only coco2017-val is wired here; Open Images uses research/detector_bench/oid_eval.py")
    ids = [int(x) for x in (paths.processed("coco2017", "val") / "commercial_safe_image_ids.txt").read_text().split()]
    ids = sorted(ids)[:limit]
    onnx = checkpoint()
    model = dm.DamoYolo(str(onnx), "cpu", variant="offset0_multilabel")
    results = []
    img_dir = paths.raw("coco2017", "2017") / "val2017"
    for image_id in ids:
        with Image.open(img_dir / f"{image_id:012d}.jpg") as src:
            im = src.convert("RGB")
            w, h = im.size
            dets = model(im, conf=conf)
        for label, score, x1, y1, x2, y2 in dets:
            results.append({"image_id": image_id, "category_id": COCO_IDS[label],
                            "bbox": [round(x1 * w, 2), round(y1 * h, 2), round((x2 - x1) * w, 2),
                                     round((y2 - y1) * h, 2)], "score": round(score, 4)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results))
    meta = {"model": CKPT, "model_sha256": hash_file(onnx), "variant": "offset0_multilabel", "conf_floor": conf,
            "dataset": dataset, "subset": "commercial_safe", "image_ids": ids, "detections": len(results)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    return {k: v for k, v in meta.items() if k != "image_ids"} | {"images": len(ids)}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", default="coco2017-val")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--out", default="evaluation/damo_t_coco_val50.json", help="relative to the data root")
    args = p.parse_args(argv)
    print(json.dumps(run(args.dataset, args.limit, paths.data_root() / args.out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
