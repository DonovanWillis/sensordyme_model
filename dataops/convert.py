"""Format conversion: COCO json <-> YOLO txt, and filtering a COCO json to an image subset.

YOLO txt is ``class cx cy w h`` normalised to [0,1], one file per image, plus a
``classes.txt`` whose line order is the class index. Crowd boxes (``iscrowd``)
are dropped from YOLO output (YOLO has no ignore region) and counted.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Optional


def filter_coco(coco: dict, image_ids: Iterable[int], category_names: Optional[Iterable[str]] = None) -> dict:
    """A copy of ``coco`` restricted to the given images (and optionally categories)."""
    keep = set(image_ids)
    cats = coco["categories"]
    if category_names is not None:
        wanted = set(category_names)
        cats = [c for c in cats if c["name"] in wanted]
    cat_ids = {c["id"] for c in cats}
    return {
        **{k: v for k, v in coco.items() if k not in ("images", "annotations", "categories")},
        "images": [im for im in coco["images"] if im["id"] in keep],
        "annotations": [a for a in coco["annotations"] if a["image_id"] in keep and a["category_id"] in cat_ids],
        "categories": cats,
    }


def coco_to_yolo(coco: dict, out_dir: Path, *, class_names: Optional[list[str]] = None) -> dict:
    """Write YOLO label files for every image in ``coco``; returns counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = class_names or [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    index = {n: i for i, n in enumerate(names)}
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    by_image: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    stats: Counter = Counter()
    for im in coco["images"]:
        w, h = im["width"], im["height"]
        lines = []
        for a in by_image.get(im["id"], []):
            name = cat_name.get(a["category_id"])
            if name not in index:
                stats["skipped_class"] += 1
                continue
            if a.get("iscrowd"):
                stats["dropped_crowd"] += 1
                continue
            x, y, bw, bh = a["bbox"]
            if bw <= 0 or bh <= 0:
                stats["dropped_empty"] += 1
                continue
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            lines.append(f"{index[name]} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
            stats["boxes"] += 1
        stem = Path(im["file_name"]).stem
        (out_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        stats["images"] += 1
    (out_dir / "classes.txt").write_text("\n".join(names) + "\n")
    return dict(stats)


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def dump_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))
