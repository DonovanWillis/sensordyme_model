# ruff: noqa: S603, S607 -- fixed argv (git, sysctl, this module); no untrusted input
"""Shared plumbing for research/cv_eval: data root, eval sets, run records, resources.

Nothing here touches ``raw/``: ground truth for an evaluation set is derived
from the raw COCO / processed Open Images annotations and written under
``<data root>/evaluation/gt/``. Paths in anything this package writes to the
repo are relative to the data root (``SENSORDYME_DATA_ROOT``, default
``~/SensorDyme-Data``), never absolute.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DATA_ROOT = Path(os.environ.get("SENSORDYME_DATA_ROOT", str(Path.home() / "SensorDyme-Data")))
EVAL_DIR = DATA_ROOT / "evaluation"
GT_DIR = EVAL_DIR / "gt"

COCO_IMAGES = DATA_ROOT / "raw/coco2017/2017/val2017"
COCO_INSTANCES = DATA_ROOT / "raw/coco2017/2017/annotations/instances_val2017.json"
COCO_KEYPOINTS = DATA_ROOT / "raw/coco2017/2017/annotations/person_keypoints_val2017.json"
COCO_MANIFEST = DATA_ROOT / "manifests/coco2017-val.json"
OI_MANIFEST = DATA_ROOT / "manifests/openimages-v7-sd-subset-v1.json"
OI_INSTANCES = DATA_ROOT / "processed/openimages-v7/sd-subset-v1/instances_coco.json"
OI_IMAGES = DATA_ROOT / "raw/openimages-v7/images"

#: The COCO-80 classes SensorDyme's rules, presets and docs name (the dataset
#: card's product_classes) plus laptop. "Overall" in every report = the mean
#: over these, not over COCO-80, unless a row says "coco80".
SD_CLASSES = ("person", "chair", "couch", "bed", "dining table", "bottle", "cup", "wine glass",
              "cell phone", "handbag", "backpack", "suitcase", "knife", "scissors", "dog", "cat",
              "tv", "laptop", "remote", "teddy bear", "toilet", "clock", "bowl", "car", "truck",
              "bus", "bicycle", "motorcycle")

#: Image subsets of COCO val2017 that may be used for product evaluation
#: (dataset card: commercial_safe + NoDerivs "measure on, never train on").
COCO_EVAL_SUBSETS = ("commercial_safe", "commercial_eval_only")


def rel(path: Path | str) -> str:
    """A path relative to the data root (for anything written into the repo)."""
    p = Path(path)
    try:
        return "$DATA/" + str(p.resolve().relative_to(DATA_ROOT.resolve()))
    except ValueError:
        try:
            return str(p.resolve().relative_to(REPO))
        except ValueError:
            return p.name


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path | str) -> Any:
    with open(path) as f:
        return json.load(f)


def write_json(path: Path | str, obj: Any, indent: Optional[int] = 1) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent))
    tmp.replace(p)


# ------------------------------------------------------------------ eval sets
def coco_eval_ids(subsets: tuple[str, ...] = COCO_EVAL_SUBSETS) -> list[int]:
    ids: set[int] = set()
    for s in subsets:
        path = DATA_ROOT / f"processed/coco2017/val/{s}_image_ids.txt"
        ids |= {int(x) for x in path.read_text().split()}
    return sorted(ids)


def coco_gt(kind: str = "instances", subsets: tuple[str, ...] = COCO_EVAL_SUBSETS) -> Path:
    """COCO val2017 ground truth restricted to the product-usable images (cached)."""
    out = GT_DIR / f"coco2017-val-{'+'.join(subsets)}.{kind}.json"
    if out.exists():
        return out
    src = load_json(COCO_INSTANCES if kind == "instances" else COCO_KEYPOINTS)
    ids = set(coco_eval_ids(subsets))
    src["images"] = [im for im in src["images"] if im["id"] in ids]
    src["annotations"] = [a for a in src["annotations"] if a["image_id"] in ids]
    src.setdefault("info", {})["sensordyme_subset"] = list(subsets)
    write_json(out, src, indent=None)
    return out


def oi_gt() -> Path:
    """Open Images subset GT plus, per class, the image ids where it is verified.

    The processed COCO json flags per image the categories that were NOT
    verified (``sd_unverified_categories``); Open Images is not exhaustively
    labelled, so a class is only scored on images where it was verified
    (present with boxes, or human-verified absent).
    """
    return OI_INSTANCES


def oi_verified_images(gt: dict) -> dict[int, list[int]]:
    cats = [c["id"] for c in gt["categories"]]
    out: dict[int, list[int]] = {c: [] for c in cats}
    for im in gt["images"]:
        unver = set(im.get("sd_unverified_categories", []))
        for c in cats:
            if c not in unver:
                out[c].append(im["id"])
    return out


# ------------------------------------------------------------ run bookkeeping
def git_revision() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def machine() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count()}
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                     check=False).stdout.strip()
        mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=False).stdout
        info["ram_gb"] = round(int(mem) / 2 ** 30, 1) if mem.strip() else None
    except OSError:
        pass
    return info


def manifest_ref(path: Path) -> dict:
    card = load_json(path)
    return {"name": card.get("name"), "version": card.get("version"), "card": rel(path),
            "files_list_sha256": card.get("files", {}).get("list_sha256")}


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if sys.platform == "darwin" else r / 1024  # bytes on macOS, KiB on Linux


def percentiles(xs: list[float]) -> dict:
    import numpy as np

    if not xs:
        return {"n": 0}
    a = np.asarray(xs)
    return {"n": len(xs), "mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}


def run_record(run_dir: Path, **fields: Any) -> dict:
    rec = {"schema": "sensordyme.cv_eval_run/1", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "code_revision": git_revision(), "machine": machine(), **fields}
    write_json(run_dir / "run_record.json", rec)
    return rec
