"""Build split records for an acquired dataset version and freeze its holdout.

    python -m dataops.freeze coco2017-val --fraction 0.2
    python -m dataops.freeze openimages-v7-sd-subset-v1 --fraction 0.2

Records (``manifests/<name-version>.records.jsonl`` in the data root) carry the
leakage keys ``dataops.splits`` groups on: the file sha256, a 64-bit dHash for
near-duplicates, and, for Open Images, the Flickr author as ``subject`` (one
photographer's shots are often one event/scene). COCO ships no author, so only
content links apply. The holdout lock (hashes only) is committed to
``dataops/holdouts/`` and copied to ``testing/``.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
from typing import Optional

from dataops import manifest, paths, splits


def dhash(path, size: int = 8) -> str:
    from PIL import Image

    with Image.open(path) as im:
        small = im.convert("L").resize((size + 1, size))
        px = small.tobytes()  # mode L: one byte per pixel, row-major
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (px[r * (size + 1) + c + 1] > px[r * (size + 1) + c])
    return f"{bits:016x}"


def records(name_version: str) -> list[dict]:
    card = manifest.load(name_version)
    entries = [e for e in manifest.load_entries(card) if e["path"].endswith(".jpg")]
    root = paths.data_root()

    def one(e: dict) -> dict:
        rec = {"id": e["path"].rsplit("/", 1)[-1].removesuffix(".jpg"), "sha256": e["sha256"],
               "dhash": dhash(root / e["path"])}
        if e.get("author_profile") or e.get("author"):
            rec["subject"] = "author:" + hashlib.sha256((e.get("author_profile") or e["author"]).encode()).hexdigest()[:16]
        return rec

    with cf.ThreadPoolExecutor(8) as pool:
        out = list(pool.map(one, entries))
    path = paths.manifests() / f"{name_version}.records.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("name_version")
    p.add_argument("--fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    recs = records(args.name_version)
    members = splits.select_holdout(recs, args.fraction, args.seed)
    lock = splits.freeze_holdout(args.name_version, members, seed=args.seed, fraction=args.fraction,
                                 data_copy=paths.sub("testing"))
    assignment = splits.assign(recs, {"train": 0.8, "val": 0.2}, seed=args.seed, lock=lock)
    problems = splits.check(recs, assignment, lock=lock)
    g = splits.groups(recs)
    print(json.dumps({"records": len(recs), "groups": len(set(g.values())), "holdout": lock["count"],
                      "digest": lock["digest"], "leak_check": problems or "OK",
                      "split_sizes": {s: sum(1 for v in assignment.values() if v == s) for s in splits.SPLITS}},
                     indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
