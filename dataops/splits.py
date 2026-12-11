"""Leakage-safe splits for frame/image datasets, and a fixed, hash-listed holdout.

The unit of a split is a CONNECTED GROUP, never a frame. Two records are in one
group when they share any of:

  * a group key value (``subject``, ``video``, ``camera``, ``scene``, ``session``,
    ``device`` -- whichever the records carry; configurable);
  * temporal adjacency: same ``source`` (camera or video stream) and timestamps
    within ``adjacent_s`` seconds -- so neighbouring frames can never straddle a
    split even when nobody recorded a video id;
  * content: identical ``sha256``, or 64-bit ``dhash`` within ``near_dup_bits``.

The holdout is chosen ONCE (``select_holdout``) and frozen as a list of file
sha256s plus a digest (``freeze_holdout``). ``assign`` places every holdout
member's whole group in ``holdout`` and never anywhere else; ``check`` refuses
any assignment where a group, an adjacent pair, a duplicate or a frozen member
crosses splits. Holdout lock files are committed under ``dataops/holdouts/``
(hashes only, no paths or images) and copied to ``testing/`` in the data root.

This generalises evaluation/leakage.py (subject/vehicle-day links for the
in-cabin manifests) to any record list; the hashing of groups to splits is the
same seeded sha256 scheme as evaluation.manifest.assign_splits.

    python -m dataops.splits holdout --records r.jsonl --name coco2017-val --fraction 0.2
    python -m dataops.splits assign --records r.jsonl --lock dataops/holdouts/coco2017-val.json --out a.json
    python -m dataops.splits check  --records r.jsonl --assignment a.json --lock ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

GROUP_KEYS = ("subject", "video", "camera", "scene", "session", "device")
SPLITS = ("train", "val", "holdout")
LOCK_SCHEMA = "sensordyme.holdout/1"
HOLDOUT_DIR = Path(__file__).with_name("holdouts")


class LeakageError(ValueError):
    pass


class _UF:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _unit(seed: int, key: str) -> float:
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big") / 2**64


def near_duplicate_pairs(hashes: list[int], max_bits: int) -> list[tuple[int, int]]:
    """Index pairs (i<j) of 64-bit hashes within ``max_bits`` Hamming distance (numpy, blockwise)."""
    import numpy as np

    arr = np.array(hashes, dtype=np.uint64)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    pairs = []
    for start in range(0, len(arr), 256):
        x = arr[start:start + 256, None] ^ arr[None, :]
        dist = table[x.view(np.uint8).reshape((*x.shape, 8))].sum(axis=2)
        rows, cols = np.nonzero(dist <= max_bits)
        pairs += [(start + int(r), int(c)) for r, c in zip(rows, cols, strict=True) if start + r < c]
    return pairs


def groups(records: list[dict], *, group_keys: Iterable[str] = GROUP_KEYS, adjacent_s: float = 10.0,
           near_dup_bits: int = 4) -> dict[str, str]:
    """record id -> group root."""
    uf = _UF()
    keys = tuple(group_keys)
    for r in records:
        uf.find(r["id"])
        for k in keys:
            if r.get(k) not in (None, ""):
                uf.union(r["id"], f"{k}:{r[k]}")
        if r.get("sha256"):
            uf.union(r["id"], f"sha256:{r['sha256']}")
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("source") not in (None, "") and r.get("timestamp") is not None:
            by_source[str(r["source"])].append(r)
    for rows in by_source.values():
        rows.sort(key=lambda r: float(r["timestamp"]))
        for a, b in itertools.pairwise(rows):
            if float(b["timestamp"]) - float(a["timestamp"]) <= adjacent_s:
                uf.union(a["id"], b["id"])
    hashed = [(r["id"], int(r["dhash"], 16) if isinstance(r["dhash"], str) else int(r["dhash"]))
              for r in records if r.get("dhash") is not None]
    if near_dup_bits >= 0 and hashed:
        for i, j in near_duplicate_pairs([h for _, h in hashed], near_dup_bits):
            uf.union(hashed[i][0], hashed[j][0])
    return {r["id"]: uf.find(r["id"]) for r in records}


def select_holdout(records: list[dict], fraction: float, seed: int = 0, **group_kw) -> list[dict]:
    """Whole groups, chosen by seeded hash, until ~``fraction`` of records."""
    g = groups(records, **group_kw)
    members: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        members[g[r["id"]]].append(r)
    target = fraction * len(records)
    chosen: list[dict] = []
    for root in sorted(members, key=lambda k: _unit(seed + 7919, k)):
        if len(chosen) >= target:
            break
        chosen += members[root]
    return chosen


def freeze_holdout(name: str, members: list[dict], *, seed: int, fraction: float,
                   out_dir: Path = HOLDOUT_DIR, data_copy: Optional[Path] = None) -> dict:
    """Write the lock (sha256 list + digest). Refuses to overwrite a different existing lock."""
    hashes = sorted({m["sha256"] for m in members})
    lock = {"schema": LOCK_SCHEMA, "name": name, "seed": seed, "fraction": fraction, "count": len(hashes),
            "created_at": dt.datetime.now(dt.UTC).date().isoformat(),
            "digest": hashlib.sha256("\n".join(hashes).encode()).hexdigest(), "sha256": hashes}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["digest"] != lock["digest"]:
            raise LeakageError(f"holdout {name} is already frozen with a different membership; "
                               f"a new holdout needs a new name")
        return old
    body = json.dumps(lock, indent=1) + "\n"
    path.write_text(body)
    if data_copy is not None:
        data_copy.mkdir(parents=True, exist_ok=True)
        (data_copy / f"{name}.json").write_text(body)
    return lock


def load_lock(path: Path) -> dict:
    lock = json.loads(Path(path).read_text())
    if hashlib.sha256("\n".join(lock["sha256"]).encode()).hexdigest() != lock["digest"]:
        raise LeakageError(f"holdout lock {path} was edited: digest does not match its hash list")
    return lock


def assign(records: list[dict], ratios: dict[str, float], *, seed: int = 0, lock: Optional[dict] = None,
           **group_kw) -> dict[str, str]:
    """record id -> split. Holdout groups are fixed by the lock; the rest hashed by group."""
    if set(ratios) - {"train", "val"} or abs(sum(ratios.values()) - 1) > 1e-9:
        raise ValueError("ratios cover train/val only and sum to 1 (the holdout is fixed by its lock)")
    g = groups(records, **group_kw)
    frozen = set(lock["sha256"]) if lock else set()
    holdout_roots = {g[r["id"]] for r in records if r.get("sha256") in frozen}
    out = {}
    for r in records:
        root = g[r["id"]]
        if root in holdout_roots:
            out[r["id"]] = "holdout"
            continue
        out[r["id"]] = "train" if _unit(seed, root) < ratios.get("train", 0) else "val"
    return out


def check(records: list[dict], assignment: dict[str, str], *, lock: Optional[dict] = None,
          **group_kw) -> list[str]:
    """Every leak in ``assignment`` (empty = clean)."""
    problems = []
    by_id = {r["id"]: r for r in records}
    missing = [i for i in by_id if i not in assignment]
    if missing:
        problems.append(f"{len(missing)} records have no split")
    g = groups(records, **group_kw)
    split_of_group: dict[str, set[str]] = defaultdict(set)
    for rid, split in assignment.items():
        if split not in SPLITS:
            problems.append(f"{rid}: unknown split {split!r}")
        if rid in g:
            split_of_group[g[rid]].add(split)
    for root, splits in sorted(split_of_group.items()):
        if len(splits) > 1:
            problems.append(f"leakage: group {root!r} spans {sorted(splits)}")
    if lock:
        frozen = set(lock["sha256"])
        present = {r.get("sha256") for r in records}
        frozen_roots = {g[r["id"]] for r in records if r.get("sha256") in frozen}
        for r in records:
            if r.get("sha256") in frozen and assignment.get(r["id"]) != "holdout":
                problems.append(f"holdout member {r['id']} is in {assignment.get(r['id'])!r}")
            if (assignment.get(r["id"]) == "holdout" and r.get("sha256") not in frozen
                    and g[r["id"]] not in frozen_roots):
                problems.append(f"{r['id']} is in holdout but not in the frozen list or its groups")
        gone = frozen - present
        if gone:
            problems.append(f"{len(gone)} frozen holdout files are absent from the records (dataset changed)")
    return problems


def _read_records(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Leakage-safe splits and the frozen holdout")
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("holdout")
    h.add_argument("--records", required=True)
    h.add_argument("--name", required=True)
    h.add_argument("--fraction", type=float, default=0.2)
    h.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("assign")
    a.add_argument("--records", required=True)
    a.add_argument("--lock")
    a.add_argument("--train", type=float, default=0.8)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--records", required=True)
    c.add_argument("--assignment", required=True)
    c.add_argument("--lock")
    args = p.parse_args(argv)
    records = _read_records(Path(args.records))
    if args.cmd == "holdout":
        from dataops import paths

        members = select_holdout(records, args.fraction, args.seed)
        lock = freeze_holdout(args.name, members, seed=args.seed, fraction=args.fraction,
                              data_copy=paths.sub("testing"))
        print(f"holdout {args.name}: {lock['count']} files, digest {lock['digest'][:16]}")
        return 0
    lock = load_lock(Path(args.lock)) if args.lock else None
    if args.cmd == "assign":
        out = assign(records, {"train": args.train, "val": 1 - args.train}, seed=args.seed, lock=lock)
        problems = check(records, out, lock=lock)
        Path(args.out).write_text(json.dumps(out, indent=0, sort_keys=True))
    else:
        problems = check(records, json.loads(Path(args.assignment).read_text()), lock=lock)
    for prob in problems:
        print("LEAK:", prob)
    print("OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
