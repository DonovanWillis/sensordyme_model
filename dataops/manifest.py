"""Dataset-version manifests ("dataset cards"): what a dataset version is and whether we may use it.

Two copies of every manifest, written together by :func:`write`:

  * ``dataops/manifests/<name>-<version>.json`` -- in the repo, small, committed.
    Everything except the per-file list; the list is pinned by ``files.list_sha256``.
  * ``$SENSORDYME_DATA_ROOT/manifests/<name>-<version>.json`` + ``.files.jsonl`` --
    the same card plus one line per file: path (relative to the data root), sha256,
    bytes and, where the source has one, the per-image licence and attribution.

``verify`` re-hashes the files and checks the digest, so a training run that cites
``<name>-<version>`` + ``list_sha256`` names exactly the bytes it saw.

This complements ``evaluation/manifest.py`` (per-clip subject/session manifests
for the event-level harness): those manifests cite a card's ``id`` in their
licence block; licence classes are shared (``evaluation.manifest.LICENCE_USES``).
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

from dataops import paths
from dataops.download import hash_file

SCHEMA = "sensordyme.dataset/1"
REPO_DIR = Path(__file__).with_name("manifests")
COMMERCIAL = ("yes", "subset", "no", "permission_required", "unclear")
REQUIRED = ("schema", "name", "version", "retrieved_at", "sources", "licence", "attribution",
            "annotation_format", "class_mapping", "splits", "files")


def list_digest(entries: Iterable[dict]) -> str:
    """sha256 over the sorted ``path\\tsha256`` lines: the identity of a file list."""
    lines = sorted(f"{e['path']}\t{e['sha256']}" for e in entries)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def ids_digest(ids: Iterable[str]) -> str:
    """sha256 over sorted ids (split membership, subsets, holdouts)."""
    return hashlib.sha256("\n".join(sorted(str(i) for i in ids)).encode()).hexdigest()


def hash_entries(files: list[Path], extra: Optional[dict[str, dict]] = None, workers: int = 8) -> list[dict]:
    """One entry per file, paths relative to the data root; ``extra`` keyed by relative path."""
    def one(p: Path) -> dict:
        rel = paths.relative(p)
        return {"path": rel, "sha256": hash_file(p), "bytes": p.stat().st_size, **(extra or {}).get(rel, {})}

    with cf.ThreadPoolExecutor(workers) as pool:
        return sorted(pool.map(one, files), key=lambda e: e["path"])


def card(*, name: str, version: str, sources: list[dict], licence: dict, attribution: str,
         annotation_format: str, class_mapping: dict, splits: dict, entries: list[dict],
         subsets: Optional[dict] = None, notes: str = "", retrieved_at: Optional[str] = None) -> dict:
    if licence.get("commercial_use") not in COMMERCIAL:
        raise ValueError(f"licence.commercial_use must be one of {COMMERCIAL}")
    return {
        "schema": SCHEMA, "name": name, "version": version,
        "retrieved_at": retrieved_at or dt.datetime.now(dt.UTC).date().isoformat(),
        "sources": sources, "licence": licence, "attribution": attribution,
        "annotation_format": annotation_format, "class_mapping": class_mapping, "splits": splits,
        "subsets": subsets or {},
        "files": {"count": len(entries), "bytes": sum(e["bytes"] for e in entries),
                  "list_sha256": list_digest(entries), "list": f"manifests/{name}-{version}.files.jsonl"},
        "notes": notes,
    }


def manifest_id(c: dict) -> str:
    canonical = json.dumps(c, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def validate(c: dict) -> list[str]:
    problems = [f"missing {k}" for k in REQUIRED if k not in c]
    if c.get("schema") != SCHEMA:
        problems.append(f"schema {c.get('schema')!r} != {SCHEMA}")
    lic = c.get("licence", {})
    for k in ("annotations", "media", "commercial_use", "class"):
        if not lic.get(k):
            problems.append(f"licence.{k} is required")
    for src in c.get("sources", []):
        if not (src.get("url") and src.get("sha256")):
            problems.append(f"source {src.get('file')!r} needs url and sha256")
    text = json.dumps(c)
    if "/Users/" in text or "/home/" in text:
        problems.append("absolute private path in manifest (repo is public)")
    return problems


def write(c: dict, entries: list[dict], repo_dir: Path = REPO_DIR) -> dict:
    """Write the repo copy (no file list) and the data-side copy (with list)."""
    problems = validate(c)
    if problems:
        raise ValueError("; ".join(problems))
    stem = f"{c['name']}-{c['version']}"
    data_dir = paths.manifests()
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / f"{stem}.files.jsonl").open("w") as f:
        for e in entries:
            f.write(json.dumps(e, sort_keys=True) + "\n")
    body = json.dumps(c, indent=1, sort_keys=True) + "\n"
    (data_dir / f"{stem}.json").write_text(body)
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / f"{stem}.json").write_text(body)
    return {"id": manifest_id(c), "repo": f"dataops/manifests/{stem}.json", "data": f"manifests/{stem}.json"}


def load(name_version: str, repo_dir: Path = REPO_DIR) -> dict:
    return json.loads((repo_dir / f"{name_version}.json").read_text())


def load_entries(c: dict) -> list[dict]:
    path = paths.data_root() / c["files"]["list"]
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def verify(c: dict, *, rehash: bool = True) -> list[str]:
    """Problems with the data on disk vs the card (empty list = exact match)."""
    problems = validate(c)
    entries = load_entries(c)
    if list_digest(entries) != c["files"]["list_sha256"]:
        problems.append("file list on disk does not match the card's list_sha256")
    root = paths.data_root()
    for e in entries:
        p = root / e["path"]
        if not p.is_file():
            problems.append(f"missing {e['path']}")
        elif p.stat().st_size != e["bytes"]:
            problems.append(f"size changed {e['path']}")
        elif rehash and hash_file(p) != e["sha256"]:
            problems.append(f"sha256 changed {e['path']}")
    return problems


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Verify a dataset manifest against the data root")
    p.add_argument("name_version", help="e.g. coco2017-val")
    p.add_argument("--no-rehash", action="store_true")
    args = p.parse_args(argv)
    c = load(args.name_version)
    problems = verify(c, rehash=not args.no_rehash)
    print(f"{args.name_version} id={manifest_id(c)} files={c['files']['count']}: "
          f"{'OK' if not problems else f'{len(problems)} problems'}")
    for prob in problems[:50]:
        print("  PROBLEM:", prob)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
