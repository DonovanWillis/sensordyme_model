"""Licence-gated acquisition of CAUCAFall v5 (Mendeley Data) and GMDCSA-24 v2.0 (Zenodo).

Every byte goes through ``dataops.download.fetch`` (space reserve, resume, published
checksum, write-once ``raw/``). The licence is read from the publisher's own API
at run time and the run STOPS unless it is CC BY 4.0 / MIT; the API response is
kept under ``metadata/`` so the verdict is auditable.

CAUCAFall: the publisher's version zip is kept as downloaded (write-once); from it
we extract the 100 videos (.avi), every per-frame YOLO label (.txt; the class id
says fall / no-fall), each folder's ``classes.txt``, the ``Dataset details.xlsx``
sheet and the figure that documents the txt format, and check every extracted
file against the sha256 the API publishes for it. The ~8 GB of per-frame PNGs
stay inside the zip: they duplicate the videos.

GMDCSA-24: the Zenodo v2.0 zip (md5 published); its per-subject ADL.csv / Fall.csv
give time ranges per activity.

    python -m research.fall_eval.acquire caucafall [--workers 4]
    python -m research.fall_eval.acquire gmdcsa24
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import urllib.request
from typing import Optional

from dataops import paths
from dataops.download import SpaceGuard, fetch, log_event, reserve_bytes

CAUCA_API = "https://data.mendeley.com/public-api/datasets/7w7fccy7ky"
CAUCA_VERSION = 5
#: The publisher's whole-version zip (redirects to a short-lived signed S3 URL each request).
CAUCA_ZIP = f"https://data.mendeley.com/public-api/zip/7w7fccy7ky/download/{CAUCA_VERSION}"
GMDCSA_API = "https://zenodo.org/api/records/12921216"
PERMISSIVE = {"CC BY 4.0", "cc-by-4.0", "MIT"}


class LicenceGateError(RuntimeError):
    pass


def _get_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": "sensordyme-dataops/1"})  # noqa: S310 - fixed https URLs
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 - fixed https publisher APIs
        return json.loads(r.read())


def cauca_licence_ok(meta: dict) -> str:
    """The licence short name if CAUCAFall's API says it is permissive, else raise."""
    lic = (meta.get("data_licence") or {}).get("short_name", "")
    if meta.get("version") != CAUCA_VERSION:
        raise LicenceGateError(f"API served version {meta.get('version')}, expected {CAUCA_VERSION}")
    if lic not in PERMISSIVE:
        raise LicenceGateError(f"CAUCAFall licence {lic!r} is not on the permissive list")
    return lic


def gmdcsa_licence_ok(record: dict) -> str:
    lic = ((record.get("metadata") or {}).get("license") or {}).get("id", "")
    if lic not in PERMISSIVE:
        raise LicenceGateError(f"GMDCSA-24 Zenodo licence {lic!r} is not permissive")
    return lic


def cauca_selected(meta: dict) -> list[dict]:
    """Videos, labels, classes.txt, the details sheet and the txt-format figure (no PNG frames)."""
    out = []
    for f in meta["files"]:
        name = f["filename"]
        if name.endswith((".avi", ".txt", ".xlsx")) or name.startswith("Figure6"):
            out.append(f)
    return out


def cauca_folder_paths(folders: list[dict]) -> dict[str, str]:
    """folder id -> 'Subject.N/Activity' (the dataset's own tree under the CAUCAFall root)."""
    by_id = {x["id"]: x for x in folders}
    out = {}
    for fid in by_id:
        parts, cur = [], by_id[fid]
        while cur is not None and cur["name"] != "CAUCAFall":
            parts.append(cur["name"])
            cur = by_id.get(cur.get("parent_id"))
        out[fid] = "/".join(reversed(parts))
    return out


def _zip_member_selected(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return base.endswith((".avi", ".txt", ".xlsx")) or base.startswith("Figure6")


def verify_members(root, published: dict[str, set[str]], workers: int = 4) -> tuple[list[dict], list[str]]:
    """Hash every extracted file; each must match a sha256 the API publishes for that file name."""
    from dataops.download import hash_file

    files = sorted(p for p in root.rglob("*") if p.is_file() and _zip_member_selected(p.name))

    def one(p):
        return p, hash_file(p)

    entries, problems = [], []
    with cf.ThreadPoolExecutor(workers) as pool:
        for p, digest in pool.map(one, files):
            if digest not in published.get(p.name, set()):
                problems.append(f"{paths.relative(p)}: sha256 not published by the API for {p.name}")
            entries.append({"path": paths.relative(p), "sha256": digest, "bytes": p.stat().st_size})
    return entries, problems


def acquire_caucafall(workers: int = 4) -> dict:
    """The publisher's own version zip (per-file downloads ran at ~1 file/s for 40k files),
    then only the selected members are extracted and each is checked against the
    per-file sha256 the API publishes."""
    from dataops.download import extract_zip

    meta = _get_json(CAUCA_API)
    lic = cauca_licence_ok(meta)
    folders = _get_json(f"{CAUCA_API}/folders/{CAUCA_VERSION}")
    md = paths.sub("metadata", "caucafall")
    md.mkdir(parents=True, exist_ok=True)
    (md / "api-dataset-v5.json").write_text(json.dumps(meta))
    (md / "api-folders-v5.json").write_text(json.dumps(folders))
    root = paths.raw("caucafall", f"v{CAUCA_VERSION}")
    guard = SpaceGuard(paths.data_root(), reserve_bytes())
    selected = cauca_selected(meta)
    log_event("licence_gate", dataset="caucafall", version=CAUCA_VERSION, licence=lic, files=len(selected))
    zip_path = root / f"7w7fccy7ky-{CAUCA_VERSION}.zip"
    rec = fetch(CAUCA_ZIP, zip_path, guard=guard, timeout=120,
                processing_bytes=sum(f["content_details"]["size"] for f in selected))
    extracted = extract_zip(zip_path, root / "extracted", guard=guard, only=_zip_member_selected)
    published: dict[str, set[str]] = {}
    for f in meta["files"]:
        published.setdefault(f["filename"], set()).add(f["content_details"]["sha256_hash"])
    entries, problems = verify_members(root / "extracted", published, workers)
    return {"licence": lic, "zip": rec, "extracted": extracted, "files": len(entries),
            "bytes": sum(e["bytes"] for e in entries), "failed": problems}


def acquire_gmdcsa24() -> dict:
    meta = _get_json(GMDCSA_API)
    lic = gmdcsa_licence_ok(meta)
    md = paths.sub("metadata", "gmdcsa24")
    md.mkdir(parents=True, exist_ok=True)
    (md / "zenodo-record-12921216.json").write_text(json.dumps(meta))
    f = meta["files"][0]
    algo, digest = f["checksum"].split(":", 1)
    guard = SpaceGuard(paths.data_root(), reserve_bytes())
    dest = paths.raw("gmdcsa24", "v2.0") / "GMDCSA24-v2.0.zip"
    kw = {algo: digest} if algo in ("md5", "sha256") else {}
    rec = fetch(f["links"]["self"], dest, guard=guard, extract_factor=1.0, timeout=120, **kw)
    from dataops.download import extract_zip

    rec["extracted"] = extract_zip(dest, dest.parent / "extracted", guard=guard)
    return {"licence": lic, **rec}


#: The v2.0 zip's CSVs carry descriptions only; this later commit (CSV-only change,
#: videos byte-identical per the GitHub compare API d3edb5d...5abac76) adds per-activity
#: time ranges for every subject. Pinned by commit; same repository, MIT.
GMDCSA_LABEL_COMMIT = "5abac7693229900cf80f722e878fbb119211fc1c"
GMDCSA_REPO = "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos"


def acquire_gmdcsa24_labels() -> dict:
    import urllib.parse

    guard = SpaceGuard(paths.data_root(), reserve_bytes())
    root = paths.raw("gmdcsa24", f"labels-{GMDCSA_LABEL_COMMIT[:10]}")
    out = []
    for s in range(1, 5):
        for kind in ("ADL", "Fall"):
            rel = f"Subject {s}/{kind}.csv"
            url = (f"https://raw.githubusercontent.com/{GMDCSA_REPO}/{GMDCSA_LABEL_COMMIT}/"
                   + urllib.parse.quote(rel))
            dest = root / f"Subject {s}" / f"{kind}.csv"
            rec = fetch(url, dest, guard=guard, part_name=f"gmdcsa24-{GMDCSA_LABEL_COMMIT[:10]}-S{s}-{kind}")
            out.append({"path": paths.relative(dest), "sha256": rec["sha256"], "bytes": rec["bytes"], "url": url})
    return {"licence": "MIT (repository LICENSE)", "commit": GMDCSA_LABEL_COMMIT, "files": out}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Licence-gated fall dataset acquisition")
    p.add_argument("dataset", choices=("caucafall", "gmdcsa24", "gmdcsa24-labels"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    paths.ensure_layout()
    try:
        out = {"caucafall": lambda: acquire_caucafall(args.workers), "gmdcsa24": acquire_gmdcsa24,
               "gmdcsa24-labels": acquire_gmdcsa24_labels}[args.dataset]()
    except LicenceGateError as exc:
        print(f"STOPPED by licence gate: {exc}", file=sys.stderr)
        return 3
    print(json.dumps({k: v for k, v in out.items() if k != "failed"}, indent=1))
    for f in out.get("failed", [])[:50]:
        print("FAILED", f)
    return 1 if out.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
