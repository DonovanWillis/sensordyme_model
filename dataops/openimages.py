"""Open Images V7 subset for SensorDyme classes: metadata, selection, download, conversion, manifest.

    python -m dataops.openimages meta       # official CSVs, md5-verified against the server's x-goog-hash
    python -m dataops.openimages select     # deterministic, licence-filtered, class-capped selection
    python -m dataops.openimages download   # images from the CVDF S3 mirror, md5 vs S3 ETag, space-guarded
    python -m dataops.openimages build      # COCO json + YOLO txt in processed/, manifest, READY marker
    python -m dataops.openimages all

Rights (storage.googleapis.com/openimages/web/factsfigures_v7.html): annotations
CC BY 4.0 (Google LLC); images "listed as having a CC BY 2.0 license" with no
warranty. Each image's own ``License`` field is checked and only exact CC BY 2.0
is kept; author, author profile, original URL and title are preserved per image
for attribution (``attribution.csv`` next to the data and in the file list).

Exhaustiveness: OI boxes are exhaustive only for classes human-verified on that
image. Every image records ``sd_unverified_categories``; a loss or an evaluator
must treat unboxed instances of those classes as "unknown", not background.
The same rules as research/openimages/oi.py (the EXP-08 subset), widened to the
household/fall/security vocabulary in ``dataops.classes.OPENIMAGES_TO_SD``.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import csv
import hashlib
import json
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from dataops import classes, convert, manifest, paths
from dataops.download import (
    GB,
    USER_AGENT,
    InsufficientSpaceError,
    SpaceGuard,
    fetch,
    log_event,
    make_read_only,
    reserve_bytes,
)

NAME, VERSION = "openimages-v7", "sd-subset-v1"
CC_BY_2 = "https://creativecommons.org/licenses/by/2.0/"
S3 = "https://open-images-dataset.s3.amazonaws.com/{subset}/{image_id}.jpg"
META = {
    "class-descriptions-boxable.csv": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "hierarchy.json": "https://storage.googleapis.com/openimages/2018_04/bbox_labels_600_hierarchy.json",
    "validation-bbox.csv": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "validation-labels.csv": "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv",
    "validation-images.csv": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "test-bbox.csv": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
    "test-labels.csv": "https://storage.googleapis.com/openimages/v7/oidv7-test-annotations-human-imagelabels.csv",
    "test-images.csv": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
}
SUBSETS = ("validation", "test")
#: Images per SensorDyme class (an image counts toward every class it contains). Validation first,
#: then test fills classes validation leaves short. Rare classes end up taken in full.
CAP_PER_CLASS = 1200
CAP_PERSON = 3000
SEED = 0


def _meta_dir() -> Path:
    return paths.raw(NAME, "meta")


def _published_md5(url: str) -> Optional[str]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})  # noqa: S310 - fixed https source
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - fixed https source
        for value in r.headers.get_all("x-goog-hash") or []:
            if value.startswith("md5="):
                return base64.b64decode(value[4:]).hex()
    return None


def fetch_meta(guard: SpaceGuard) -> list[dict]:
    out = []
    for name, url in META.items():
        md5 = _published_md5(url)
        rec = fetch(url, _meta_dir() / name, guard=guard, md5=md5)
        out.append({"file": name, "url": url, "bytes": rec["bytes"], "sha256": rec["sha256"],
                    "md5_published": md5, "verified": ["md5 (x-goog-hash)"] if md5 else []})
    (_meta_dir().parent / "meta_sources.json").write_text(json.dumps(out, indent=1))
    return out


def _rows(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def _rank(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def mids() -> dict[str, str]:
    """OI MID -> SensorDyme class, for every mapped boxable class present in V7."""
    by_name = {row[1]: row[0] for row in csv.reader((_meta_dir() / "class-descriptions-boxable.csv").open())}
    out = {}
    for oi_name, sd in classes.OPENIMAGES_TO_SD.items():
        if sd and oi_name in by_name:
            out[by_name[oi_name]] = sd
    return out


def select() -> dict:
    meta = _meta_dir()
    mid_to_sd = mids()
    present_names = {row[1] for row in csv.reader((meta / "class-descriptions-boxable.csv").open())}
    stats: Counter = Counter()
    stats.update({f"class_absent_in_v7:{n}": 1 for n in classes.OPENIMAGES_TO_SD if n not in present_names})
    images: dict[str, dict] = {}
    for subset in SUBSETS:
        for row in _rows(meta / f"{subset}-images.csv"):
            stats[f"images_{subset}"] += 1
            if row["License"] != CC_BY_2:
                stats[f"excluded_licence_{subset}"] += 1
                continue
            if row.get("Rotation", "").strip() not in ("", "0", "0.0"):
                stats[f"excluded_rotation_{subset}"] += 1
                continue
            images[row["ImageID"]] = {
                "id": row["ImageID"], "subset": subset, "license": row["License"], "author": row["Author"],
                "author_profile": row["AuthorProfileURL"], "original_url": row["OriginalURL"],
                "landing_url": row["OriginalLandingURL"], "title": row["Title"],
                "original_md5": row.get("OriginalMD5", ""), "boxes": [], "verified_pos": set(),
                "verified_neg": set()}
        for row in _rows(meta / f"{subset}-bbox.csv"):
            img = images.get(row["ImageID"])
            sd = mid_to_sd.get(row["LabelName"])
            if img is None or sd is None:
                continue
            img["boxes"].append({"mid": row["LabelName"], "sd": sd, "xmin": float(row["XMin"]),
                                 "xmax": float(row["XMax"]), "ymin": float(row["YMin"]), "ymax": float(row["YMax"]),
                                 "occluded": row["IsOccluded"], "truncated": row["IsTruncated"],
                                 "group_of": row["IsGroupOf"], "depiction": row["IsDepiction"],
                                 "inside": row["IsInside"]})
        for row in _rows(meta / f"{subset}-labels.csv"):
            img = images.get(row["ImageID"])
            sd = mid_to_sd.get(row["LabelName"])
            if img is None or sd is None:
                continue
            (img["verified_pos"] if row["Confidence"].strip() in ("1", "1.0") else img["verified_neg"]).add(sd)

    per_class: dict[str, list[dict]] = defaultdict(list)
    for img in images.values():
        for sd in {b["sd"] for b in img["boxes"]}:
            per_class[sd].append(img)
    chosen: dict[str, dict] = {}
    for sd in sorted(per_class, key=lambda s: len(per_class[s])):  # rarest first
        members = sorted(per_class[sd], key=lambda i: (i["subset"] != "validation", _rank(i["id"])))
        cap = CAP_PERSON if sd == "person" else CAP_PER_CLASS
        already = sum(1 for i in members if i["id"] in chosen)
        taken = already
        for img in members:
            if taken >= cap:
                break
            if img["id"] not in chosen:
                chosen[img["id"]] = img
                taken += 1
        stats[f"eligible:{sd}"] = len(members)
        stats[f"selected_with:{sd}"] = taken
    out = []
    for img in sorted(chosen.values(), key=lambda i: i["id"]):
        img["verified_pos"], img["verified_neg"] = sorted(img["verified_pos"]), sorted(img["verified_neg"])
        img["s3_url"] = S3.format(subset=img["subset"], image_id=img["id"])
        out.append(img)
    work = paths.processed(NAME, VERSION)
    work.mkdir(parents=True, exist_ok=True)
    (work / "selection.jsonl").write_text("".join(json.dumps(i, sort_keys=True) + "\n" for i in out))
    summary = {"selected": len(out), "by_subset": dict(Counter(i["subset"] for i in out)),
               "caps": {"per_class": CAP_PER_CLASS, "person": CAP_PERSON}, "seed": SEED,
               "stats": dict(sorted(stats.items()))}
    (work / "selection_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _selection() -> list[dict]:
    path = paths.processed(NAME, VERSION) / "selection.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def _fetch_image(img: dict, dest: Path, timeout: float = 60, tries: int = 4) -> tuple[int, Optional[str]]:
    """Download one image; md5 must equal the S3 ETag (single-part uploads). Returns (bytes, error)."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(img["s3_url"], headers={"User-Agent": USER_AGENT})  # noqa: S310 - fixed https mirror
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https mirror
                body = r.read()
                etag = (r.headers.get("ETag") or "").strip('"')
            if etag and "-" not in etag and hashlib.md5(body).hexdigest() != etag:  # noqa: S324 - integrity only
                raise OSError(f"md5 != ETag {etag}")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            make_read_only(dest)
            return len(body), None
        except OSError as exc:
            if attempt == tries - 1:
                return 0, f"{type(exc).__name__}: {exc}"
            time.sleep(2 ** attempt)
    return 0, "unreachable"


def download(guard: SpaceGuard, workers: int = 12, avg_bytes: int = 400_000) -> dict:
    sel = _selection()
    raw = paths.raw(NAME, "images")
    todo = []
    for img in sel:
        dest = raw / img["subset"] / f"{img['id']}.jpg"
        if not dest.exists():
            todo.append((img, dest))
    # projected peak: images still to fetch + processed copies are labels only (small) -> 1.1x
    guard.require(int(len(todo) * avg_bytes * 1.1), f"openimages download of {len(todo)} images")
    for s in SUBSETS:
        (raw / s).mkdir(parents=True, exist_ok=True)
    log_event("start", what="openimages images", todo=len(todo), selected=len(sel))
    stats: Counter = Counter()
    failures: dict[str, str] = {}
    started = time.monotonic()
    with cf.ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(todo), 500):
            if guard.headroom() < 0:
                log_event("abort_space", what="openimages images", done=stats["downloaded"])
                raise InsufficientSpaceError("free space fell below the reserve; rerun to resume")
            batch = todo[start:start + 500]
            for (img, _), (size, err) in zip(batch, pool.map(lambda t: _fetch_image(*t), batch), strict=True):
                if err:
                    failures[img["id"]] = err
                    stats["failed"] += 1
                else:
                    stats["downloaded"] += 1
                    stats["bytes"] += size
    summary = {"selected": len(sel), "already_present": len(sel) - len(todo), **stats, "failures": failures,
               "seconds": round(time.monotonic() - started, 1)}
    (paths.processed(NAME, VERSION) / "download_summary.json").write_text(json.dumps(summary, indent=1))
    log_event("done", what="openimages images", **{k: v for k, v in summary.items() if k != "failures"})
    return summary


def build(meta_records: list[dict]) -> dict:
    from PIL import Image

    sel = _selection()
    raw = paths.raw(NAME, "images")
    out = paths.processed(NAME, VERSION)
    sd_names = sorted({sd for sd in classes.OPENIMAGES_TO_SD.values() if sd})
    cat_id = {n: i + 1 for i, n in enumerate(sd_names)}
    images, annotations, extra, files = [], [], {}, []
    stats: Counter = Counter()
    attribution_rows = []
    for img in sel:
        path = raw / img["subset"] / f"{img['id']}.jpg"
        if not path.exists():
            stats["missing"] += 1
            continue
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception:  # noqa: BLE001 - any decode failure = corrupt file
            stats["corrupt"] += 1
            continue
        image_id = len(images) + 1
        verified = set(img["verified_pos"]) | set(img["verified_neg"])
        present = {b["sd"] for b in img["boxes"]}
        images.append({"id": image_id, "file_name": f"{img['subset']}/{img['id']}.jpg", "width": w, "height": h,
                       "oi_id": img["id"], "oi_subset": img["subset"], "license": img["license"],
                       "sd_unverified_categories": sorted(cat_id[c] for c in sd_names
                                                          if c not in verified and c not in present)})
        for b in img["boxes"]:
            x, y = b["xmin"] * w, b["ymin"] * h
            bw, bh = (b["xmax"] - b["xmin"]) * w, (b["ymax"] - b["ymin"]) * h
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": cat_id[b["sd"]],
                                "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                                "area": round(bw * bh, 2), "iscrowd": 1 if b["group_of"] == "1" else 0,
                                "oi_mid": b["mid"], "occluded": b["occluded"], "truncated": b["truncated"],
                                "depiction": b["depiction"]})
            stats[f"boxes:{b['sd']}"] += 1
        rel = paths.relative(path)
        extra[rel] = {"licence": img["license"], "author": img["author"], "author_profile": img["author_profile"],
                      "original_url": img["original_url"], "landing_url": img["landing_url"],
                      "title": img["title"], "oi_subset": img["subset"]}
        files.append(path)
        attribution_rows.append([img["id"], img["title"], img["author"], img["author_profile"],
                                 img["landing_url"], img["license"]])
    coco = {"info": {"description": f"Open Images V7 SensorDyme subset {VERSION}", "version": VERSION},
            "licenses": [{"id": 1, "name": "CC BY 2.0", "url": CC_BY_2}],
            "images": images, "annotations": annotations,
            "categories": [{"id": cat_id[n], "name": n} for n in sd_names]}
    convert.dump_json(coco, out / "instances_coco.json")
    yolo = convert.coco_to_yolo(coco, out / "yolo_labels", class_names=sd_names)
    with (out / "attribution.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "title", "author", "author_profile", "landing_url", "license"])
        wr.writerows(attribution_rows)
    entries = manifest.hash_entries(files, extra)
    entries += manifest.hash_entries(sorted(_meta_dir().glob("*")))
    sel_summary = json.loads((out / "selection_summary.json").read_text())
    c = manifest.card(
        name=NAME, version=VERSION, sources=[*meta_records,
            {"file": "images/<subset>/<ImageID>.jpg", "url": S3.format(subset="<subset>", image_id="<ImageID>"),
             "sha256": "per file in the file list", "verified": ["md5 == S3 ETag per image", "decodes (PIL)"]}],
        licence={"annotations": "CC BY 4.0 (Google LLC)",
                 "media": "CC BY 2.0 per image (filtered on each image's License field)",
                 "terms_url": "https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
                 "commercial_use": "yes", "class": "commercial_training",
                 "per_item_field": "licence + author + original_url in the file list; attribution.csv",
                 "warranty": "Google gives no warranty on image licences; identifiable people are personal "
                             "data: internal use only, never redistributed, no faces published"},
        attribution=("Open Images V7 (Kuznetsova et al. 2020; Benenson & Ferrari 2022), annotations (c) Google LLC "
                     "CC BY 4.0. Each image: '<title>' by <author> (<landing_url>), CC BY 2.0 -- see "
                     f"processed/{NAME}/{VERSION}/attribution.csv."),
        annotation_format="COCO json (instances_coco.json; iscrowd=1 for group-of) + YOLO txt; original OI CSVs "
                          "in raw/openimages-v7/meta",
        class_mapping={"oi_display_name_to_sd": classes.OPENIMAGES_TO_SD,
                       "coco_category_ids": cat_id,
                       "note": "extra:* classes are not in the shipped COCO-80 detector"},
        splits={"official": "OI 'validation' and 'test' subsets (both human-verified, exhaustive per verified "
                            "class); oi_subset is recorded per image",
                "sensordyme_use": "evaluation and fine-tuning candidates; group splits + holdout via dataops.splits"},
        subsets={"selection": sel_summary, "yolo": yolo},
        entries=entries,
        notes=f"{len(images)} images; box counts {dict(sorted((k, v) for k, v in stats.items()))}",
    )
    ids = manifest.write(c, entries)
    (paths.manifests() / "READY-openimages-v7-subset").write_text(
        json.dumps({"manifest": ids["data"], "id": ids["id"], "images": len(images)}, indent=1) + "\n")
    return {"manifest": ids, "images": len(images), "annotations": len(annotations), "stats": dict(stats),
            "yolo": yolo}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("meta", "select", "download", "build", "all"))
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)
    paths.ensure_layout()
    guard = SpaceGuard(paths.data_root(), reserve_bytes())
    steps = ("meta", "select", "download", "build") if args.step == "all" else (args.step,)
    meta_records: list[dict] = []
    result: object = None
    for step in steps:
        if step == "meta" or (step == "build" and not meta_records):
            meta_records = fetch_meta(guard)
            result: object = meta_records
        if step == "select":
            result = select()
        elif step == "download":
            result = download(guard, args.workers)
        elif step == "build":
            result = build(meta_records)
        text = json.dumps(result, indent=1, default=str)
        print(text if len(text) < 6000 else text[:6000] + "\n...")
    print(f"headroom above reserve: {guard.headroom() / GB:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
