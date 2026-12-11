"""Dataset cards (dataops.manifest) for CAUCAFall v5 and GMDCSA-24 v2.0.

    python -m research.fall_eval.manifests

Writes dataops/manifests/<name>-<version>.json (committed, no file list) and the
data-side copy with the full per-file list, both via ``dataops.manifest.write``.
Run after ``acquire`` and ``run labels``.
"""

from __future__ import annotations

import json
from collections import Counter

from dataops import manifest as dm
from dataops import paths
from dataops.download import hash_file

CAUCA_ATTRIBUTION = (
    "Eraso, Jose Camilo; Munoz, Elena; Munoz, Mariela; Pinto, Jesus (2025), \"Dataset CAUCAFall\", "
    "Mendeley Data, V5, doi: 10.17632/7w7fccy7ky.5. Licensed CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/). Changes: videos and per-frame labels only; "
    "frames resized for evaluation; no images redistributed.")
GMDCSA_ATTRIBUTION = (
    "E. Alam, A. Sufian, P. Dutta, M. Leo, I. A. Hameed, \"GMDCSA24: A Dataset for Human Fall "
    "Detection in Videos\", Data in Brief (2024); Ekram Alam (2024), GMDCSA24 v2.0 [Data set], Zenodo, "
    "doi: 10.5281/zenodo.12921216. Zenodo record licence CC BY 4.0; GitHub repository licence MIT "
    "(Copyright (c) 2024 Ekram Alam). No images redistributed.")


def _records() -> list[dict]:
    from research.fall_eval.run import load_records

    return load_records()


def _split_info() -> dict:
    from research.fall_eval.run import HOLDOUT_NAME

    lock = paths.sub("testing", f"{HOLDOUT_NAME}.json")
    if not lock.exists():
        return {"policy": "subject-level holdout, see dataops/holdouts/"}
    d = json.loads(lock.read_text())
    return {"policy": "by SUBJECT (dataops.splits.select_holdout, group key subject)",
            "holdout_lock": f"dataops/holdouts/{HOLDOUT_NAME}.json", "holdout_digest": d["digest"]}


def caucafall() -> dict:
    meta = json.loads(paths.sub("metadata", "caucafall", "api-dataset-v5.json").read_text())
    root = paths.raw("caucafall", "v5")
    zip_path = root / "7w7fccy7ky-5.zip"
    files = sorted(p for p in (root / "extracted").rglob("*") if p.is_file())
    entries = dm.hash_entries(files, workers=4)
    recs = [r for r in _records() if r["dataset"] == "caucafall"]
    lic = meta["data_licence"]
    c = dm.card(
        name="caucafall", version="v5",
        sources=[{"file": zip_path.name, "url": "https://data.mendeley.com/public-api/zip/7w7fccy7ky/download/5",
                  "sha256": hash_file(zip_path), "bytes": zip_path.stat().st_size,
                  "verified": [("every extracted file's sha256 equals the per-file sha256 published by the "
                                "Mendeley Data public API (data.mendeley.com/public-api/datasets/7w7fccy7ky)")]}],
        licence={"annotations": f"{lic['short_name']} ({lic['full_name']})", "media": lic["short_name"],
                 "commercial_use": "yes", "class": "commercial_training", "terms_url": lic["url"],
                 "source_of_verdict": "Mendeley Data public API data_licence field for version 5 "
                                      "(publish_date 2025-03-18), read 2026-12-11",
                 "warranty": "staged falls by consenting adult actors; identifiable people: no frames or "
                             "faces published from this repo"},
        attribution=CAUCA_ATTRIBUTION,
        annotation_format="per-frame YOLO txt (class id -> folder classes.txt: fall / no-fall) + one .avi per "
                          "subject/activity folder; 10 subjects x 10 activities; 23 fps IR camera (day/night)",
        class_mapping={"rule": "video-level kind from folder name; fall onset = first frame labelled fall",
                       "activities": sorted({r["fall_type"] or r["adl_type"] for r in recs})},
        splits=_split_info(), entries=entries,
        subsets={"extracted": "avi + txt labels + classes.txt + Dataset details.xlsx + Figure6; the ~8 GB of "
                              "per-frame PNGs stay inside the zip (they duplicate the videos)"},
        notes=f"{len(recs)} videos, {len({r['subject'] for r in recs})} subjects, "
              f"{sum(r['kind'] == 'fall' for r in recs)} falls; per-video labels in "
              f"research/fall_eval/results/videos.json")
    return dm.write(c, entries)


def gmdcsa24() -> dict:
    meta = json.loads(paths.sub("metadata", "gmdcsa24", "zenodo-record-12921216.json").read_text())
    from research.fall_eval.acquire import GMDCSA_LABEL_COMMIT, GMDCSA_REPO

    root = paths.raw("gmdcsa24", "v2.0")
    label_root = paths.raw("gmdcsa24", f"labels-{GMDCSA_LABEL_COMMIT[:10]}")
    zip_path = root / "GMDCSA24-v2.0.zip"
    files = sorted(p for p in (root / "extracted").rglob("*") if p.is_file())
    label_files = sorted(label_root.rglob("*.csv"))
    entries = dm.hash_entries(files + label_files, workers=4)
    recs = [r for r in _records() if r["dataset"] == "gmdcsa24"]
    f = meta["files"][0]
    label_sources = [{"file": paths.relative(p), "sha256": hash_file(p), "bytes": p.stat().st_size,
                      "url": f"https://raw.githubusercontent.com/{GMDCSA_REPO}/{GMDCSA_LABEL_COMMIT}/"
                             f"{p.parent.name.replace(' ', '%20')}/{p.name}",
                      "verified": ["pinned commit; GitHub compare d3edb5d...5abac76 changes only CSV/README"]}
                     for p in label_files]
    c = dm.card(
        name="gmdcsa24", version="v2.0",
        sources=[{"file": zip_path.name, "url": f["links"]["self"], "sha256": hash_file(zip_path),
                  "bytes": zip_path.stat().st_size, "md5_published": f["checksum"].split(":", 1)[1],
                  "verified": ["md5 (Zenodo record)"]}, *label_sources],
        licence={"annotations": "CC BY 4.0 (Zenodo record 12921216); MIT (GitHub repository LICENSE)",
                 "media": "CC BY 4.0 / MIT", "commercial_use": "yes", "class": "commercial_training",
                 "terms_url": "https://creativecommons.org/licenses/by/4.0/",
                 "source_of_verdict": "Zenodo API metadata.license.id = cc-by-4.0 for record 12921216 (v2.0); "
                                      "GitHub API license.spdx_id = MIT for "
                                      "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos",
                 "warranty": "staged falls by consenting adult actors; no frames or faces published"},
        attribution=GMDCSA_ATTRIBUTION,
        annotation_format="per subject ADL.csv / Fall.csv: one row per mp4 with activity time ranges in seconds "
                          "('Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]'), time of recording, attire. The v2.0 zip's "
                          f"CSVs have descriptions only; ranges come from repository commit {GMDCSA_LABEL_COMMIT} "
                          "(videos unchanged)",
        class_mapping={"rule": "fall onset = start of the Falling range; FW/BW/SW = forward/backward/sideways",
                       "adl_activities": dict(Counter(r["adl_type"] for r in recs if r["kind"] == "adl"))},
        splits=_split_info(), entries=entries,
        notes=f"{len(recs)} videos, {len({r['subject'] for r in recs})} subjects, "
              f"{sum(r['kind'] == 'fall' for r in recs)} falls")
    return dm.write(c, entries)


def main() -> int:
    for fn in (caucafall, gmdcsa24):
        print(fn.__name__, fn())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
