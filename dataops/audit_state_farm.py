"""Read-only audit of the repo's data/state_farm (State Farm Distracted Driver, Kaggle competition data).

    python -m dataops.audit_state_farm [--path data/state_farm] [--hash]

Never writes inside the dataset; the report goes to ``evaluation/state_farm_audit.json``
in the data root. Reports: on-disk size by component, the zip's members (train vs
test), per-class and per-subject counts, the subject-level split in
train_manifest.csv / val_manifest.csv (leakage check), whether ``dataset/`` is
hard-linked to ``train/`` or a second copy, and exact duplicates (sha256) when
``--hash`` is given.

Licence: Kaggle competition rules restrict the data to the competition ("solely
for the purpose and duration of the Competition"; no redistribution). It is
recorded as ``research_only`` / commercial use NO: it may not train or certify a
shipped model without State Farm's written permission. See docs/datasets/LICENSING_MATRIX.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from dataops import paths

CLASSES = {"c0": "safe driving", "c1": "texting - right", "c2": "talking on the phone - right",
           "c3": "texting - left", "c4": "talking on the phone - left", "c5": "operating the radio",
           "c6": "drinking", "c7": "reaching behind", "c8": "hair and makeup", "c9": "talking to passenger"}


def _du(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def audit(root: Path, do_hash: bool) -> dict:
    rep: dict = {"path": "data/state_farm (repo, gitignored)", "components_bytes": {}}
    for name in sorted(os.listdir(root)):
        rep["components_bytes"][name] = _du(root / name)
    rep["total_bytes"] = sum(rep["components_bytes"].values())
    if (root / "imgs.zip").exists():
        with zipfile.ZipFile(root / "imgs.zip") as z:
            members = [m for m in z.infolist() if not m.is_dir()]
        top = Counter(m.filename.split("/")[0] for m in members)
        rep["zip_members"] = dict(top)
        rep["zip_uncompressed_bytes"] = sum(m.file_size for m in members)
    rows = _csv(root / "driver_imgs_list.csv")
    rep["driver_imgs_list"] = {"rows": len(rows), "subjects": len({r["subject"] for r in rows}),
                               "per_class": dict(sorted(Counter(r["classname"] for r in rows).items()))}
    per_subject = defaultdict(Counter)
    for r in rows:
        per_subject[r["subject"]][r["classname"]] += 1
    rep["per_subject_images"] = {s: sum(c.values()) for s, c in sorted(per_subject.items())}
    rep["subjects_missing_a_class"] = {s: sorted(set(CLASSES) - set(c)) for s, c in per_subject.items()
                                       if set(CLASSES) - set(c)}
    split_subjects = {}
    for split in ("train", "val"):
        mpath = root / f"{split}_manifest.csv"
        if mpath.exists():
            m = _csv(mpath)
            split_subjects[split] = {r["subject"] for r in m}
            rep[f"{split}_manifest"] = {"rows": len(m), "subjects": sorted(split_subjects[split]),
                                        "per_class": dict(sorted(Counter(r["classname"] for r in m).items()))}
    if len(split_subjects) == 2:
        rep["subject_overlap_train_val"] = sorted(split_subjects["train"] & split_subjects["val"])
    # extracted layouts
    layouts = {}
    for sub in ("train", "dataset/train", "dataset/val"):
        d = root / sub
        if d.is_dir():
            layouts[sub] = {c: len(list((d / c).glob("*.jpg"))) for c in sorted(CLASSES) if (d / c).is_dir()}
    rep["layouts"] = layouts
    sample = next((root / "train" / "c0").glob("*.jpg"), None)
    if sample is not None:
        twin = root / "dataset" / "train" / "c0" / sample.name
        twin = twin if twin.exists() else root / "dataset" / "val" / "c0" / sample.name
        if twin.exists():
            rep["dataset_dir_is_hardlinked"] = os.stat(sample).st_ino == os.stat(twin).st_ino
    if do_hash:
        seen: dict[str, str] = {}
        dups = []
        for p in sorted((root / "train").rglob("*.jpg")):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h in seen:
                dups.append([seen[h], str(p.relative_to(root))])
            else:
                seen[h] = str(p.relative_to(root))
        rep["exact_duplicates_in_train"] = {"count": len(dups), "examples": dups[:10]}
    rep["licence"] = {"source": "Kaggle competition 'state-farm-distracted-driver-detection' rules",
                      "commercial_use": "no", "class": "research_only",
                      "quote": "Participants must use the Data solely for the purpose and duration of the "
                               "Competition (rules text via the Wayback copy of the competition data page; "
                               "the live rules page needs a logged-in browser)"}
    return rep


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--path", default="data/state_farm")
    p.add_argument("--hash", action="store_true")
    args = p.parse_args(argv)
    rep = audit(Path(args.path), args.hash)
    out = paths.sub("evaluation", "state_farm_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
