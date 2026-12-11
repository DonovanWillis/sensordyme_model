"""COCO 2017 val: fetch, verify, extract, licence-audit, manifest, commercial-safe subset.

    python -m dataops.coco all          # idempotent; writes manifests/READY-coco2017-val

Rights (cocodataset.org/#termsofuse): annotations CC BY 4.0 (COCO Consortium);
images belong to their Flickr owners under the licence listed per image in the
json's ``licenses`` table. COCO does NOT ship author names, only ``flickr_url``,
so attribution is "COCO Consortium + Flickr photo at <flickr_url>".

Commercial-safe subset: decided by the licence NAME read from the json (ids are
verified, not assumed): any NonCommercial licence is excluded; NoDerivs is
excluded from training (a fine-tuned model is arguably adapted material) but
kept in ``commercial_eval_only``; Attribution, Attribution-ShareAlike, "No known
copyright restrictions" and "United States Government Work" are commercial-safe.
ShareAlike obligations bite only if we redistribute adapted images; we never do.
Counsel should confirm before a model trained on them ships.

Checksums: the COCO site publishes none. The archives are checked against the
sha1 values published in GluonCV's COCO script (third-party, long-standing),
every zip CRC is verified, and our own sha256 is recorded.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Optional

from dataops import classes, convert, manifest, paths
from dataops.download import GB, SpaceGuard, extract_zip, fetch, reserve_bytes

NAME, VERSION = "coco2017", "val"
ARCHIVES = {
    "annotations_trainval2017.zip": ("http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                                     "8551ee4bb5860311e79dace7e79cb91e432e78b3"),
    "val2017.zip": ("http://images.cocodataset.org/zips/val2017.zip", "4950dc9d00dbe1c933ee0170f5797584351d2a41"),
}
SHA1_SOURCE = "https://raw.githubusercontent.com/dmlc/gluon-cv/master/scripts/datasets/mscoco.py"
VAL_JSONS = ("annotations/instances_val2017.json", "annotations/person_keypoints_val2017.json",
             "annotations/captions_val2017.json")


def classify_licence(name: str) -> str:
    """'commercial' | 'commercial_eval_only' | 'non_commercial' from a licence's own name."""
    n = name.lower()
    if "noncommercial" in n.replace("-", "").replace(" ", ""):
        return "non_commercial"
    if "noderiv" in n.replace("-", "").replace(" ", ""):
        return "commercial_eval_only"
    if n.startswith("attribution") or "no known copyright" in n or "government work" in n:
        return "commercial"
    return "non_commercial"  # unknown wording: excluded until a human reads it


def acquire(guard: SpaceGuard) -> list[dict]:
    raw = paths.raw(NAME, "2017")
    records = []
    for fname, (url, sha1) in ARCHIVES.items():
        factor = 1.0 if fname == "val2017.zip" else 0.3  # only the val jsons are extracted
        rec = fetch(url, raw / fname, guard=guard, sha1=sha1, extract_factor=factor)
        records.append({"file": fname, "url": url, "bytes": rec["bytes"], "sha256": rec["sha256"],
                        "sha1_published": sha1, "sha1_source": SHA1_SOURCE, "verified": ["sha1", "zip-crc"]})
    extract_zip(raw / "val2017.zip", raw, guard=guard)
    extract_zip(raw / "annotations_trainval2017.zip", raw, guard=guard, only=lambda n: n in VAL_JSONS)
    return records


def build(records: list[dict]) -> dict:
    raw = paths.raw(NAME, "2017")
    inst = json.loads((raw / VAL_JSONS[0]).read_text())
    kps = json.loads((raw / VAL_JSONS[1]).read_text())
    lic_table = {lic["id"]: lic for lic in inst["licenses"]}
    lic_class = {i: classify_licence(lic["name"]) for i, lic in lic_table.items()}
    per_image = {}
    for im in inst["images"]:
        rel = f"raw/{NAME}/2017/val2017/{im['file_name']}"
        per_image[rel] = {"image_id": im["id"], "licence_id": im["license"],
                          "licence": lic_table[im["license"]]["name"], "licence_class": lic_class[im["license"]],
                          "flickr_url": im.get("flickr_url", ""), "coco_url": im.get("coco_url", "")}
    files = sorted((raw / "val2017").glob("*.jpg"))
    if len(files) != len(inst["images"]):
        raise RuntimeError(f"{len(files)} jpgs on disk vs {len(inst['images'])} images in the json")
    entries = manifest.hash_entries(files, per_image)
    entries += manifest.hash_entries([raw / j for j in VAL_JSONS])

    safe = sorted(im["id"] for im in inst["images"] if lic_class[im["license"]] == "commercial")
    eval_only = sorted(im["id"] for im in inst["images"] if lic_class[im["license"]] == "commercial_eval_only")
    nc = sorted(im["id"] for im in inst["images"] if lic_class[im["license"]] == "non_commercial")
    person_cat = next(c["id"] for c in inst["categories"] if c["name"] == "person")
    with_person = {a["image_id"] for a in inst["annotations"] if a["category_id"] == person_cat}
    with_kps = {a["image_id"] for a in kps["annotations"] if a.get("num_keypoints", 0) > 0}

    # processed/: commercial-safe COCO jsons, YOLO labels, id lists
    out = paths.processed(NAME, VERSION)
    out.mkdir(parents=True, exist_ok=True)
    (out / "commercial_safe_image_ids.txt").write_text("\n".join(map(str, safe)) + "\n")
    (out / "commercial_eval_only_image_ids.txt").write_text("\n".join(map(str, eval_only)) + "\n")
    (out / "non_commercial_image_ids.txt").write_text("\n".join(map(str, nc)) + "\n")
    safe_inst = convert.filter_coco(inst, safe)
    convert.dump_json(safe_inst, out / "instances_val2017_commercial.json")
    convert.dump_json(convert.filter_coco(kps, safe), out / "person_keypoints_val2017_commercial.json")
    yolo = convert.coco_to_yolo(safe_inst, out / "yolo_labels_commercial", class_names=list(classes.COCO80))

    per_licence = Counter(f"{lic_table[im['license']]['id']}:{lic_table[im['license']]['name']}"
                          for im in inst["images"])
    c = manifest.card(
        name=NAME, version=VERSION,
        sources=records,
        licence={
            "annotations": "CC BY 4.0 (COCO Consortium)", "media": "per-image Flickr licence (see table)",
            "terms_url": "https://cocodataset.org/#termsofuse", "commercial_use": "subset",
            "class": "commercial_training (commercial_safe subset only); evaluation_only for NoDerivs",
            "table": {str(i): {"name": lic["name"], "url": lic["url"], "class": lic_class[i]}
                      for i, lic in sorted(lic_table.items())},
            "per_item_field": "licence_id",
            "images_per_licence": dict(sorted(per_licence.items())),
        },
        attribution=("COCO 2017 (Lin et al., 'Microsoft COCO: Common Objects in Context', ECCV 2014), "
                     "annotations (c) COCO Consortium, CC BY 4.0. Each image: Flickr photo at its flickr_url "
                     "under the licence named by its licence_id; author names are not distributed by COCO."),
        annotation_format="COCO json (instances: 80-class boxes+masks; person_keypoints: 17-kp COCO skeleton)",
        class_mapping={"rule": "identity: SensorDyme classes are the COCO-80 names the detector emits",
                       "product_classes": classes.PRODUCT_CLASSES},
        splits={"official": "val2017 (the COCO validation split; never used for training by the base model)",
                "sensordyme_use": "evaluation; holdout frozen by dataops.splits (see holdout lock)"},
        subsets={
            "commercial_safe": {"count": len(safe), "ids_sha256": manifest.ids_digest(safe),
                                "list": f"processed/{NAME}/{VERSION}/commercial_safe_image_ids.txt",
                                "rule": "licence class 'commercial' (Attribution, ShareAlike, no known "
                                        "copyright, US Gov work)"},
            "commercial_eval_only": {"count": len(eval_only), "ids_sha256": manifest.ids_digest(eval_only),
                                     "rule": "NoDerivs: measure on, never train on"},
            "non_commercial": {"count": len(nc), "ids_sha256": manifest.ids_digest(nc),
                               "rule": "excluded from every product use"},
            "commercial_safe_with_person": len(with_person & set(safe)),
            "commercial_safe_with_keypoints": len(with_kps & set(safe)),
        },
        entries=entries,
        notes=f"YOLO conversion of the commercial-safe subset: {yolo}. Transport was HTTP (the host has no "
              f"valid TLS cert); integrity rests on the published sha1 + zip CRCs.",
    )
    ids = manifest.write(c, entries)
    ready = paths.manifests() / "READY-coco2017-val"
    ready.write_text(json.dumps({"manifest": ids["data"], "id": ids["id"], "images": len(files),
                                 "commercial_safe": len(safe)}, indent=1) + "\n")
    return {"manifest": ids, "images": len(files), "commercial_safe": len(safe), "eval_only": len(eval_only),
            "non_commercial": len(nc), "yolo": yolo, "per_licence": dict(per_licence)}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("acquire", "build", "all"))
    args = p.parse_args(argv)
    paths.ensure_layout()
    guard = SpaceGuard(paths.data_root(), reserve_bytes())
    records = acquire(guard)
    if args.step == "acquire":
        print(json.dumps(records, indent=1))
        return 0
    summary = build(records)
    print(json.dumps(summary, indent=1))
    print(f"headroom above reserve: {guard.headroom() / GB:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
