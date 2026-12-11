"""Training-run records: which exact dataset versions (and which subsets/splits) a model saw.

A record is a JSON file (committed under ``dataops/runs/`` or kept with the weights in
``models/``) that names every dataset by ``<name>-<version>`` + the card's
``files.list_sha256`` + the subset/split id digests used, and the frozen holdout it
was evaluated on. ``validate`` refuses a record that:

  * cites a dataset version whose card is not in ``dataops/manifests/`` or whose
    list digest differs (the data changed under the run);
  * trains on a dataset (or subset) whose licence does not permit training
    (``commercial_use`` "no"/"permission_required"/"unclear", or a subset that is
    eval-only / non-commercial) -- unless ``purpose`` is "research" and the record
    says ``ships: false``;
  * uses a holdout for training or model selection.

Example::

    {"schema": "sensordyme.training_run/1", "run_id": "2026-12-10-damo-t-oi-ft",
     "purpose": "product", "ships": true, "code_revision": "<git sha>",
     "model": {"arch": "damo-yolo-t", "init_weights_sha256": "...", "output_weights_sha256": "..."},
     "datasets": [{"name": "openimages-v7", "version": "sd-subset-v1", "list_sha256": "...",
                   "subset": null, "used_for": ["train"], "split_ids_sha256": "..."}],
     "holdout": {"lock": "dataops/holdouts/coco2017-val.json", "digest": "...", "used_for": ["final_eval"]},
     "config": {...}, "seed": 0, "hardware": "...", "started_at": "...", "results": {...}}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from dataops import manifest

SCHEMA = "sensordyme.training_run/1"
REQUIRED = ("schema", "run_id", "purpose", "ships", "code_revision", "model", "datasets", "seed")
TRAINING_USES = {"train", "model_selection"}
NOT_TRAINABLE = {"no", "permission_required", "unclear"}
EVAL_ONLY_SUBSETS = {"commercial_eval_only", "non_commercial"}


def validate(record: dict, manifests_dir: Path = manifest.REPO_DIR, repo_root: Optional[Path] = None) -> list[str]:
    problems = [f"missing {k}" for k in REQUIRED if k not in record]
    if record.get("schema") != SCHEMA:
        problems.append(f"schema {record.get('schema')!r} != {SCHEMA}")
    research_only = record.get("purpose") == "research" and record.get("ships") is False
    for ds in record.get("datasets", []):
        tag = f"{ds.get('name')}-{ds.get('version')}"
        path = manifests_dir / f"{tag}.json"
        if not path.exists():
            problems.append(f"{tag}: no dataset card in dataops/manifests")
            continue
        card = json.loads(path.read_text())
        if ds.get("list_sha256") != card["files"]["list_sha256"]:
            problems.append(f"{tag}: list_sha256 does not match the card (data changed under the run)")
        uses = set(ds.get("used_for", []))
        if not uses:
            problems.append(f"{tag}: used_for is required")
        if "holdout" in uses or "test" in uses:
            problems.append(f"{tag}: a holdout/test split is named in used_for; evaluate on it only via 'holdout'")
        trains = bool(uses & TRAINING_USES)
        subset = ds.get("subset")
        if subset:
            if subset not in card.get("subsets", {}):
                problems.append(f"{tag}: unknown subset {subset!r}")
            elif ds.get("subset_ids_sha256") != card["subsets"][subset].get("ids_sha256"):
                problems.append(f"{tag}: subset {subset} ids digest does not match the card")
        if trains and not research_only:
            if card["licence"]["commercial_use"] in NOT_TRAINABLE:
                problems.append(f"{tag}: licence ({card['licence']['commercial_use']}) does not permit training "
                                f"a shipped model")
            if card["licence"]["commercial_use"] == "subset" and (not subset or subset in EVAL_ONLY_SUBSETS):
                problems.append(f"{tag}: only a commercial subset may be trained on; name it in 'subset'")
    hold = record.get("holdout")
    if hold:
        root = repo_root or manifests_dir.parents[1]
        lock_path = root / hold.get("lock", "")
        if not lock_path.is_file():
            problems.append(f"holdout lock {hold.get('lock')} not found")
        else:
            lock = json.loads(lock_path.read_text())
            if lock["digest"] != hold.get("digest"):
                problems.append("holdout digest differs from its lock (holdout membership changed)")
        if set(hold.get("used_for", [])) - {"final_eval"}:
            problems.append("a holdout may only be used for final_eval")
    return problems


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Validate a training-run record")
    p.add_argument("record")
    args = p.parse_args(argv)
    problems = validate(json.loads(Path(args.record).read_text()))
    for prob in problems:
        print("PROBLEM:", prob)
    print("OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
