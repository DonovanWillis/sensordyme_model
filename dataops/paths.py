"""Where SensorDyme's training/evaluation data lives on this machine (outside git).

One root, chosen by ``SENSORDYME_DATA_ROOT`` (default ``~/SensorDyme-Data``).
Moving the whole store to an external SSD later is: copy the tree, then change
the environment variable. Nothing else in the repo hard-codes a data path.

Layout (docs/datasets/STORAGE.md explains each choice):

    raw/<dataset>/<version>/        originals exactly as downloaded; write-once (chmod a-w after verify)
    downloads/                      in-flight ``*.part`` files (resumable) + their ``.json`` sidecars
    processed/<dataset>/<version>/  derived formats (COCO json, YOLO txt, crops), always regenerable
    annotations/<dataset>/<version>/ human labels we own (Label Studio exports, review decisions)
    hard-negatives/                 mined device failures; mode 0700/0600; never leaves the machine
    training/ validation/ testing/  split views (lists / symlink farms) per dataset version
    models/                         checkpoints and exported weights under evaluation
    evaluation/                     prediction files, FiftyOne evaluations, reports
    manifests/                      dataset manifests (full file lists) + READY-* markers
    metadata/                       upstream metadata CSV/JSON (class lists, licences, attribution)
    logs/                           download / processing logs
    tools/                          tool virtualenvs (FiftyOne, Label Studio) and their state

``testing/`` holds the fixed, hash-listed holdout. Nothing writes to it except
``dataops.splits.freeze_holdout``.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "SENSORDYME_DATA_ROOT"
DEFAULT_ROOT = "~/SensorDyme-Data"

SUBDIRS = (
    "raw", "downloads", "processed", "annotations", "hard-negatives", "training", "validation",
    "testing", "models", "evaluation", "manifests", "metadata", "logs", "tools",
)
#: Directories that may hold identifiable footage from real homes: owner-only.
PRIVATE_SUBDIRS = ("hard-negatives", "annotations")


def data_root() -> Path:
    """The configured data root (not created)."""
    return Path(os.environ.get(ENV_VAR) or DEFAULT_ROOT).expanduser().resolve()


def sub(name: str, *parts: str) -> Path:
    """A path under one of the fixed top-level directories."""
    if name not in SUBDIRS:
        raise ValueError(f"{name!r} is not one of {SUBDIRS}")
    return data_root().joinpath(name, *parts)


def raw(dataset: str, version: str) -> Path:
    return sub("raw", dataset, version)


def processed(dataset: str, version: str) -> Path:
    return sub("processed", dataset, version)


def manifests() -> Path:
    return sub("manifests")


def ensure_layout(root: Path | None = None) -> Path:
    """Create the tree (idempotent). Private directories get mode 0700."""
    base = root or data_root()
    base.mkdir(parents=True, exist_ok=True)
    for name in SUBDIRS:
        path = base / name
        path.mkdir(exist_ok=True)
        if name in PRIVATE_SUBDIRS:
            path.chmod(0o700)
    return base


def relative(path: Path) -> str:
    """A path as stored in manifests: relative to the root, never absolute (the repo is public)."""
    return Path(path).resolve().relative_to(data_root()).as_posix()


if __name__ == "__main__":
    print(ensure_layout())
