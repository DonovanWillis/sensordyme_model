# Dataset storage: architecture and report

Measured 2026-12-10 on the development Mac (Apple M5, 16 GB RAM, internal APFS disk,
994.6 GB). All figures are decimal GB unless marked GiB.

## 1. Where data lives

One root outside git, chosen by `SENSORDYME_DATA_ROOT` (default `~/SensorDyme-Data`),
resolved only in `dataops/paths.py`. To move to an external SSD: copy the tree
(`rsync -a`), then set the variable. Nothing else names a data path. Manifests and
logs store paths **relative to the root**, so they survive the move.

| Directory | Holds | Rules |
|---|---|---|
| `raw/<dataset>/<version>/` | originals exactly as downloaded (archives, extracted images, upstream CSV/JSON metadata) | write-once: files are `chmod a-w` after verification; never edited |
| `downloads/` | in-flight `*.part` files | resumable with HTTP Range; moved to `raw/` only after verification |
| `processed/<dataset>/<version>/` | derived formats: filtered COCO json, YOLO txt, id lists, attribution CSV, selection summaries | always regenerable from `raw/` + code |
| `annotations/<dataset>/<version>/` | human labels we own (Label Studio exports converted to COCO) | 0700; a version is never overwritten |
| `hard-negatives/` | mined device mistakes: review queues, approved hard-negative datasets, the device-id salt | 0700 dirs, 0600 files; never leaves the machine |
| `training/`, `validation/` | split views (lists / symlink farms) per dataset version | regenerated from records + lock |
| `testing/` | copies of the frozen holdout locks (hash lists) | only `dataops.splits.freeze_holdout` writes here |
| `models/` | checkpoints under evaluation (e.g. DAMO-YOLO-T ONNX, Apache-2.0) | |
| `evaluation/` | prediction files, FiftyOne reports, review lists, the State Farm audit | |
| `manifests/` | full dataset manifests (card + per-file list), split records, `READY-*` markers | |
| `metadata/` | reserved for derived cross-dataset metadata | see note |
| `logs/` | `download.jsonl` (one JSON line per action), Label Studio logs | |
| `tools/` | tool venvs (`fiftyone-venv`, `labelstudio-venv`, `infer-venv`), the FiftyOne DB, Label Studio data | |

**Adaptation (and why):** upstream metadata (Open Images CSVs, the COCO json) are
*originals*, so they sit in `raw/` with the images and are checksummed and made read-only
there, not in `metadata/`. `metadata/` stays for metadata we derive. Tools get three venvs, not one:
FiftyOne and Label Studio pin conflicting Django/pydantic/Mongo stacks, and the ONNX
inference venv (`onnx`, `onnxruntime`) keeps the project `.venv` from growing.

## 2. Safeguards (`dataops/download.py`)

* **Reserve.** At least 100 GB free at all times (`SENSORDYME_DATA_RESERVE_GB`).
  Before a job starts, its *projected peak* (bytes left to download + extraction factor x
  size + declared processing bytes) must fit in the headroom above the reserve, or it is
  refused and logged (`refused`).
* **During download.** Free space is re-checked every 256 MB (Open Images: every 500
  images). If it drops below the reserve, the job stops (`abort_space`), keeps its
  `.part` for a resume, and raises `InsufficientSpaceError`.
* **Resumable.** A `Range` request on rerun; a server that answers 200 instead of 206
  restarts the file instead of appending garbage.
* **Verified.** Size vs Content-Length; published checksums where they exist (sha256 /
  md5 / sha1); every zip member CRC; for Open Images every image's md5 equals its S3 ETag.
  Only then does the file move into `raw/`. Extraction refuses absolute paths, `..`, and
  symlinks (zip-slip), and checks the uncompressed size against the reserve.
* **Clean abort.** Ctrl-C or an error never leaves a half-written file in `raw/`.

Tests: `tests/test_dataops_storage.py` (refusal, mid-download abort + Range resume,
Range-ignoring server, checksum mismatch, corrupt zip, zip-slip, read-only raw).

## 3. Disk usage

| | Before (start of work) | After |
|---|---|---|
| Free on `/` (`df -k`) | 570.6 GB (531 GiB) | 563.1 GB (524 GiB) |
| `~/SensorDyme-Data` | did not exist | 6.8 GiB |

The 7.5 GB drop in free space is the data root (6.8 GiB = 7.3 GB) plus the uv package
cache. Other jobs were running at the same time.

Data root breakdown (after):

| Path | Size | Content |
|---|---|---|
| `raw/coco2017` | 1.8 GiB | `val2017.zip` 815.6 MB + `annotations_trainval2017.zip` 252.9 MB + 5,000 extracted images + 3 val jsons |
| `raw/openimages-v7` | 3.1 GiB | 10,350 images (2.97 GB) + 8 official metadata files (~300 MB) |
| `processed/` | 74 MiB | COCO/YOLO conversions, id lists, attribution |
| `models/` | 96 MiB | DAMO-YOLO-T (Hailo zoo 2022-12-19 zip + ONNX) |
| `manifests/` | 9.5 MiB | full file lists + split records |
| `tools/` | 1.7 GiB | fiftyone-venv 829 MiB, labelstudio-venv 736 MiB, infer-venv 220 MiB |

### Existing data in the repo: `data/state_farm` (audited in place, not copied)

`python -m dataops.audit_state_farm --path <repo>/data/state_farm --hash` (read-only;
the report goes to `evaluation/state_farm_audit.json`):

| Component | Bytes | Note |
|---|---|---|
| `imgs.zip` | 4.29 GB | 22,424 `train/` + 79,726 `test/` members (test is unlabelled, never extracted) |
| `train/c0..c9` | 951 MB | 22,424 images extracted from the zip |
| `dataset/{train,val}` | 951 MB | **a second full copy, not hard links** (`prepare_state_farm.py` hard-links on NTFS; on this Mac it fell back to copy) |
| CSVs | 1.0 MB | `driver_imgs_list.csv`, `train_manifest.csv`, `val_manifest.csv` |
| **Total** | **6.20 GB (5.9 GiB)** | |

* Classes c0..c9: 2,489 / 2,267 / 2,317 / 2,346 / 2,326 / 2,312 / 2,325 / 2,002 / 1,911 / 2,129.
  26 subjects, and every subject has all 10 classes.
* Splits: 20 train subjects (16,810 images), 6 val subjects (p002, p012, p014, p015, p016, p021;
  5,614 images). **The two splits share no subjects.** This is `prepare_state_farm.py`'s
  per-driver split.
* Exact duplicates (sha256) inside `train/`: **0**. Near-duplicates are inherent, because each
  driver is photographed in bursts. That is why the split is per subject.
* Users: `benchmarks/accuracy_state_farm.py` (detector and face availability baselines,
  `--split val` by default, `make accuracy-dataset`), `scripts/prepare_state_farm.py`
  (the split and copy), and `scripts/import_state_farm_labelstudio.py` (Label Studio import).
  The CI workflow and `docs/DATASET_COLLECTION.md` reference these. Nothing in `evaluation/` or
  `research/` reads it.
* **Licence: competition-only.** The Kaggle rules say "Participants must use the Data solely
  for the purpose and duration of the Competition" and prohibit redistribution. This was
  read from the archived rules text; the live rules page needs a logged-in browser.
  The licence class is `research_only`. It must not train, tune or certify a shipped model
  without State Farm's written permission. The existing benchmark numbers are internal
  regression signals only.
* Reclaimable: deleting `dataset/` and recreating it as hard links (APFS supports them) saves
  0.95 GB. Deleting `train/` and reading from the zip saves another 0.95 GB. I changed neither,
  because the data belongs to the main checkout.

## 4. Projected requirements

| Candidate | Size | Status |
|---|---|---|
| COCO 2017 val + annotations | 1.8 GiB | **done** |
| Open Images V7 val+test subset (`sd-subset-v1`) | 3.1 GiB | **done** |
| COCO train2017 (commercial-safe ~26% of 118k) | 18 GB archive + 18 GB extracted, peak ~38 GB | deferred: train only if fine-tuning is scheduled. The archive must be kept for verification, so the peak is about 2x |
| Open Images V7 *train* subset (same classes, capped ~50k imgs) | ~15 GB | deferred: only for a fine-tune run |
| CAUCAFall (CC BY 4.0, ~100 videos) | < 5 GB (UNVERIFIED) | candidate; needs a consent/provenance read |
| Own consented recordings (`docs/DATASET_COLLECTION.md`) | ~50-200 GB/yr at 720p clips | the main future growth |
| Hard negatives from devices | ~1-5 GB/yr (frames only, bounded) | |
| Tools + checkpoints + evaluation | ~5 GB | |

**Capacity:** 563 GB free - 100 GB reserve = **~463 GB of headroom**. The data root reports
463.1 GB (`python -m dataops.download space`). Even the full deferred list (~80 GB) leaves
more than 380 GB. Revisit the reserve, or move the data root to an external SSD, once own
recordings exceed about 200 GB.
