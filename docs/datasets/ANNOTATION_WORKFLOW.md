# Curation, annotation, hard negatives, splits: the local workflow

Everything runs on one machine. Nothing is uploaded. The code is in `dataops/` and the
data is under `$SENSORDYME_DATA_ROOT` (`docs/datasets/STORAGE.md`).

## 1. Tool choice

| Tool | Licence / cost | Runs here? | Evidence | Verdict |
|---|---|---|---|---|
| **Label Studio** (Community) | Apache-2.0, free | **yes**: `uv pip install label-studio` (1.23.2) in `tools/labelstudio-venv`, SQLite, no Docker. Started in 4.2 s, smoke test passed (§3) | serves images in place from the data root (`LABEL_STUDIO_LOCAL_FILES_*`); boxes, polygons, keypoints, video timelines; keeps model **predictions** separate from human **annotations** in its export. The repo already uses it (`scripts/import_state_farm_labelstudio.py`) | **chosen** |
| CVAT | MIT, free self-hosted | **no** | the official self-hosted install is `docker compose`; Docker, colima and podman are absent on this machine (`which docker` finds nothing). CVAT's stack (Postgres, Redis, ClickHouse, OPA, Traefik and workers) wants about 8 GB RAM, half of this 16 GB Mac, which other jobs share | best for large video tracking work; revisit on a Linux box with Docker |
| Roboflow | hosted SaaS; free tier makes projects public, private needs a paid plan | n/a | annotation needs uploading images to Roboflow's cloud | **rejected**: footage from homes and cars must not leave the machine (`docs/PRIVACY.md`). Acceptable only for public, commercially licensed images, and even then it adds nothing over Label Studio |
| FiftyOne (curation, not labelling) | Apache-2.0 | **yes**: 1.22.1 in `tools/fiftyone-venv`, embedded MongoDB, App optional | `evaluate_detections`, views over FP/FN, tags | **chosen for curation**. `FIFTYONE_DO_NOT_TRACK=true` is forced, because FiftyOne sends usage analytics by default |

## 2. One-time setup

```sh
export SENSORDYME_DATA_ROOT=~/SensorDyme-Data           # optional (default)
PY=.venv/bin/python                                      # project venv (stdlib + PIL + numpy)
$PY -m dataops.paths                                     # create the layout
T=$SENSORDYME_DATA_ROOT/tools
uv venv --python 3.11 $T/fiftyone-venv    && uv pip install --python $T/fiftyone-venv/bin/python fiftyone
uv venv --python 3.11 $T/labelstudio-venv && uv pip install --python $T/labelstudio-venv/bin/python label-studio
uv venv --python 3.11 $T/infer-venv       && uv pip install --python $T/infer-venv/bin/python onnx onnxruntime numpy pillow opencv-python-headless pyyaml
```

## 3. End-to-end command sequence

```sh
# acquire (idempotent, space-guarded, verified; writes manifests and READY-* markers)
$PY -m dataops.coco all
$PY -m dataops.openimages all
$PY -m dataops.freeze coco2017-val --fraction 0.2              # frozen holdout (hash list)
$PY -m dataops.freeze openimages-v7-sd-subset-v1 --fraction 0.2
$PY -m dataops.manifest coco2017-val                           # re-hash everything vs the card

# predictions in COCO results format (DAMO-YOLO-T float ONNX, CPU)
$T/infer-venv/bin/python -m dataops.predict_coco --limit 50 --out evaluation/damo_t_coco_val50.json

# curate: evaluate + FP / FN / low-confidence / duplicate lists + Label Studio tasks
PYTHONPATH=. $T/fiftyone-venv/bin/python -m dataops.fo_curate \
  --images raw/coco2017/2017/val2017 --gt processed/coco2017/val/instances_val2017_commercial.json \
  --predictions evaluation/damo_t_coco_val50.json --run coco-val50-damo-t      # add --app to inspect

# annotate (human): local Label Studio, then import evaluation/fiftyone/<run>/labelstudio_tasks.json
$PY -m dataops.labelstudio serve           # http://127.0.0.1:8093; credentials in tools/labelstudio-data/
$PY -m dataops.labelstudio to-coco export.json --dataset coco2017-val-review --version v1
# headless round trip used as the smoke test:
$PY -m dataops.labelstudio smoke
```

**Smoke test results (2026-12-10).** All steps ran headless.

* DAMO-YOLO-T ran on 50 commercial-safe COCO val images in 3.9 s and produced 914 detections
  (score floor 0.05). Model sha256 `02d7ef7f…6657`.
* FiftyOne took 9 s. On 50 samples: mAP@[.5:.95] 0.495 (person and cell phone only),
  TP 245, FP 669 (most are below the product threshold because the floor is 0.05), FN 18.
  Review list: 6 confident FPs (score >= 0.5), 18 FNs, 121 low-confidence boxes in [0.25, 0.5),
  and 9 duplicate pairs. It wrote `report.json`, `review.jsonl` and `labelstudio_tasks.json`.
* Label Studio started in 4.2 s. It created a project, registered the image folder as local
  storage (never synced), imported 5 tasks and served one image (116,766 bytes) from the data
  root. One scripted annotation stood in for a human. The export was converted to COCO with
  1 image and 1 box; the 4 tasks without human annotation were dropped. The result was written
  to `annotations/labelstudio-smoke/<version>`, then the project was deleted and the server stopped.

**Never ground truth from the model.** `labelstudio.to_coco` reads only `annotations`
(human submissions) and never `predictions`. Cancelled annotations are dropped. Each image
records `label_source: human` and a hashed annotator. Annotation versions are immutable.

## 4. Hard-negative mining (`dataops/hardneg.py`)

The input is device frames as JSONL. The fields are the ones the device already records:
`core/dataset.py` `Sample` (session, model_version, image, detections), `core/detections.py`
`Detection` (label, confidence, box, track_id), `core/events.py` `Event` (type, event_id,
confidence) and the app's review labels (`core.dataset.REVIEW_LABELS`: false_positive, missed, ...).
The full schema is in the module docstring.

```sh
$PY -m dataops.hardneg mine --predictions frames.jsonl [--gt gt.jsonl] [--outcomes reviews.jsonl] \
    [--image-root <capture dir>] --run 2026-12-home-pilot
# human review in Label Studio (queue -> labelstudio_tasks.json; model boxes ride as predictions)
$PY -m dataops.hardneg apply --queue 2026-12-home-pilot --decisions decisions.jsonl --dataset hn-home --version v1
```

* **Categories:** fp_person, fp_fall, missed_fall, wrong_class, duplicate_detection, id_switch
  (ground-truth track continuity, or a heuristic when there is no ground truth), false_security_alert,
  low_confidence, poor_lighting (luma mean/std), occlusion (border truncation or person-person overlap),
  missed_detection.
* **Context:** each candidate keeps the frame id, the +-`window` neighbouring frame ids, event_id,
  model_version, timestamp, session and module. Frames are referenced, never copied.
* **Privacy:** only allow-listed fields survive ingest (in the test, face landmarks and an owner
  email are dropped). The device id becomes an HMAC-SHA256 with a per-machine salt
  (`hard-negatives/.salt`, 0600). Everything is written 0600 in 0700 directories.
* **Labels:** `apply` accepts only `decision: approved`, `source: human` and a named reviewer.
  A label identical to the model's own boxes is refused unless the reviewer sets
  `confirmed_model_output: true`. Output is a **new** immutable version with a sha256-stamped
  `dataset.json` (licence class `own_collection`).

Tests: `tests/test_dataops_hardneg.py` (6 tests, synthetic frames, every category).

## 5. Leakage-safe splits (`dataops/splits.py`)

* The split unit is a connected group. Records are linked if they share a subject, video,
  camera, scene, session or device, if they are within `adjacent_s` (10 s) on the same source
  (so adjacent frames can never straddle a split), if their sha256 is identical, or if their
  dHash is within 4 bits.
* The holdout is selected once by whole groups, then frozen as a **sha256 list + digest**.
  Locks are committed in `dataops/holdouts/` and copied to `testing/`: COCO val 1,000 images,
  digest `b7d6f479…`; OI subset 2,070 images grouped by Flickr author, digest `7d65b1a4…`.
  Re-freezing under the same name with different members is refused. An edited lock fails its digest.
* `assign` puts every group touching the lock in `holdout`, whatever the seed or new data.
  `check` reports any group, adjacent pair, duplicate or frozen member that crosses splits,
  and frozen files that disappeared.

Tests: `tests/test_dataops_splits.py`. They prove no subject, video, camera, scene, adjacent
frame, exact duplicate or re-encode crosses splits over 8 seeds; that a hand-made leak is
caught; that the holdout survives new data and a new seed; and that tampering is detected.

## 6. Dataset manifests and training-run records

* `dataops/manifests/<name>-<version>.json` (committed) holds the sources and their checksums,
  the licence (dataset and per-image policy), attribution, annotation format, class mapping,
  splits, subsets with id digests, and `files.list_sha256`. The data-side copy adds the
  per-file list (sha256, bytes, per-image licence and author). `python -m dataops.manifest <name-version>`
  re-verifies it.
* Training runs: `dataops/run_record.py` (`sensordyme.training_run/1`). A record names every
  dataset as name + version + `list_sha256` (+ subset and its id digest), what it was used for,
  and the holdout lock digest. `validate` refuses unknown or changed data, training on a dataset
  or subset whose licence does not allow it (unless `purpose: research, ships: false`), and any
  holdout use other than `final_eval`.
