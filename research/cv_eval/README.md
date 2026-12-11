# research/cv_eval: image-level CV evaluation (detector, Grounding DINO, pose)

Research code. Nothing here runs on the Pi, and nothing here is event-level:
every number is per image or per box/keypoint. Results and method:
`docs/research/DETECTOR_BASELINE_2026-12.md`.

Why not `evaluation/`: that harness scores **events** in annotated video
(`evaluation/metrics.py`: caught events, false alarms per hour). Box AP and
keypoint OKS on still photos are a different question, so they live here and
write their own small JSON summaries to `research/cv_eval/results/`.

## Environments

| venv | what | used by |
|---|---|---|
| `.venv` (device venv: mediapipe 0.10.18) | MediaPipe Pose | `pose_mediapipe run` |
| `$DATA/tools/cveval-venv` | onnxruntime, onnx, pycocotools, supervision, pytest | detector, scoring, cross-checks |
| `$DATA/tools/gdino-venv` | torch, transformers | Grounding DINO only |

`$DATA` = `SENSORDYME_DATA_ROOT` (default `~/SensorDyme-Data`). Heavy packages
(torch, transformers) never go into the device venv; supervision is never a Pi
dependency.

```sh
uv venv --python 3.11 $DATA/tools/cveval-venv
uv pip install --python $DATA/tools/cveval-venv/bin/python "numpy<2" onnxruntime onnx pycocotools \
    supervision pillow psutil opencv-python-headless pytest pytest-timeout
uv venv --python 3.11 $DATA/tools/gdino-venv
uv pip install --python $DATA/tools/gdino-venv/bin/python "numpy<2" torch transformers pillow psutil pycocotools
# Grounding DINO weights, once (Apache-2.0; pinned revision), then everything runs offline:
$DATA/tools/gdino-venv/bin/python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('IDEA-Research/grounding-dino-tiny', revision='a2bb814dd30d776dcf7e30523b00659f4f141c71', \
  local_dir='$DATA/models/grounding-dino-tiny/a2bb814', allow_patterns=['*.json','*.txt','model.safetensors'])"
```

## Data

Read-only: the dataset engineer's manifests (`$DATA/manifests/coco2017-val.json`,
`openimages-v7-sd-subset-v1.json`) and `raw/`, `processed/`. COCO is restricted
to the product-usable images (`commercial_safe` + `commercial_eval_only` =
1525 of 5000); ground truth for that subset is derived once into
`$DATA/evaluation/gt/`. Predictions go to `$DATA/evaluation/<run>/` in COCO
results format (`results*.json`) with a `run_record.json` (model + sha256,
dataset card + list digest, thresholds, machine, code revision) and
`timing.json`, so the FiftyOne / hard-negative tooling can load them.

## Commands (repo root)

```sh
T=$DATA/tools/cveval-venv/bin/python; G=$DATA/tools/gdino-venv/bin/python; P=.venv/bin/python
R=research/cv_eval/results

# 1. Detector baseline (float ONNX on Mac CPU; device preprocessing + the device's own decoders)
$T -m research.cv_eval.detect_damo --dataset coco --run damo-t-coco-val2017-commercial --threads 4
$T -m research.cv_eval.detect_damo --dataset oi   --run damo-t-oi7-sd-v1 --threads 4
for d in legacy reference; do
  $T -m research.cv_eval.evaluate --dataset coco --coco80 \
     --results damo-t-coco-val2017-commercial/results_$d.json --out $R/damo_t_coco_$d.json
  $T -m research.cv_eval.evaluate --dataset oi \
     --results damo-t-oi7-sd-v1/results_$d.json --out $R/damo_t_oi_$d.json
done
$T -m research.cv_eval.sv_crosscheck --results damo-t-coco-val2017-commercial/results_legacy.json \
   --out $R/sv_crosscheck_damo_t_coco_legacy.json
$T -m research.cv_eval.bench_latency --images 200 --threads 1 4 0 --out $R/damo_t_mac_cpu_latency.json

# 2. Grounding DINO (local, MPS) + as a second-stage verifier
$G -m research.cv_eval.gdino --dataset coco     --run gdino-tiny-coco-val2017-commercial --device mps
$G -m research.cv_eval.gdino --dataset oi-extra --run gdino-tiny-oi7-extra --device mps
$G -m research.cv_eval.gdino --dataset coco     --run gdino-tiny-coco-cpu-latency --device cpu --limit 40
$T -m research.cv_eval.evaluate --dataset coco --results gdino-tiny-coco-val2017-commercial/results.json \
   --out $R/gdino_tiny_coco.json
$T -m research.cv_eval.evaluate --dataset oi --classes extra:door extra:window extra:stairs \
   --thresholds 0.25 0.35 --image-ids gdino-tiny-oi7-extra/image_ids.json \
   --results gdino-tiny-oi7-extra/results.json --out $R/gdino_tiny_oi_extra.json
for d in legacy reference; do $T -m research.cv_eval.verifier --detector damo-t-coco-val2017-commercial/results_$d.json \
   --verifier gdino-tiny-coco-val2017-commercial/results.json --out $R/verifier_gdino_on_damo_$d.json; done

# 3. Pose
$P -m research.cv_eval.pose_mediapipe run   --run mediapipe-pose-coco-val2017-single
$T -m research.cv_eval.pose_mediapipe score --run mediapipe-pose-coco-val2017-single \
   --out $R/mediapipe_pose_coco_single.json

# Tests (metric code; the pycocotools comparisons run where pycocotools is installed)
$T -m pytest -q -p no:cacheprovider tests/test_cv_eval_metrics.py tests/test_cv_eval_gdino.py
```

## Metric implementations, three of them

* `metrics.py`: numpy COCO protocol (box AP, OKS AP, operating-point P/R),
  needed because the device venv has no pycocotools and pycocotools has no
  "precision/recall at conf 0.25". Tests compare it with pycocotools on random
  data to 1e-9.
* pycocotools: the reference; `evaluate.py` runs both and records the largest
  per-class disagreement in every report (`max_abs_diff_ours_vs_pycocotools`).
* supervision `MeanAveragePrecision`: a third, independent check
  (`sv_crosscheck.py`).

## Supervision: where it helps, where it must not go

Useful (research venv only): an independent mAP cross-check; quick box/label
overlays when debugging a single image (`sv.BoxAnnotator`, `sv.LabelAnnotator`
on a `Detections.from_...`); conversion between COCO / YOLO / Pascal VOC
(`sv.DetectionDataset.from_coco(...).as_yolo(...)`). Not useful: anything on
the device. It is not in `requirements-device.txt`, adds opencv/matplotlib/scipy
weight, and the Pi's decode/NMS path is `core/accel.py`, which the evaluation
here calls directly so the numbers are about the shipped code.
