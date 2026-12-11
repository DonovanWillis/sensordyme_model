# Detector, open-vocabulary verifier and pose baselines (2026-12)

Image-level baselines for the perception models SensorDyme ships, measured
on public data on a Mac. **Every number here is image-level (boxes or
keypoints on still photos), not event-level.** None of them says how often a
device alerts correctly. The event harness in `evaluation/` answers that, on
annotated video.

Code and exact commands: `research/cv_eval/` (README). Small JSON summaries:
`research/cv_eval/results/`. Per-run predictions (COCO results format) and run
records (model sha256, dataset card and list digest, thresholds, machine, code
revision) live in the data root under `evaluation/<run>/`. They are not in the
repo because they derive from licensed images.

## TL;DR

All results below are image-level, on public photos, on a Mac.

* **Shipped detector (DAMO-YOLO-T, float ONNX surrogate, shipped legacy decoder),
  COCO val2017 product-usable subset:** mAP50 **0.525**, mAP50-95 **0.239** over
  28 SensorDyme classes. Person AP50 **0.660** / AP50-95 0.281, P/R **0.52/0.69 @0.25**,
  **0.87/0.54 @0.50** (the product's person gate). Pooled over the 28 classes:
  P/R **0.40/0.62 @0.25**.
* **The shipped decoder costs a lot.** With the reference decoder (anchor offset 0
  plus multilabel), the same heads score COCO-80 AP50-95 **0.444** instead of
  **0.234**, and person AP50 0.812 instead of 0.660. The +0.5-cell anchor shift
  is the main cause. This is not yet validated on the Pi.
* **Open Images subset (COCO-style, verified images):** mAP50 0.702 / mAP50-95
  0.386 with legacy, 0.743 / 0.604 with reference.
* **Grounding DINO tiny, local on MPS:** ~1.2 s per image, 0.76 GB RSS plus 5.4 GB
  GPU memory. On CPU, ~1.8 s and 4 GB. Zero-shot COCO mAP50-95 0.472 (above both
  DAMO decoders), but dining table is poor. Door / window / stairs AP50
  0.54 / 0.41 / 0.52, which the fixed detector cannot produce at all.
* **As a verifier** of detector boxes near 0.25 (tuned on half of COCO, tested on
  the other half): it removes **33–56% of false positives** for **0.2–1.0 recall
  points** lost, which is 3–5 recall points better than just raising the
  threshold. Verdict: **optional, Mac-side, per-event, user-authorised; never
  on the Pi, never suppressing safety alerts; fix the decoder first.** There is
  no Hailo path.
* **MediaPipe Pose on COCO single-person photos (278):** OKS AP **0.344** on full
  images (0.393 on GT crops). There is **no pose in 28% of photos**. Fall-relevant
  keypoints are located 64% of the time (82% for hips when a pose is returned).
* **Metrics** were checked three ways (own numpy, pycocotools, supervision),
  which agree to ≤1e-8.

## 1. What was measured, on what

| Item | Value |
|---|---|
| Machine | Apple M5, 10 cores, 16 GB, macOS (Darwin 25.6). **Shared**: other agents' test suites ran at the same time (load average 7–32). Latency is therefore an upper bound; see §5 |
| COCO | val2017, **only the product-usable images**: `commercial_safe` (1279) + `commercial_eval_only` (246, NoDerivs: measure only) = **1525 of 5000** images, all their annotations (dataset card `coco2017-val`, list sha256 `ad5bb383…`). The 3475 non-commercial images were not used |
| Open Images | `openimages-v7-sd-subset-v1` (10350 images, CC BY 2.0 only, list sha256 `e72e2342…`), mapped classes from the dataset card. Each class is scored **only on images where it was verified** (boxed, or human-verified absent), because Open Images is not exhaustively labelled. Group-of boxes are COCO crowd regions |
| Detector | `damo_yolo_tinynasl20_t_coco80`: the Hailo Model Zoo float ONNX (2022-12-19, sha256 `02d7ef7f…`), the source the shipping `.hef` (sha256 `e69136d3…`) was compiled from. The graph is cut at the six head nodes the Model Zoo compiles |
| Detector backend | onnxruntime 1.32 CPU, float32. **This is not the INT8 `.hef` on a Hailo-8L.** Quantisation loss is not measured here |
| Pre/post-processing | The device's own: `core/accel.py` letterbox (cv2, pad 114, BGR→RGB) and `HailoYOLO._decode_raw`, called directly. Both decoders were run: **legacy** (shipped today, `accelerator.yolo_decoder: legacy`) and **reference** (the candidate fix: anchor offset 0 plus multilabel, as in DAMO-YOLO upstream) |
| Metrics | COCO protocol (101-point AP, IoU .50:.95, maxDets 100, area "all"). Operating points are precision/recall at one confidence with IoU ≥ 0.50, greedy COCO matching, crowd matches neither TP nor FP |
| Metric validation | Three implementations agree. pycocotools vs `research/cv_eval/metrics.py`: max per-class difference **0.0** on the real COCO runs, ≤1e-9 on random tests. supervision 0.33.2 `MeanAveragePrecision`: mAP50 0.525238 vs 0.525238, max per-class difference 1e-8 (legacy run) |
| "Overall" | Mean over the 28 SensorDyme classes (the dataset card's product classes plus laptop), unless a row says COCO-80. "Pooled" P/R sums TP/FP/FN over those classes, so person dominates it |

## 2. Detector baseline: DAMO-YOLO-T on COCO val2017 (product-usable 1525 images)

### 2.1 Overall

| Decoder | mAP50 (28 SD classes) | mAP50-95 (28) | COCO-80 AP50-95 | COCO-80 AP50 | Pooled P @0.25 | Pooled R @0.25 | Macro P @0.25 | Macro R @0.25 |
|---|---|---|---|---|---|---|---|---|
| **legacy (shipped)** | **0.525** | **0.239** | 0.234 | 0.527 | 0.403 | 0.621 | 0.400 | 0.592 |
| reference (candidate) | 0.601 | 0.426 | **0.444** | 0.619 | 0.489 | 0.731 | 0.425 | 0.672 |

*Float ONNX, Mac CPU, COCO val2017 commercial+eval-only subset, image-level.*

Sanity check of the pipeline: with the reference decoder, COCO-80 AP50-95 is
0.444 on this subset. DAMO-YOLO's published figure for TinyNAS-L20-T is
about 0.42 to 0.44 on the full val2017, so preprocessing, head extraction and
metrics reproduce the model. With the **shipped legacy decoder, AP50-95 falls
to 0.234 (−0.21) and AP50 to 0.527 (−0.09)**. The +0.5-cell anchor offset
shifts every box by half a stride (4/8/16 px in letterbox pixels), and strict
IoU thresholds punish that heavily. This is the open question in
`docs/ACCELERATOR.md` ("anchor offset"), now measured on COCO. It agrees in
direction with the Open Images numbers already in `core/model_registry.yaml`.
The fix is still **not validated on the Pi** (see §8).

### 2.2 Per class (legacy = shipped; reference = candidate)

*COCO val2017 product-usable subset (1525 images), image-level. P/R at IoU 0.50.
DAMO = float ONNX on Mac CPU with the device's preprocessing and decoders.
GDINO-T = Grounding DINO tiny, zero-shot, with the 28 class names as one prompt (§4).
A GDINO score of 0.25 does not mean the same thing as a DAMO score of 0.25, so
GDINO's P/R columns are left out of this table (they are in `gdino_tiny_coco.json`).*

| Class | GT boxes | Legacy AP50 | Legacy AP50-95 | Legacy P@0.25 | Legacy R@0.25 | Ref AP50 | Ref AP50-95 | Ref P@0.25 | Ref R@0.25 | GDINO-T AP50 | GDINO-T AP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **person** | 3268 | 0.660 | 0.281 | 0.523 | 0.694 | 0.812 | 0.561 | 0.674 | 0.819 | 0.858 | 0.642 |
| chair | 583 | 0.395 | 0.153 | 0.291 | 0.523 | 0.481 | 0.290 | 0.340 | 0.602 | 0.442 | 0.307 |
| couch | 72 | 0.738 | 0.432 | 0.397 | 0.806 | 0.746 | 0.628 | 0.364 | 0.819 | 0.660 | 0.575 |
| bed | 47 | 0.636 | 0.342 | 0.508 | 0.638 | 0.719 | 0.449 | 0.522 | 0.745 | 0.632 | 0.453 |
| dining table | 225 | 0.481 | 0.285 | 0.320 | 0.622 | 0.494 | 0.351 | 0.321 | 0.636 | 0.150 | 0.106 |
| bottle | 308 | 0.385 | 0.111 | 0.278 | 0.477 | 0.507 | 0.332 | 0.357 | 0.591 | 0.548 | 0.418 |
| cup | 273 | 0.493 | 0.205 | 0.269 | 0.582 | 0.576 | 0.424 | 0.321 | 0.681 | 0.661 | 0.514 |
| wine glass | 122 | 0.340 | 0.144 | 0.364 | 0.385 | 0.444 | 0.293 | 0.445 | 0.500 | 0.622 | 0.420 |
| cell phone | 78 | 0.398 | 0.139 | 0.281 | 0.500 | 0.494 | 0.315 | 0.320 | 0.615 | 0.523 | 0.371 |
| handbag | 160 | 0.244 | 0.075 | 0.211 | 0.350 | 0.285 | 0.162 | 0.215 | 0.400 | 0.307 | 0.189 |
| backpack | 122 | 0.214 | 0.067 | 0.225 | 0.320 | 0.270 | 0.144 | 0.237 | 0.402 | 0.418 | 0.220 |
| suitcase | 102 | 0.685 | 0.274 | 0.517 | 0.735 | 0.718 | 0.488 | 0.503 | 0.765 | 0.756 | 0.557 |
| knife | 124 | 0.216 | 0.084 | 0.250 | 0.306 | 0.279 | 0.184 | 0.265 | 0.403 | 0.380 | 0.248 |
| scissors | 10 | 0.263 | 0.113 | 0.429 | 0.300 | 0.262 | 0.153 | 0.375 | 0.300 | 0.280 | 0.226 |
| dog | 72 | 0.664 | 0.342 | 0.570 | 0.681 | 0.719 | 0.588 | 0.525 | 0.736 | 0.772 | 0.673 |
| cat | 57 | 0.882 | 0.466 | 0.742 | 0.860 | 0.939 | 0.729 | 0.646 | 0.930 | 0.913 | 0.770 |
| tv | 86 | 0.685 | 0.318 | 0.441 | 0.733 | 0.772 | 0.620 | 0.467 | 0.814 | 0.863 | 0.664 |
| laptop | 95 | 0.642 | 0.315 | 0.516 | 0.674 | 0.681 | 0.508 | 0.447 | 0.716 | 0.841 | 0.664 |
| remote | 62 | 0.328 | 0.123 | 0.280 | 0.484 | 0.470 | 0.322 | 0.339 | 0.613 | 0.453 | 0.355 |
| teddy bear | 39 | 0.722 | 0.361 | 0.463 | 0.795 | 0.765 | 0.548 | 0.486 | 0.872 | 0.854 | 0.738 |
| toilet | 55 | 0.758 | 0.398 | 0.562 | 0.745 | 0.754 | 0.579 | 0.547 | 0.745 | 0.727 | 0.592 |
| clock | 80 | 0.589 | 0.217 | 0.388 | 0.625 | 0.693 | 0.502 | 0.474 | 0.688 | 0.663 | 0.444 |
| bowl | 186 | 0.536 | 0.248 | 0.290 | 0.667 | 0.620 | 0.466 | 0.322 | 0.747 | 0.644 | 0.519 |
| car | 629 | 0.466 | 0.163 | 0.293 | 0.553 | 0.681 | 0.439 | 0.489 | 0.754 | 0.788 | 0.563 |
| truck | 147 | 0.418 | 0.165 | 0.289 | 0.578 | 0.555 | 0.387 | 0.332 | 0.735 | 0.466 | 0.342 |
| bus | 112 | 0.770 | 0.390 | 0.649 | 0.777 | 0.821 | 0.686 | 0.597 | 0.821 | 0.888 | 0.751 |
| bicycle | 81 | 0.463 | 0.198 | 0.360 | 0.494 | 0.560 | 0.354 | 0.442 | 0.617 | 0.674 | 0.472 |
| motorcycle | 101 | 0.636 | 0.291 | 0.500 | 0.673 | 0.712 | 0.429 | 0.517 | 0.752 | 0.710 | 0.418 |

Classes with fewer than about 60 boxes (scissors 10, bed 47, toilet 55, cat
57, teddy bear 39) have wide uncertainty. Treat their AP as indicative only.

**Person** (the class almost every mode depends on): shipped decoder AP50 0.660,
AP50-95 0.281. At the device default 0.25 it gives P 0.523 / R 0.694. At the
product's person gate of 0.50 (`person_confidence_threshold`) it gives **P 0.867 /
R 0.537**. Reference decoder at 0.50: P 0.958 / R 0.588.
**Cell phone** at the product gate 0.20: P 0.219 / R 0.538 (legacy) and
0.240 / 0.692 (reference), on 78 phones.

Precision at 0.25 looks low for every class, for two reasons. COCO is
exhaustively labelled and full of small background objects. And with the
legacy decoder, a correct but shifted box at IoU < 0.5 counts as a false
positive and a miss at the same time. These are photo-level box statistics.
They do not predict a device's alert precision, which depends on tracking,
dwell times and zones.

## 3. Detector baseline on Open Images (sd-subset-v1)

*Open Images V7 sd-subset-v1 (10350 images), float ONNX on Mac CPU, image-level.
Each class is scored only on its verified images ("Images" column), with
group-of boxes as crowd regions. This is COCO-style AP on Open Images
labels. It is **not** the official Open Images protocol used for the
registry's OI numbers (that protocol applies hierarchy expansion and scores a
group-of box as one hit), so the two sets of numbers are not interchangeable.*

| Decoder | mAP50 (20 mapped COCO classes) | mAP50-95 | Pooled P @0.25 | Pooled R @0.25 | person AP50 / AP50-95 | person P/R @0.50 | cell phone P/R @0.20 |
|---|---|---|---|---|---|---|---|
| **legacy (shipped)** | **0.702** | **0.386** | 0.520 | 0.678 | 0.639 / 0.296 | 0.882 / 0.518 | 0.725 / 0.837 |
| reference | 0.743 | 0.604 | 0.564 | 0.732 | 0.716 / 0.509 | 0.921 / 0.541 | 0.715 / 0.903 |

| Class | Images (verified) | GT boxes | Legacy AP50 | Legacy AP50-95 | Legacy P@0.25 | Legacy R@0.25 | Ref AP50 | Ref AP50-95 | Ref P@0.25 | Ref R@0.25 |
|---|---|---|---|---|---|---|---|---|---|---|
| backpack | 114 | 120 | 0.537 | 0.261 | 0.509 | 0.683 | 0.555 | 0.353 | 0.497 | 0.700 |
| bed | 654 | 488 | 0.835 | 0.531 | 0.563 | 0.908 | 0.844 | 0.675 | 0.545 | 0.918 |
| bottle | 927 | 1557 | 0.608 | 0.266 | 0.461 | 0.658 | 0.695 | 0.550 | 0.519 | 0.744 |
| cat | 1227 | 1338 | 0.938 | 0.637 | 0.905 | 0.924 | 0.958 | 0.789 | 0.903 | 0.943 |
| cell phone | 471 | 590 | 0.838 | 0.515 | 0.793 | 0.831 | 0.900 | 0.814 | 0.783 | 0.881 |
| chair | 1533 | 2753 | 0.542 | 0.236 | 0.342 | 0.665 | 0.601 | 0.412 | 0.381 | 0.724 |
| couch | 629 | 615 | 0.527 | 0.302 | 0.496 | 0.551 | 0.563 | 0.486 | 0.506 | 0.607 |
| cup | 678 | 1053 | 0.649 | 0.395 | 0.642 | 0.686 | 0.704 | 0.629 | 0.646 | 0.757 |
| dining table | 2180 | 2496 | 0.284 | 0.127 | 0.326 | 0.439 | 0.315 | 0.194 | 0.353 | 0.472 |
| dog | 1266 | 1418 | 0.918 | 0.587 | 0.877 | 0.896 | 0.959 | 0.831 | 0.876 | 0.930 |
| handbag | 317 | 304 | 0.456 | 0.212 | 0.562 | 0.405 | 0.537 | 0.374 | 0.571 | 0.474 |
| knife | 239 | 415 | 0.552 | 0.259 | 0.682 | 0.523 | 0.627 | 0.518 | 0.700 | 0.607 |
| **person** | 4916 | 8315 | 0.639 | 0.296 | 0.551 | 0.661 | 0.716 | 0.509 | 0.635 | 0.722 |
| remote | 34 | 38 | 0.918 | 0.461 | 0.562 | 0.947 | 0.919 | 0.873 | 0.545 | 0.947 |
| scissors | 12 | 6 | 1.000 | 0.525 | 0.545 | 1.000 | 1.000 | 0.908 | 0.462 | 1.000 |
| suitcase | 102 | 108 | 0.725 | 0.404 | 0.474 | 0.843 | 0.766 | 0.577 | 0.467 | 0.861 |
| teddy bear | 107 | 142 | 0.769 | 0.481 | 0.604 | 0.796 | 0.825 | 0.681 | 0.623 | 0.838 |
| toilet | 118 | 99 | 0.839 | 0.468 | 0.624 | 0.939 | 0.846 | 0.680 | 0.623 | 0.949 |
| tv | 233 | 184 | 0.667 | 0.350 | 0.420 | 0.832 | 0.680 | 0.515 | 0.421 | 0.859 |
| wine glass | 382 | 483 | 0.795 | 0.416 | 0.546 | 0.859 | 0.847 | 0.718 | 0.533 | 0.919 |

Reading it. The subset was selected around these classes, so most verified
images contain the class. That inflates precision compared with COCO, where
every image counts for every class. Phone precision of 0.79 here, against
0.28 on COCO, is mostly this effect: **it is not a phone-free false-alarm rate**.
For that, see the registry's "59.5% of verified phone-free OI val images get a
false phone box at 0.20". Remote (38 boxes) and scissors (6) are too small to
read. The three extra classes (door, window, stairs) do not exist in COCO-80,
so the shipped detector scores **0 by construction** on them. See §4.4.

## 4. Grounding DINO, local

### 4.1 What was run

`IDEA-Research/grounding-dino-tiny` (the HuggingFace `transformers` port of
GroundingDINO Swin-T OGC), revision `a2bb814d`, `model.safetensors` sha256
`1a2412ef…`. **Weights licence: Apache-2.0** (model card metadata and the
upstream GroundingDINO repo). It was downloaded once into the data root and
runs with `HF_HUB_OFFLINE=1`: no cloud API, and no network at inference time.
It ran in a separate venv (torch 2.15, transformers 5.27) on **MPS**, float32,
processor default resize (shorter side 800, longer side at most 1333). Scoring
follows GroundingDINO's own COCO evaluation: a class's score is the mean
sigmoid over the class name's tokens, the top 300 (query, class) pairs per
image are kept, and there is no NMS. The prompt is all 28 SD class names as one
text: `person . chair . couch . … . motorcycle .`

### 4.2 Speed and memory (Mac)

| Device | Images | Forward p50 | Forward p95 | Total p50 / p95 | Peak RSS | Peak MPS allocation |
|---|---|---|---|---|---|---|
| MPS (M5 GPU) | 1522 (after warm-up) | 1123 ms | 1441 ms | 1160 / 1504 ms | 0.76 GB | 5.4 GB (driver-allocated; `empty_cache()` every 10 images) |
| CPU (10 cores, torch default threads) | 37 (40-image spread, after warm-up) | 1841 ms | 2589 ms | 1844 / 2596 ms | 3.95 GB | — |

*Machine shared with other jobs (load average 16–32 during the run). On an idle
machine expect it to be faster, but this was not measured.* Without
`empty_cache()`, the MPS allocation grew past 6.5 GB within 200 images. That
matters on a 16 GB Mac that also runs the app.

### 4.3 Zero-shot quality on COCO (same 1525 images, 28 classes)

| Model | mAP50 | mAP50-95 | person AP50 / AP50-95 | cell phone AP50 / AP50-95 |
|---|---|---|---|---|
| DAMO-YOLO-T, legacy decoder (shipped) | 0.525 | 0.239 | 0.660 / 0.281 | 0.398 / 0.139 |
| DAMO-YOLO-T, reference decoder | 0.601 | 0.426 | 0.812 / 0.561 | 0.494 / 0.315 |
| **Grounding DINO tiny, zero-shot** | **0.625** | **0.472** | **0.858 / 0.642** | 0.523 / 0.371 |

Grounding DINO has the higher AP50-95 on 23 of 28 classes compared with the
reference-decoded detector. It is much worse on **dining table** (0.150 AP50;
its table boxes rarely match COCO's table extents) and worse on couch, clock,
truck and motorcycle. "Zero-shot" here means it
was not trained on COCO's labels. Its pre-training data (Objects365, GoldG,
Cap4M) covers these categories, and the mAP is not strictly comparable to
COCO-trained detectors. Per-class rows: `research/cv_eval/results/gdino_tiny_coco.json`.

### 4.4 Classes the fixed detector does not have (Open Images)

Prompt: `door . window . stairs .` The run covered every image verified for door or
stairs, plus 400 window-verified images spread evenly: 1678 images, each class
scored only on the run images where it is verified. The shipped
COCO-80 detector has **no class** for any of these, so its AP is 0 by construction.

| Class | Images (verified, in run) | GT boxes | AP50 | AP50-95 | P / R @0.25 | P / R @0.35 |
|---|---|---|---|---|---|---|
| door | 1070 | 1055 | 0.541 | 0.415 | 0.396 / 0.684 | 0.556 / 0.566 |
| window | 1313 | 3680 | 0.407 | 0.237 | 0.418 / 0.536 | 0.578 / 0.364 |
| stairs | 267 | 180 | 0.517 | 0.356 | 0.303 / 0.761 | 0.491 / 0.639 |

*Open Images V7 sd-subset-v1, Grounding DINO tiny on MPS, zero-shot, image-level. MPS p50 964 ms/image.*

Usable as an **offline tool** (pre-labelling door/window/stairs for a future
training set, then human review in Label Studio). It is **not** usable as a live
"door opened" or "on the stairs" signal. That would require frames to leave the
Pi continuously, at about 1 s per frame, with precision near 0.4 at the
recall that matters. Windows are often small and many per image (group-of),
which is where it is weakest.

### 4.5 As a Mac-side second-stage verifier (COCO)

**Rule.** Grounding DINO runs once on the full frame, with the class list as the
prompt. A detector box whose score falls in a review band is kept only if
Grounding DINO has a same-class box with IoU ≥ 0.5 and score ≥ τ. Boxes
above the band are kept; boxes below it are dropped. **Protocol:** band and τ
were chosen on even COCO image ids and are reported on **odd ids** (746
images, 3543 GT boxes across the 28 classes). Two selections:
"filter" keeps the device threshold at 0.25 and verifies [0.25, band_hi).
"Rescue" also admits verified boxes from below 0.25. The **control** is to
raise the detector threshold alone until it reaches the same precision.

| Detector (decoder) | Rule (band, τ) | Precision | Recall | FP | TP | Threshold-only at ≥ same precision | Recall gained vs threshold-only |
|---|---|---|---|---|---|---|---|
| legacy, baseline @0.25 | — | 0.414 | 0.624 | 3128 | 2210 | | |
| legacy | filter [0.25, 0.35), τ 0.10 | 0.524 | 0.616 | 1979 (−37%) | 2181 (−29) | thr 0.325: P 0.568 R 0.581 | **+3.4 pt** |
| legacy | rescue [0.15, 0.50), τ 0.25 | **0.612** | **0.617** | 1383 (−56%) | 2185 (−25) | thr 0.35: P 0.613 R 0.564 | **+5.3 pt** |
| reference, baseline @0.25 | — | 0.509 | 0.742 | 2532 | 2630 | | |
| reference | filter [0.25, 0.35), τ 0.15 | 0.615 | 0.732 | 1625 (−36%) | 2595 (−35) | thr 0.30: P 0.629 R 0.696 | **+3.6 pt** |
| reference | rescue [0.15, 0.35), τ 0.30 | 0.607 | 0.741 | 1701 (−33%) | 2624 (−6) | thr 0.30: P 0.629 R 0.696 | **+4.5 pt** |

*COCO val2017 product-usable subset, odd image ids, 28 SD classes pooled, IoU 0.50, image-level.*

Per class, legacy decoder, rescue rule (test half): **person** P 0.510 → 0.700
at R 0.683 → 0.681 (FP 1122 → 499). **Cell phone** P 0.253 → 0.395, but R 0.571
→ 0.486 (20 → 17 TP: a small sample, and a real recall cost). Cup P 0.290 → 0.511,
R 0.680 → 0.660. Knife P 0.215 → 0.400 at the same recall. With the filter rule,
phone recall is unchanged (0.571) and FP drop 59 → 42. Full per-class
tables are in `research/cv_eval/results/verifier_gdino_on_damo_{legacy,reference}.json`.

So on COCO photos the verifier removes about a third to a half of the
detector's false positives near the threshold, losing 0.2 to 1.0 recall points.
At equal precision it keeps 3 to 5 recall points more than simply raising the
threshold. The gain is real but moderate, and part of it comes from Grounding
DINO simply being a stronger detector (§4.3).

### 4.6 Verdict

**Integrate only as an optional, Mac-side, per-event verifier. Do not use it per
frame, and do not put it on the Pi.**

* **Where.** On the user's own Mac (the Mac companion / backend that already hosts
  the VLM judge), as a confirm step on an **event candidate's snapshot**,
  fused through the existing confirm pattern (`VLMConfirmTracker`) rather than
  a new path. It needs one ~1.2 s MPS pass per event, not per frame. Use the
  filter rule (verify only boxes in [0.25, 0.35)) for alert-precision
  modes: zones, objects left behind, phone on a baby monitor.
* **Never** to suppress a fall, a driver-safety floor alert, or a baby-safety
  alert. The recall cost is small on average but not zero, and it is not uniform
  (phone, §4.5).
* **Privacy.** Frames leave the Pi only with **explicit user authorisation**, only
  to the user's own Mac on the local network, never to a cloud API. The model
  runs offline (`HF_HUB_OFFLINE=1`) from a pinned local copy. Nothing is
  uploaded, and verifier inputs are not stored beyond the event record's
  existing retention.
* **Before shipping**, measure on the product's own data: in-cabin and home
  footage, NoIR, at event level through `evaluation/`. COCO photos say the
  mechanism works. They do not say what alert-rate change a user would see.
* **Fix the decoder first.** The reference decoder alone gains more (person
  AP50 +0.15, pooled R@0.25 +11 pt) than the verifier gains on top of it, and it
  costs nothing at run time. That fix needs its Pi validation (§8).
* **Hailo.** There is **no realistic conversion path today, and nothing here
  claims one.** Grounding DINO's BERT text encoder, its deformable attention
  and the text-image cross-attention are not operators the Hailo Dataflow
  Compiler supports for the Hailo-8L, and Hailo's zoo ships no Grounding DINO.
  Nothing was converted, so nothing is verified. The on-device route to
  open-vocabulary filtering is the zoo's CLIP/SigLIP encoders on crops
  (`docs/research/2026-12-10-cv.md`), which has not been measured yet.

## 5. Latency and memory on the Mac

`research/cv_eval/bench_latency.py`, 200 COCO images. Frames were decoded up front.
Each thread setting ran in a fresh process. The timed span is the device
preprocessing, the ONNX forward and the device legacy decode at conf 0.25.

| Model / backend | Threads | Forward p50 / p95 | Per image total p50 / p95 | Peak RSS | Load avg during |
|---|---|---|---|---|---|
| DAMO-YOLO-T float ONNX, ORT CPU | 1 | 33.9 / 39.8 ms | **34.9 / 40.9 ms** | 466 MB* | 15–16 |
| DAMO-YOLO-T float ONNX, ORT CPU | 4 | 31.2 / 42.3 ms | 32.2 / 43.6 ms | 472 MB* | 14–15 |
| DAMO-YOLO-T float ONNX, ORT CPU | ORT default | 33.1 / 43.9 ms | 34.4 / 45.9 ms | 479 MB* | 13–14 |
| Grounding DINO tiny, MPS | — | 1123 / 1441 ms | 1160 / 1504 ms | 0.76 GB RSS + 5.4 GB MPS | 16–32 |
| Grounding DINO tiny, CPU | default | 1841 / 2589 ms | 1844 / 2596 ms | 3.95 GB | 16–18 |
| MediaPipe Pose (complexity 1), CPU | default | — | 42.2 / 43.9 ms | 0.28 GB | 11–19 |

\*Includes the 200 decoded frames held in memory, about 0.15 GB. The session
itself is about 0.3 GB after load.

*Mac M5, shared with other jobs at the load averages shown, so these are upper
bounds.* During the AP runs (decode at conf 0.01 and NMS on many more
candidates, 4 threads, heavier load), DAMO measured p50 62 ms / p95 358 ms on
COCO. That is not the device's cost. **None of these is Pi latency.** The
shipped INT8 `.hef` on the Hailo-8L measured 22 ms mean inference on the Pi
(`core/model_registry.yaml`). MediaPipe Pose on the Pi 5 CPU is not measured here.

## 6. Pose: MediaPipe Pose (the device's model) on COCO keypoints

**Set.** The product-usable COCO val2017 images (same 1525) with **exactly one
person annotation**: not a crowd, at least one labelled keypoint. That leaves
**278 images**. MediaPipe Pose is a single-person model, so multi-person images
would measure the wrong thing. **Config** as on the device
(`modules/fall_detection.py`): mediapipe 0.10.18 legacy solutions API,
`model_complexity=1`, `min_detection_confidence=0.5`.
`static_image_mode=True`, because these are independent photos (the device
tracks across video frames). **Mapping** 33 → COCO-17 by name (nose, eyes =
eye centres, ears, shoulders, elbows, wrists, hips, knees, ankles). The score
of a detection is the mean MediaPipe visibility of the 17 mapped landmarks.
**Metric**: COCO keypoint OKS AP/AR (maxDets 20). pycocotools and
`metrics.py` agree exactly (AP 0.3438 both). Two input modes:
`full` is the whole photo, which is what the device sees. `crop` is the GT
person box enlarged 1.25×, an upper bound for a "detector then pose"
pipeline, because it uses ground-truth localisation.

| Mode | Images | No pose returned | OKS AP | AP50 | AP75 | AR | AR50 | AP (≥10 labelled kps, n=196) | AP50 (≥10 kps) |
|---|---|---|---|---|---|---|---|---|---|
| full image | 278 | 79 (28%) | **0.344** | 0.554 | 0.358 | 0.404 | 0.608 | 0.457 | 0.714 |
| GT crop ×1.25 | 278 | 68 (24%) | 0.393 | 0.625 | 0.411 | 0.442 | 0.651 | 0.522 | 0.787 |

*COCO val2017 product-usable single-person images, image-level, MediaPipe 0.10.18 on Mac CPU.*
By person size (full image, pycocotools): AP_medium 0.140, AP_large 0.412.
Small and medium people are where MediaPipe fails, mostly by returning no pose at all.

**Per keypoint, full image.** "Located" means the keypoint's own OKS term is
≥ 0.5, which is roughly PCK at the COCO per-keypoint tolerance. An image with no
pose counts as a miss. The "given a pose" column excludes those images.
"Visible" additionally requires MediaPipe visibility ≥ 0.5, the gate a
downstream rule would apply.

| Keypoint | Labelled | Located | Located & visible≥0.5 | Located, given a pose | Median error / √area |
|---|---|---|---|---|---|
| nose | 202 | 0.708 | 0.708 | 0.846 | 0.030 |
| shoulders (L/R) | 232/232 | 0.716/0.728 | 0.716/0.728 | 0.883/0.904 | 0.052/0.050 |
| elbows | 200/205 | 0.680/0.683 | 0.595/0.595 | 0.845/0.854 | 0.058/0.053 |
| wrists | 207/201 | 0.643/0.632 | 0.575/0.577 | 0.816/0.804 | 0.051/0.054 |
| **hips** | 208/206 | **0.649/0.631** | 0.644/0.626 | 0.833/0.808 | 0.089/0.088 |
| knees | 168/166 | 0.613/0.584 | 0.548/0.500 | 0.752/0.724 | 0.083/0.086 |
| **ankles** | 149/145 | **0.577/0.531** | 0.517/0.462 | 0.735/0.675 | 0.079/0.087 |

(Full per-keypoint values for both modes, including signed offsets:
`research/cv_eval/results/mediapipe_pose_coco_single.json`.)

**Relevance to fall detection.** Fall detection uses shoulders, hips and
ankles (torso angle, hip height, ankle-to-hip geometry). Across the 8 fall
keypoints (shoulders, hips, knees, ankles), **64% are located on full
photos** and 70% with a GT crop. The main failure is **no pose at all in
28% of single-person photos**, concentrated in small and medium people and
unusual poses. When a pose is returned, hips are located about 82% of the time
and ankles about 74%. Hip errors are larger in absolute terms than shoulder
errors (median 0.089 vs 0.051 of √area), but the median signed vertical offset is
small (+0.012), so these data do not show a systematic hip bias. Two things
matter for a fall model. Lower-body points have the lowest located-and-visible
rates (ankles 0.46–0.52). And a lying person is exactly the pose MediaPipe's
upright-person detector struggles with. That is not measured here: COCO has
few lying people, and this is not a fall-event evaluation. This is the
image-level **pose baseline** that a future pose model (RTMPose, or a Hailo
pose .hef) has to beat on the same 278 images.

## 7. Supervision: what it is for

`supervision` 0.33.2 (MIT) was installed **only in the research venv**.

* **Metrics cross-check: used.** `research/cv_eval/sv_crosscheck.py` feeds the
  same predictions and GT (crowd flags and areas passed through
  `Detections.data`) to `sv.metrics.MeanAveragePrecision`. On the shipped-decoder
  COCO run it gives mAP50 0.5252382 vs 0.5252382 (ours / pycocotools), and the
  largest per-class difference is 1.0e-8 (AP50) and 2.2e-9 (AP50-95). Three
  independent implementations agree, so the numbers in this document are not a
  metric bug.
* **Visualization for debugging: useful.** `sv.BoxAnnotator` and
  `sv.LabelAnnotator` give one-line overlays of predictions vs GT on a single
  image. Use it locally. Overlays of dataset images are not committed: the
  repo is public, and the images carry their own licences and may show
  identifiable people.
* **Format conversion: useful**, through `sv.DetectionDataset.from_coco(...)` →
  `.as_yolo(...)`. The dataset engineer's `dataops/` already does COCO↔YOLO,
  so it is not needed today.
* **Not for the Pi runtime.** It pulls opencv/matplotlib/scipy, and PyAV
  (LGPL FFmpeg) in some extras. Its tracker moved to `trackers`, which needs
  numpy ≥ 2 and conflicts with the device pin. The device's decode, NMS and
  zone logic stay in `core/`. It is not in any `requirements*.txt`.

## 8. Limitations

* **Float ONNX on Mac CPU is not INT8 on Hailo.** Quantisation loss is not
  measured. The decoders are the device's code, but the head tensors come from
  ONNX, not from the `.hef`. Every detector number is an estimate for the
  shipped model, not a measurement of it.
* **The decoder finding is not validated on the Pi.** The reference decoder's gain
  (COCO-80 AP50-95 0.234 → 0.444) is measured on float heads. Before
  `accelerator.yolo_decoder: reference` ships, it needs a run on the Pi
  against the `.hef`'s own tensors, with the box-offset check described in
  `docs/ACCELERATOR.md`.
* **Image-level only.** No number here is an event rate. Tracking, dwell times,
  zone logic and per-mode thresholds decide what a user sees.
* **Domain.** COCO and Open Images are daylight RGB photos taken by people. The
  product sees fixed-camera, in-cabin and in-home video, often NoIR or at night.
  Nothing here is in-domain.
* **Subset.** COCO numbers use the 1525 product-usable images, not the full
  val2017, so they are not directly comparable to published full-val numbers.
  The sanity check against the published DAMO-YOLO-T AP is approximate.
* **Open Images protocol.** Here it is COCO-style AP on verified images. The
  official OI protocol (hierarchy, group-of as a single hit) gives different
  numbers, as in the registry. Hierarchy effects remain: a "Man"-verified image
  may hold an unboxed person of another sub-class.
* **Verifier.** It was tuned and tested on two halves of the same 1525 COCO images
  (746 test images), with one full-frame pass per image and a fixed 28-class
  prompt. Crop-based or per-class prompts were not tried. Grounding DINO's
  pre-training data overlaps COCO's categories and image style, so it may help
  less on in-cabin or NoIR frames.
* **Pose.** 278 single-person photos with few lying people. `static_image_mode=True`,
  where the device uses tracking mode on video. No fall events.
* **Latency.** The Mac was shared (load average 7–33). p95 values are inflated.
  Pi latency is not measured here.
* **Not done:** Hailo conversion of anything; the INT8 `.hef` on this data (needs
  the Pi); yolo11n (AGPL, evaluation-only, and not needed to answer these
  questions); full val2017 (non-commercial images excluded on purpose);
  OWLv2 as the second verifier candidate named in `docs/research/2026-12-10-cv.md`.

## 9. Licences

| Artifact | Licence | Use here |
|---|---|---|
| DAMO-YOLO TinyNAS-L20-T ONNX (Hailo Model Zoo) | Apache-2.0 code and weights; trained on COCO train2017 (see `core/model_registry.yaml` on the dataset-terms caveat) | production-equivalent evaluation |
| Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`) | Apache-2.0 (model card); transformers Apache-2.0. Pre-training data includes Objects365 and GoldG/Cap4M, whose own terms are not cleared for commercial use: the same open counsel question as COCO-trained weights | Mac-side research; any product use needs that question answered |
| MediaPipe 0.10.18 Pose | Apache-2.0 | the device's own model |
| `yolo11n.pt` (Ultralytics, on this Mac) | **AGPL-3.0** | **not used.** Evaluation only, never a production candidate. Not needed for these questions |
| pycocotools (BSD-2), supervision (MIT), onnxruntime (MIT), torch (BSD-3) | permissive | research venvs only |
| COCO val2017 | annotations CC BY 4.0; images per Flickr licence | only the commercial + NoDerivs-eval-only images (1525); NoDerivs images measured only |
| Open Images V7 subset | annotations CC BY 4.0; images CC BY 2.0 | as filtered by the dataset card |

No images, crops or overlays are committed. Repo artefacts are code, metric
JSON and this document.
