# Fall detection on real footage: CAUCAFall v5 + GMDCSA-24 (2026-12-11)

**Question.** How does the shipping `fall_detection` module (MediaPipe 0.10.18 Pose on CPU, then
the module's own posture, drop-velocity and stillness state machine) do on real recorded falls and
everyday activities? Would any change improve it on subjects it was never tuned on?

**Answer.**

- **Baseline, all 260 videos (14 subjects):** 50 of 129 falls detected (38.8%, 95% CI 30.8 to
  47.4%). The module alerted on 3 of 131 ADL videos, which is 8.6 false alarms per hour of ADL
  footage (CI 1.7 to 25.0). Median latency from the labelled onset to the alert was 2.6 s.
- **Held-out subjects only (6 subjects):** 26 of 62 falls detected (41.9%). 3 false alarms in
  0.177 h, or 16.9 per hour.
- **By dataset:** on CAUCAFall, where the camera sits high in a room corner and the person is
  small in the frame, only **9 of 50** falls were detected. On GMDCSA-24 it was 41 of 79.
- **No change to production code was shipped.** The best tuning-split candidate lowers
  `drop_velocity_threshold` from 0.6 to 0.4. It raised held-out sensitivity from 26/62 to 32/62
  but also raised held-out false alarms from 3 to 5 (16.9/h to 28.2/h). Under this study's rule
  (more sensitivity, and no more false alarms) it does not qualify. With only 2 extra false alarms
  on 0.18 h of staged ADLs, the evidence is too thin to argue the trade either way. The decision
  belongs to a person, and the numbers are below.

The module is unchanged. What this work adds is a harness that runs the real module on
recorded video, the dataset manifests and the frozen subject split, and the measurements below.

## 1. Licences (the gate, checked before any byte was downloaded)

| Dataset | Version we use | Licence | Where it was read | Commercial use |
|---|---|---|---|---|
| CAUCAFall | v5 (DOI 10.17632/7w7fccy7ky.5, published 2025-03-18) | **CC BY 4.0** | Mendeley Data public API `data.mendeley.com/public-api/datasets/7w7fccy7ky`: the `data_licence` field for version 5 (`short_name: "CC BY 4.0"`, url creativecommons.org/licenses/by/4.0) | yes, with attribution |
| GMDCSA-24 | v2.0 (Zenodo record 12921216, DOI 10.5281/zenodo.12921216) | **CC BY 4.0** (Zenodo) and **MIT** (GitHub repo LICENSE, "Copyright (c) 2024 Ekram Alam") | Zenodo API `metadata.license.id = cc-by-4.0`; GitHub API `license.spdx_id = MIT` for `ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos` | yes, with attribution |

`research/fall_eval/acquire.py` re-reads the licence from the publisher's API on every run. It
stops with exit code 3 unless the licence is CC BY 4.0 or MIT, and unless the API serves the
expected version. The API responses are kept under `metadata/` in the data root. We downloaded
no NC/DUA dataset (UR Fall, Le2i, NTU, OmniFall).

**Attribution** (also in each manifest):

- *CAUCAFall:* Eraso, Jose Camilo; Muñoz, Elena; Muñoz, Mariela; Pinto, Jesus (2025), "Dataset
  CAUCAFall", Mendeley Data, V5, doi:10.17632/7w7fccy7ky.5. CC BY 4.0. Changes: we use the
  videos and per-frame labels only, and frames are resized for evaluation. No images are
  redistributed.
- *GMDCSA-24:* E. Alam, A. Sufian, P. Dutta, M. Leo, I. A. Hameed, "GMDCSA24: A Dataset for
  Human Fall Detection in Videos", Data in Brief (2024); Ekram Alam (2024), GMDCSA24 v2.0
  [Data set], Zenodo, doi:10.5281/zenodo.12921216. CC BY 4.0 / MIT.

## 2. What was acquired

All downloads went through `dataops.download.fetch`. It keeps the 100 GB free-space reserve, can
resume, checks every checksum the source publishes, and leaves `raw/` write-once.

| | CAUCAFall v5 | GMDCSA-24 v2.0 |
|---|---|---|
| Downloaded | the publisher's version zip, 8.33 GB (sha256 `44b67468…`) | the Zenodo zip, 1.11 GB, md5 checked against the record (sha256 `a19489fe…`) |
| Used | 100 `.avi` + 20,099 per-frame label `.txt` + `classes.txt` + `Dataset details.xlsx`, 136 MB extracted. **Every extracted file's sha256 matches the per-file sha256 that the Mendeley API publishes.** The ~8 GB of PNG frames stay inside the zip. | 160 `.mp4`, 1.11 GB extracted |
| Labels | per-frame YOLO class `fall`/`nofall`. Onset = first frame labelled `fall` | the v2.0 zip's CSVs have descriptions only. The time ranges (`Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]`) come from the same repo at commit `5abac7693229…`. The GitHub compare API shows that commit changed only CSV/README files, so the videos are byte-identical. The 8 CSVs are fetched and pinned by that commit. |
| Videos / subjects | 100 / 10 (50 falls: forward, backward, left, right, from sitting; 50 ADLs: walk, hop, pick up object, sit down, kneel) | 160 / 4 (79 falls: forward, backward, sideways, incl. 11 onto a bed; 81 ADLs tagged lying_down (in bed) 14, sit_down 34, pick_up_object 12, exercise 11, walk_stand 10) |
| Footage | 16.6 min (ADL 8.6 min) | 21.5 min (ADL 12.5 min) |
| Lighting | per subject, from the dataset sheet: natural (S1-S4), artificial (S5, S7, S9, S10), **no light / 0 lux, IR (S6, S8)** | day 113, day with lights off 18, night 29 videos |
| Manifest | `dataops/manifests/caucafall-v5.json` (id `382c774a772ee3ef`, 20,201 files) | `dataops/manifests/gmdcsa24-v2.0.json` (id `de991ba5d1fbbfb9`, 178 files) |

Label problems were found and handled rather than smoothed over:

- **CAUCAFall frame counts.** Each folder holds one label more than OpenCV decodes from its .avi,
  so the onset is known to ±1 frame. In `Subject.6/Fall backwards` the labels and the sheet both
  say 257 frames but the .avi decodes to 234. Its onset cannot be aligned, so it is scored at
  video level only.
- **CAUCAFall frame rate.** The AVI headers say 20 fps; the dataset text says the camera records
  23 fps. We use the header. §6 shows the sensitivity to this choice.
- **CAUCAFall file names.** Label file names vary by folder (`ars`, `cfs`, `cams`, `sals`, and
  `cfs1-00001`). The parser handles every form; tests cover it.
- **GMDCSA S04/fall/15** has a `Falling (FW)` class with no time range, so it is scored at video
  level only. The CSV typos (`(BW[5.9 to 10]`, `[2.3 6]`, ranges with several segments) are
  parsed, and tests cover them.

Per-video labels (no paths, no images) are in `research/fall_eval/results/videos.json`.

## 3. Method

**Production code, unchanged.** `research/fall_eval/replay_fall.py` decodes each video and
resizes it to 480 px high, keeping the aspect ratio (CAUCAFall to 720×480, GMDCSA to 854×480 or
640×480). It feeds every frame to `modules.fall_detection.FallDetectionModule.process()` with the
module's own `mp.solutions.pose.Pose(0.5, 0.5)` and `config.yaml`'s `modules.fall_detection`
block. The clock is `evaluation.replay.ReplayClock` (`time.monotonic` = frame index / fps, the
same seam as the existing replay harness). Every frame is processed, since the device runs pose
on every frame.

A recording wrapper stores the landmarks MediaPipe returned. A **cached replay** feeds them back
through a fresh module, using the same fake-pose seam as `tests/test_fall_detection.py`.
`run verify-cache` confirms that the cached replay reproduces the live run's events, times,
confidences and per-frame posture: **260/260 identical**. Variants are then swept on the cache.

**Event-level metrics** (`research/fall_eval/metrics.py`; image-level numbers are kept separate):

- **Detection.** A fall video counts as detected if a `fall` event fires at or after
  `onset - 1.0 s`. Latency = that event's time minus the labelled onset (CAUCAFall: first frame
  labelled fall; GMDCSA: start of the `Falling` range). An earlier `fall` event is a false alarm.
- **False alarms.** On an ADL video, every `fall` event is a false alarm. FP/hour uses the ADL
  footage actually replayed; the 95% interval is Poisson.
- **Censored.** A fall whose clip ends less than `stillness_duration_s` (1.5 s) after the onset
  can never confirm. Such a miss still counts as a miss, and is also listed as censored.
- **Video-level labels.** Two fall videos without an alignable onset count as detected on any
  alert, with no latency.

**Split by subject** (`dataops.splits.select_holdout`, group key `subject`, seed 0, done per
dataset):

- *held out:* CAUCAFall S3, S4, S5, S7 and GMDCSA S2, S4 (125 videos, 62 falls)
- *tune:* CAUCAFall S1, S2, S6, S8, S9, S10 and GMDCSA S1, S3 (135 videos, 67 falls)

The split is frozen as a sha256 list in `dataops/holdouts/fall-eval-caucafall-gmdcsa24-v1.json`
(digest `42ceb761…`), and `splits.check` reports no leak. No subject, and so no frame, appears
on both sides. All failure analysis and every parameter choice used the tune subjects only.
Note that both dark/IR CAUCAFall subjects (S6, S8) fell on the tune side by the seeded hash.

## 4. Baseline (production module, `config.yaml` as committed)

### Event level

| | Falls detected | Sensitivity (95% CI) | ADL videos with alarm | ADL false alarms / ADL hours | FP per ADL hour (95% CI) | Latency p50 / p90 / max |
|---|---|---|---|---|---|---|
| **All, pooled** | 50 / 129 | 0.388 (0.308–0.474) | 3 / 131 | 3 / 0.350 h | 8.6 (1.7–25.0) | 2.6 / 3.4 / 7.2 s |
| CAUCAFall | 9 / 50 | 0.180 (0.098–0.308) | 0 / 50 | 0 / 0.143 h | 0 (0–25.7) | 2.2 / 4.7 / 7.2 s |
| GMDCSA-24 | 41 / 79 | 0.519 (0.411–0.626) | 3 / 81 | 3 / 0.208 h | 14.5 (2.9–42.2) | 2.7 / 3.2 / 4.4 s |
| **Held-out, pooled** | 26 / 62 | 0.419 (0.305–0.543) | 3 / 63 | 3 / 0.177 h | 16.9 (3.4–49.5) | 2.6 / 3.4 / 4.4 s |
| held-out CAUCAFall | 5 / 20 | 0.250 | 0 / 20 | 0 / 0.056 h | 0 (0–65.9) | 2.2 / 2.4 / 2.5 s |
| held-out GMDCSA-24 | 21 / 42 | 0.500 | 3 / 43 | 3 / 0.122 h | 24.7 (5.0–72.1) | 2.7 / 3.5 / 4.4 s |

**Read these numbers with care:**

- **Missed-fall rate:** 0.612 for all videos and 0.581 held out.
- **No false alarms before the onset in fall videos:** 0 in 0.065 h of pre-fall footage.
- **FP/hour is from very little ADL footage, and dense footage:** 21 minutes of staged
  activities, mostly sitting and lying, packed back to back. It is not an estimate of alarms per
  hour in a real home. Its intervals are wide.
- **The 1.5 s stillness confirmation sets a floor of about 1.5 s on latency.** In GMDCSA the
  `Falling` range starts at the beginning of the descent.

### Falls by type and ADLs by type (all videos; confusion between falls and lying or sitting)

| Fall type | Detected | | ADL type | Videos alarmed |
|---|---|---|---|---|
| forward | 14 / 32 | | lying down in bed (GMDCSA) | **1 / 14** |
| backward | 14 / 38 | | sit down | **1 / 44** |
| sideways (GMDCSA) | 14 / 28 | | exercise (yoga/push-up, GMDCSA) | 1 / 11 |
| left (CAUCAFall) | 3 / 10 | | pick up object | 0 / 22 |
| right (CAUCAFall) | 2 / 10 | | kneel (CAUCAFall) | 0 / 10 |
| from sitting (CAUCAFall) | 3 / 10 | | hop / walk / walk-stand | 0 / 30 |

On CAUCAFall the module detected **0 of 10 forward falls**. All three false alarms are on
GMDCSA-24, and all three are held-out subjects:

- S02/adl/09: standing up from the bed, then sitting on the ground
- S02/adl/16: reading, then lying down to sleep
- S04/adl/07: exercise

### Why the 79 misses happened (counted from the module's per-frame state, all videos)

| Cause | CAUCAFall | GMDCSA-24 |
|---|---|---|
| Read `lying_down` after the onset, but the pending state was never entered (no drop above 0.6 frame heights/s, no tracking gap) | 19 | 15 |
| Never classified `lying_down` after the onset (forward falls toward the camera foreshorten the torso; it reads `sitting` or `unknown`) | 15 | 5 |
| Pending and lying, but not confirmed (stillness, the 1.5 s hold, or a standing reading cancelled it) | 4 | 14 |
| Pose lost for most of the time after the onset | 3 | 3 |
| Clip ends less than 1.5 s after the onset (censored) | 0 | 1 |

The largest single cause on CAUCAFall is geometric. The camera is high in a corner and the
person is about 1/6 of the frame tall, so on most tune-subject falls the torso centre's peak
downward speed was only about 0.3 to 0.6 frame heights per second. That is below the 0.6 threshold, while a hop
reaches 0.8 to 1.4. The threshold is in frame-height units, so whether a fall crosses it depends
on how far the person is from the camera.

### Image level (CAUCAFall per-frame labels; separate from the event metrics)

| | All 19,871 labelled frames (6,317 fall) | Held-out 7,898 (2,642 fall) |
|---|---|---|
| Pose detected (MediaPipe returned landmarks) | 86.1% | 88.4% |
| Posture `lying_down` vs fall label: recall / precision / FPR | 0.542 / 0.881 / 0.034 | 0.525 / 0.919 / 0.023 |
| Module `fall_active` vs fall label: recall / precision / FPR | 0.129 / 1.000 / 0.000 | 0.193 / 1.000 / 0.000 |

### Pose detection rate by lighting (mean per video)

| | Pose rate | Falls detected |
|---|---|---|
| CAUCAFall natural light | 0.900 | 2 / 20 |
| CAUCAFall artificial light | 0.893 | 5 / 20 |
| **CAUCAFall 0 lux (IR)** | **0.733** | 2 / 10 |
| GMDCSA day | 0.970 | 33 / 62 |
| GMDCSA day, lights off | 0.963 | 3 / 6 |
| GMDCSA night | 0.913 | 5 / 11 |

IR at 0 lux costs about 16 points of pose detection against lit CAUCAFall footage. Both IR
subjects are on the tune side, so the held-out set says nothing about IR.

**Notification contract.** Every baseline `fall` event (53 in all) had confidence between 0.647
and 0.98. That is at or above `cloud/notify.py`'s `PRIORITY_MIN_CONFIDENCE = 0.55`, and every
event came from module `fall_detection`, so all of them would take the priority bypass. Nothing
in this study changes how confidence is produced.

## 5. Candidates (chosen on tune subjects, one confirmed on held-out)

**Selection rule, fixed before the held-out run:** highest tune sensitivity with tune ADL false
alarms no higher than the baseline's (0). Only the winner was scored on held-out subjects.

The variants below each name (in parentheses) the experiments that test them.

- **Config-only variants**, run on production code:
  - a lower `drop_velocity_threshold`: drop_0.5, drop_0.45, drop_0.4, drop_0.3.
  - the shipped presets.
- **Two experimental entry paths**, both off by default, kept as
  `research/fall_eval/experiments/entry_variants.patch` and **not** in the module:
  - *posture transition:* a sustained upright reading followed by `lying_down` within W s opens
    the pending state with no drop velocity. It uses the recovery path's 0.55 confidence base.
    (transition_w…_u…)
  - *torso-scaled drop:* the same measured drop, in torso lengths per second of the last upright
    reading, so it does not depend on the person's distance from the camera. (torso_…)

| Variant (tune: 67 falls, 0.173 h ADL) | Falls detected | ADL false alarms | Latency p50 |
|---|---|---|---|
| **baseline** | 24 | 0 | 2.60 s |
| drop_0.5 | 28 | 0 | 2.55 s |
| drop_0.45 | 37 | 0 | 2.48 s |
| **drop_0.4 (selected)** | **38** | **0** | 2.48 s |
| drop_0.3 | 41 | 1 | 2.40 s |
| preset post_surgery (0.45, stillness 1.0 s) | 38 | 1 | 2.00 s |
| torso_4.0 / 3.0 | 28 / 30 | 0 / 0 | 2.50 s |
| torso_2.5 / 2.0 / 1.5 | 39 / 42 / 43 | 1 / 1 / 1 | 2.36–2.40 s |
| transition W 0.5 s (min upright 0.25 / 0.5 / 1.0 s) | 38 / 38 / 38 | 2 / 1 / 1 | 2.48 s |
| transition W 1.0–2.0 s (min upright 0.25–1.0 s) | 40–42 | 2–5 | 2.38–2.44 s |

On the tune subjects, every candidate that found more falls than drop_0.4 did so by alerting on
an ADL: a CAUCAFall pick-up seen from above reads as `lying_down` for about 2 s, and a GMDCSA
sit-on-bed-then-lie-down looks like an upright-to-lying transition.

**Held-out check of the selected candidate:**

| Held-out (62 falls, 0.177 h ADL) | Falls detected | Sensitivity (95% CI) | ADL false alarms | FP / ADL hour (95% CI) | Latency p50 |
|---|---|---|---|---|---|
| baseline | 26 | 0.419 (0.305–0.543) | 3 | 16.9 (3.4–49.5) | 2.59 s |
| drop_velocity_threshold 0.4 | 32 | 0.516 (0.394–0.636) | 5 | 28.2 (9.1–65.9) | 2.69 s |

- **Falls gained:** 6 (3 CAUCAFall, 3 GMDCSA). No fall that the baseline detected was lost.
- **New false alarms:** 2, both on GMDCSA held-out subject S02: "going to bed and sleeping" and a
  push-up exercise.
- **Verdict: not shipped.** It fails the rule of no extra held-out false alarms, and the
  intervals overlap heavily on both axes. There is also a product inconsistency the data cannot
  settle: at 0.4 the *standard* preset would be more sensitive than the *post_surgery* preset
  (0.45), so the presets would need redesigning too. If a person decides the trade is worth
  making, the evidence for it is this table. A torso-scaled threshold (geometry-invariant) is the
  better-founded direction for the same gain, but it too added a false alarm on tune subjects.

## 6. Limitations

- **Staged falls by young adult actors, not elderly people.** Real falls by older adults are
  slower, often end seated or partly propped, and include long lies. Nothing here measures those.
- **Short clips.** The median footage after onset is 6.9 s on CAUCAFall and 4.0 s on GMDCSA.
  11 GMDCSA falls have less than 3 s after onset, which penalises a detector that waits 1.5 s of
  stillness. One miss is formally censored.
- **ADL footage is short and dense** (21 min). The FP/hour figures are rates on staged activity,
  not on home life, and their intervals are wide (CAUCAFall held-out: 0 alarms, upper bound
  66/h).
- **Camera placement.** CAUCAFall uses a single high-corner IR camera, 2.3 to 3.4 m from the
  fall. GMDCSA uses a closer room camera. Neither is the Pi camera in a customer's room. The
  frame-height drop threshold behaves very differently between the two, which is a finding in
  itself.
- **CAUCAFall timing.** The headers say 20 fps and the dataset text says 23 fps. Re-timed at
  23 fps (`--cauca-fps 23`), baseline CAUCAFall detection is 12/50 instead of 9/50. That is
  pooled 53/129 against 50/129, with ADL false alarms unchanged.
- **IR/night.** Both 0 lux CAUCAFall subjects are on the tune side, so there is no held-out IR
  number. The pooled IR pose rate is 0.73.
- **Small numbers.** 62 held-out falls and 6 held-out subjects. Per-type held-out cells have 4 to
  18 videos.
- **Host, not the Pi.** MediaPipe ran on a desktop CPU (median 53 ms per frame for the whole
  module on the host). Event times use the clip clock, so they hold on any host. Real-time
  behaviour on the Pi, including frame drops under load, is not measured here.
- **Onset definitions differ.** CAUCAFall's onset is its first frame labelled fall. GMDCSA's is
  the start of its `Falling` range. CAUCAFall's label alignment is ±1 frame.
- **GMDCSA falls "onto a bed"** (11) are labelled falls by the dataset. A product may decide they
  should not alert, and they are counted as falls here.

## 7. Reproduce

```bash
PY=.venv/bin/python   # Python 3.11, mediapipe 0.10.18, opencv, numpy; openpyxl for the CAUCAFall lighting sheet
$PY -m research.fall_eval.acquire caucafall        # licence gate -> 8.3 GB zip -> extract avi/txt/xlsx, verify vs API sha256
$PY -m research.fall_eval.acquire gmdcsa24         # licence gate -> Zenodo zip (md5) -> extract
$PY -m research.fall_eval.acquire gmdcsa24-labels  # the 8 annotation CSVs at the pinned commit
$PY -m research.fall_eval.run labels               # per-video GT -> processed/fall_eval/v1/videos.jsonl
$PY -m research.fall_eval.run split                # subject holdout; refuses to change an existing lock
$PY -m research.fall_eval.manifests                # dataset cards (repo + data root)
$PY -m research.fall_eval.run live --workers 4     # production module + MediaPipe on every frame (~15 min)
$PY -m research.fall_eval.run verify-cache         # expect 260/260 identical
$PY -m research.fall_eval.run score --variant baseline --split all       # also: --split tune / holdout
$PY -m research.fall_eval.run score --variant drop_0.4 --split tune
$PY -m research.fall_eval.run score --variant drop_0.4 --split holdout
$PY -m research.fall_eval.run score --variant baseline --split all --cauca-fps 23
# experimental entry paths (not shipped): apply, sweep on tune, revert
git apply research/fall_eval/experiments/entry_variants.patch
$PY -m research.fall_eval.run score --variant torso_2.0 --split tune
git apply -R research/fall_eval/experiments/entry_variants.patch
$PY -m pytest tests/test_fall_eval_harness.py
```

The data root is `$SENSORDYME_DATA_ROOT` (default `~/SensorDyme-Data`). Landmark caches and
per-video replays go to `evaluation/fall_eval/` there and never into the repo.

**Committed:**

- `research/fall_eval/` (code)
- `research/fall_eval/results/*.json`: summaries, per-video outcomes and the tune sweep. No
  paths, no frames, no faces.
- `dataops/manifests/{caucafall-v5,gmdcsa24-v2.0}.json`
- `dataops/holdouts/fall-eval-caucafall-gmdcsa24-v1.json` (hashes only)
- `tests/test_fall_eval_harness.py`

`dataops/download.fetch` gained an optional `part_name`. Without it, concurrent downloads that
share a basename (`classes.txt`) would collide on one `.part` file.

## 8. Addendum (2026-12-10, second round): threshold x stillness grid

Rule fixed before running: highest tuning sensitivity with tuning false alarms no
higher than baseline (0); ties to fewer false alarms, then the higher threshold;
only the winner is scored on the held-out subjects.

| Variant (tune split, 67 falls, 0.173 h ADL) | Sensitivity | ADL false alarms | Latency p50 |
|---|---|---|---|
| baseline (drop 0.6, stillness 1.5 s) | 24/67 = 0.358 | 0 | 2.6 s |
| drop 0.4 (stillness 1.5 s) | 38/67 = 0.567 | 0 | 2.5 s |
| drop 0.4, stillness 2.0 / 2.5 / 3.0 s | 33 / 27 / 19 of 67 | 0 / 0 / 0 | 3.0 / 3.5 / 3.8 s |
| drop 0.45, stillness 2.0 / 2.5 / 3.0 s | 32 / 26 / 18 of 67 | 0 / 0 / 0 | 3.0 / 3.5 / 3.8 s |
| drop 0.5, stillness 2.0 / 2.5 / 3.0 s | 23 / 18 / 12 of 67 | 0 / 0 / 0 | 3.1 / 3.5 / 3.8 s |

The winner is again drop 0.4, already held out in section 6 (more falls, more
false alarms), so nothing ships. Two findings this round adds:

* The tuning ADLs produce **no false alarms for any variant**, so this split
  cannot rank candidates on the axis that matters; the held-out false alarms
  (going to bed, a push-up) are the only signal, and there are five of them.
* Longer stillness lowers measured sensitivity largely because the clips END
  (median 4 s after the fall): a 3 s stillness requirement is censored by the
  clip, not necessarily missed in a real home. These datasets cannot measure it.

**What would settle it:** hours (not minutes) of consented, continuous ADL
footage from the real camera position (lying down, getting into bed, exercise,
playing on the floor), plus falls that are followed by realistic time on the
floor. Until then the shipping threshold stays at 0.6, the measured 39 %
real-footage sensitivity is the honest number, and a more sensitive setting
(0.4: 26 -> 32 of 62 held-out falls, 3 -> 5 held-out false alarms) is an owner
decision about which error to prefer. Note the held-out subjects have now been
used for one decision (drop 0.4); a future candidate should be judged on new
subjects or new footage.
