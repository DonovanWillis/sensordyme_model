# Validation evidence: format, room ground truth and the hardware harness

Status (2026-11-22): tooling and schemas only. No run described here has happened.
`core/model_registry.yaml` is unchanged and claims nothing new: every capability keeps
its current tier until a real run is recorded and a person edits the registry by hand.

This document covers four things added for WP13:

| What | File |
| --- | --- |
| Evidence record format, and its mapping onto the registry | `evaluation/schemas/fall_v1.json` (`evidence_record`), `evaluation/fall_metrics.py` |
| Room annotation format (staged falls, room presence) | `evaluation/schemas/fall_v1.json` |
| Room scenario matrices (fall, room presence) and scoring | `evaluation/schemas/fall_scenarios_v1.yaml`, `evaluation/fall_metrics.py` |
| Hardware harness: supervised mode switch, cued room session | `scripts/hw_validation/mode_switch_smoke.py`, `scripts/hw_validation/room_session.py` |

Tests: `tests/test_fall_eval_schema.py` and `tests/test_mode_switch_smoke.py`. The scripts
are tested against the device's real local API on loopback with a simulated runtime,
never against the Pi.

## 1. The evidence record

One JSON record per measured run (`schema: sensordyme.validation.evidence`, `version: 1`).
`python -m evaluation.fall_metrics evidence RECORD.json` checks it and prints a registry
preview. It never writes the registry.

| Field | Meaning | Rule |
| --- | --- | --- |
| `report_id`, `date` | Which run, when | `date` is YYYY-MM-DD |
| `capability`, `model`, `decoder` | What was measured | must match a product capability's model and decoder to support it |
| `hardware_target` | Where it ran | `sim`, `dev_cpu`, `oryn_gpu_float`, `pi5_cpu`, `hailo8l_int8`; only the capability's `deployed_target` can reach `device_verified` |
| `tier` | The measurement tier | `synthetic_tests` … `device_verified`. Never `production_permitted`: that is an approval, not a measurement |
| `evidence_kind`, `granularity` | The model-card evidence kind | `on_device_hardware` must be `event` granularity |
| `device` | `id`, `hardware`, `simulated` | simulated data may only be `sim` / `synthetic_tests`; an `SD-SIM-…` id must say `simulated: true` |
| `release` | `commit` (40-hex git sha), `config_sha256` | the exact software and configuration that ran |
| `artifacts` | `[{path, sha256}]` | for `device_verified` one sha must be a card artifact (the `.hef` `e69136d3…` for the detector; the pinned pose/face tflite shas for MediaPipe) |
| `dataset` | `manifest_id`, `manifest_sha256`, `split`, `consented`, `clips: [{id, sha256, subject, consent_ref}]` | never the `train` split; recorded footage must be consented; pseudonyms only |
| `ground_truth` | `method` (`live_observer` / `video_review`), `independent_of_system: true`, `clock`, `clock_uncertainty_s` ≤ 0.5, `annotators` | a cue schedule or the device's own output is never ground truth |
| `metrics` | `{name: {value, ci95: [lo, hi], n, status}}` | `status: ok` needs a value, an interval and `n`; `insufficient_data` / `no_data` carry no value. A real-data record above `synthetic_tests` needs at least one `ok` metric |

### Mapping onto `core/model_registry.yaml`

`fall_metrics.registry_preview(record)` builds, without writing anything:

* an `evidence_bindings` entry (`to_registry_binding`): id `<capability>.<report_id>`,
  `model_sha256` = the record's artifact that is also a card artifact, `dataset_manifest`
  = `dataset.manifest_id`, `metrics` = only the `ok` metrics, and a note naming the device,
  commit and config hash;
* a model-card `evaluation.evidence` item (`to_card_evidence`) of the record's
  `evidence_kind`, with `device`, `artifact_sha256`, `granularity`, `consented`.

It then runs the registry's own checks (`binding_violations`, the card evidence check,
and the tier support rule) and reports `supported_tier`. This is the V3 checklist in code:
`device_verified` needs `hardware_target == deployed_target` and a card artifact sha;
`validated_on_device` on a card needs event-level `on_device_hardware` evidence; a
float-ONNX measurement (sha `02d7ef7f…`) can never make the detector `device_verified`.

After review, a person copies the binding (and card evidence, if any) into the registry
and sets the claimed tier. Production use additionally needs a recorded approval.

## 2. Room annotation (`fall_v1.json`)

`schema: sensordyme.room.annotation`, `version: 1`, `domain: fall | room_presence`.
Clip fields: `subject`, `session`, `site`, `recorded_on`, `consent_ref` (all pseudonyms),
optional `occupants` with one `occupant_consent_refs` entry each.

* Fall events: `fall`, `fall_from_chair` (positive; `attrs.on_floor_s` required, so
  latency is reported from onset AND from when the person is on the floor), negatives
  `lie_on_bed`, `sit_down`, `bend_pick_up`, `kneel`, `leave_frame`, boundary
  `exercise_on_floor`, `controlled_lie_floor`.
* Room events: `person_enters`, `person_exits`, `over_capacity`, `restricted_zone_entry`,
  `lingering` (positive), `zone_boundary_near_miss`, `passing_through` (negative), plus a
  `counts` step series for count agreement (MAE per sample, exact-match share).
* `ignore` and `uncertain` spans work as in the in-cabin v2 format.

## 3. Scenario matrices (`fall_scenarios_v1.yaml`)

Two matrices, `fall` (module `fall_detection`, alert `fall`, sustain
`stillness_duration_s`) and `room_presence` (module `occupancy`). They load into the same
`Matrix` the in-cabin matrix uses and are scored by `evaluation/event_metrics.py`: recall
with Wilson and subject-bootstrap intervals, latency, false alerts per hour, alerts on
legitimate behaviour, boundary alerts, abstentions, all behind the power check (20
subjects, 60 events, 60 negative events, 3 exposure hours per cell). Below that the
report prints insufficient data and no claim.

The safety block is enforced: consenting healthy adults only, no children, no frail or
elderly participants, crash mats and a spotter for every fall, and `real_falls_claimed:
false`. A result from this matrix can say only "detects staged falls by healthy adults
onto mats, in these conditions". It is never evidence about real falls of elderly
people, frail gait, night falls without IR, or falls onto hard floors.

## 4. Hardware harness

### `mode_switch_smoke.py` (hardware plan step 0)

Read-only by default.

* `status`: GET only.
* `watch --expect NAME --source cloud|app|dashboard`: GET only. The operator switches in
  the app; the tool records when the device reports it, or a refusal, or a silent timeout.
* `switch --to NAME`: without `--yes` this is a dry run. It reads the device, checks the
  preset exists, prints the exact request and exits 4 without sending anything. With
  `--yes` it sends `POST /api/preset` once and polls `/api/health`, `/api/presets` and
  `/api/state`.

Outcomes: `converged`, `refused` (HTTP 400/409), `rejected` (a new preset
`last_rejection`), `degraded` (a `preset_switch` state of `degraded`/`failed`, when the
firmware reports one), `timeout` (silent failure), `already_active` (nothing tested).
Exit codes: 0 PASS, 1 FAIL, 2 BLOCKED, 3 SIMULATED, 4 DRY RUN. The token comes from
`SENSORDYME_TOKEN`, is never written, and is not sent over plain http to another host
unless `--allow-lan-http` is given. Run it on the device (`http://127.0.0.1:8899`).

Pass criterion for step 0: every supervised switch (all presets, local and cloud, bare
names, variants, full settings) either converges or gets an explicit refusal, and no
stale override follows a local switch (rerun `watch` for 2 poll intervals afterwards).

### `room_session.py` (hardware plan steps 2 and 3)

Modelled on `cabin_session.py`: `plan`, `run`, `score`. `run` is GET-only and refuses to
start if the device's module is not the matrix's module (switch first with
`mode_switch_smoke.py`). It records cue times, per-alert availability, an optional
people count (`--count-path`, only an integer the firmware actually reports), and the
device's event log. No frames, video or audio. `--fake` is a simulated dry run.

`score` without labels gives `diagnostic_cue_schedule` with every claim withheld.
`score --labels FILE` takes one independent `fall_v1` annotation of that session and gives
`verified_labels`; one session is still diagnostics. A claim needs verified labels across
enough sessions to pass the power check, written up as an evidence record (section 1).

## Not possible with current equipment or ethics

Real elderly falls, real infants, in-vehicle driving, animals or vehicles indoors, audio
alerts through a speaker, and multi-device or production-scale validation. Nothing here
changes that, and no record may claim otherwise.
