# Engineering status (living document)

Updated 2026-12-11. Branch `fix/auto-device-credential`. Labels: **measured**
(a number from a run), **simulated** (simulator/mock/synthetic), **not tested**.

## Done this cycle

| Area | Change | Evidence |
|---|---|---|
| Notifications | Confirmed fall / security-mode breach bypass the 20 s cooldown; repeats deduped; backend and iOS share one 26-case table | tests (backend + Swift), simulated |
| Dependencies | mediapipe 0.10.14 (removed from PyPI) -> 0.10.18; fresh installs resolve | identical model bytes; landmark parity on 300 images (docs/research/MEDIAPIPE_0_10_18_PARITY.md) |
| Release gates | gitleaks (pre-commit + CI), yanked-pin check, Python 3.11 CI leg, pip-audit | local runs; CI jobs not yet run on GitHub |
| Tests | xdist (`make test-fast`), Hypothesis properties, mocked pairing lifecycle, Playwright e2e tier (`make test-e2e`) | measured locally |
| Privacy fix | Deleting an account now revokes its phones' local access and clears their records | regression tests |
| Dashboard | 7 fixes found by the browser tier (token in URL, 401 handling, refusals shown, contrast) | e2e, headless Chromium, simulated device |
| Tracking | Shared tracker: motion prediction + tentative patience; ID switches 200 -> 96, false tracks 144 -> 34. Occupancy's PersonTracker: motion prediction, switches 271 -> 207 | synthetic benchmark (docs/research/TRACKING_BENCHMARK.md); no real footage, no Pi |
| Fall detection | Measured on real footage (CAUCAFall v5, GMDCSA-24, both CC BY 4.0): 50/129 falls (39 %), 8.6 false alarms per ADL hour (wide CI). No module change: the only better-sensitivity candidate (drop 0.4) added held-out false alarms | measured, staged falls, desktop CPU (docs/research/FALL_EVAL_CAUCAFALL.md) |
| Detector / pose baselines | Shipped decoder: COCO mAP50-95 0.239 (28 product classes); the opt-in `reference` decoder: 0.426 (half-cell anchor offset fixed). Grounding DINO (local Mac): useful as an optional event-snapshot verifier, not live. MediaPipe Pose: OKS AP 0.344, no pose on 28 % of photos | measured, image-level, float ONNX on Mac (docs/research/DETECTOR_BASELINE_2026-12.md); INT8 .hef not measured |
| Pairing → backend → account | Bluetooth pairing now tells the app which backend the device belongs to (sd-bind-v1), and the device vouches for the account (sd-claim-v1), so no claim code, token or server address is typed. The app's session is bound to its backend's id: it never sends the token to, or signs out because of, another backend. QR scan of the setup code. Defects D1–D5 and a first-pairing claim race fixed | Python real-backend tier 18/18, cross-language (Swift app code ↔ device Python) 12/12, simulator UI journeys; NOT on a physical iPhone or over a real Bluetooth link (docs/PAIRING_BACKEND_BINDING.md, docs/E2E_PAIRING_MATRIX.md) |
| UI tests | `UITEST_APP_PORT` lets the XCUITest tier run while a real backend holds 8787 | see final report for the run result |
| iOS | No dead controls; loading/empty/error states; Reduce Motion everywhere; 44 pt labelled icon buttons; Ask Jupiter provenance; Dynamic Type; Increase Contrast | run.sh + simulator screenshots |
| Data | `~/SensorDyme-Data` (configurable `SENSORDYME_DATA_ROOT`), guarded downloads, manifests, licence matrix, COCO val + Open Images subset, FiftyOne + Label Studio workflow, hard-negative pipeline, leak-proof splits | docs/datasets/ |
| Backup | `python -m cloud.backup` (online, verified, rotated, guarded restore); Litestream template + provider comparison | tests; Fly restore not rehearsed |

## Blocked or awaiting a decision

* **Pi 5 + Hailo-8L unreachable**: no hardware validation of the tracker,
  mediapipe 0.10.18, latency, thermals or deployment. Not tested.
* **Physical iPhone**: BLE pairing, Keychain on hardware, push delivery. Not tested.
* **On the hardware (2026-12-11)**: the Pi runs release 49fe539 with
  `auth: pop` (setup code generated on the device), and the owner's backend runs
  the same release. Checked on the device: the signed backend id is confirmed
  and recorded; the real PoP + sd-bind-v1 + attestation exchange runs with the
  device's own credentials (wrong code and replay refused; ids match the
  backend); recovery from reboot, a 60 s uplink block and a backend restart.
  Not yet done: a real Bluetooth link from a phone (the Mac's scan needs
  Bluetooth permission for the terminal app; the iPhone run is the owner's).
* **Detector decoder**: switching `accelerator.yolo_decoder` to `reference`
  is the single largest accuracy gain found, but changes every box and score
  on the device. Needs the Pi: run the INT8 .hef on the same images, then
  re-check the confidence gates before it becomes the default.
* **Fall sensitivity vs false alarms**: lowering the drop threshold to 0.4
  catches more held-out falls (26 -> 32 of 62) with more false alarms
  (3 -> 5). Owner decision; real-home ADL footage would settle it.
* **Off-site database replica**: provider choice and account (docs/BACKUP.md).
* **Restricted datasets** (UR Fall, NTU RGB+D, Le2i, State Farm for commercial
  use, ...): need licence permission (docs/datasets/LICENSING_MATRIX.md).

## Rollback

Every change above is a normal commit on this branch; revert the specific
commit. Device-side behaviour changes in this cycle: the shared tracker
defaults (revert `core/tracking.py` or set `tracking: {motion: false,
tentative_patience: null}` in the device config; PersonTracker takes
`motion=False`) and mediapipe 0.10.18
(the 0.10.14 wheel is no longer installable from PyPI, so rolling back needs
the archived wheel).
