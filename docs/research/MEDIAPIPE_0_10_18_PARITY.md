# mediapipe 0.10.14 -> 0.10.18: parity evidence (2026-12-10)

**Why:** every file of `mediapipe==0.10.14` was removed from PyPI (found
2026-12-09, `docs/DEPLOYMENT.md`). Existing installs kept working, but a fresh
Mac or Pi install, and any reprovisioning, could not resolve. 0.10.18 is the
newest release that still ships the legacy `mp.solutions` API this code uses
(1.x has only the Tasks API) and has cp311 wheels for macOS and Pi aarch64.

**Decision:** pin 0.10.18 now (no code change); port to the Tasks API later
behind the same parity gate (`docs/research/2026-12-10-DECISIONS.md`).

## 1. The model files are byte-identical

`core/model_registry.yaml` pins six bundled `.tflite` files by sha256, and the
device verifies them at install and at every boot (a mismatch refuses that
graph). All six match the existing pins in BOTH 0.10.18 wheels:

| File | macOS (installed) | Pi `cp311 manylinux_2_17_aarch64` wheel |
|---|---|---|
| face_detection_short_range | match | match |
| face_landmark_with_attention | match | match |
| palm_detection_full | match | match |
| hand_landmark_full | match | match |
| pose_detection | match | match |
| pose_landmark_full | match | match |

The Pi wheel's own sha256 (`a251c9ab…aa5b65`) is the one pinned in
`requirements-device.lock`.

## 2. The landmarks agree

`research/mediapipe_parity/dump_landmarks.py` ran FaceMesh
(refine_landmarks=True), Pose and Hands with the device modules' settings,
`static_image_mode=True`, on the same 300 images (seeded sample, seed
20261210) under each version; `compare_landmarks.py` compared them. Images:
the local State Farm driver dataset validation split (640x480 in-cabin RGB,
used here for evaluation only; not redistributed). Mac, Apple silicon.

| Measure | Result | Gate |
|---|---|---|
| Face detected (agreement) | 166 both, 134 neither, 0 disagree: 1.000 | >= 0.97 |
| Face landmark error, px | mean 0.00, p95 0.01, max 0.07 | p95 <= 3.0 |
| Pose detected (agreement) | 294 both, 6 neither, 0 disagree: 1.000 | >= 0.97 |
| Pose landmark error, px | mean 0.05, p95 0.20, max 9.87 | p95 <= 6.0 |
| Eye aspect ratio delta (drowsiness signal) | mean 0.0001, p95 0.0005, max 0.0011 (n=332) | p95 <= 0.02 |
| Hand count agreement | 1.000 | >= 0.97 |

**PARITY GATE: PASS.** Reproduce:

```bash
python research/mediapipe_parity/dump_landmarks.py --images data/state_farm/dataset/val --n 300 --out a.json   # in each venv
python research/mediapipe_parity/compare_landmarks.py a.json b.json
```

## 3. A fresh Pi install resolves again

`pip download --require-hashes --only-binary=:all:` for cp311 aarch64
(manylinux up to 2_36, Debian 12) over the regenerated
`requirements-device.lock`: all 41 packages downloaded and hash-verified
(301 MB). The only lock changes are `mediapipe 0.10.14 -> 0.10.18` and a new
`sentencepiece==0.2.3`; every other package is constrained to its previous
locked version. `make check-yanked` is clean.

## Not verified

- **Not run on the Pi.** The Pi was unreachable. Install and boot-time artifact
  verification on the device are expected to pass from the evidence above but
  are **not tested on real hardware**.
- Video-mode (tracking) behaviour was not compared, only per-image output.
- This is parity with 0.10.14, not an accuracy evaluation: the registry cards
  stay `unevaluated` with their existing shipping exception.
