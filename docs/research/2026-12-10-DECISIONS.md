# Open-source evaluation: decisions (2026-12-10)

Four research reports, done in parallel with implementation. Full matrices,
evidence and URLs are in the sibling files. A verdict here is a decision on how
the tool is used, not an install: nothing is adopted only because it is popular.

- [UI / UX](2026-12-10-ui.md)
- [Computer vision](2026-12-10-cv.md)
- [Architecture](2026-12-10-arch.md)
- [Testing and tooling](2026-12-10-testing.md)

Licence guardrail, unchanged from `docs/LICENSING.md`: no AGPL or GPL code on
the device or in the app. AGPL/GPL projects (Immich, AppFlowy, BoxMOT,
Ultralytics, YOLO-World, ESPHome's C++, trufflehog) are used as pattern
references at most.

## Verdicts

| Area | Candidate | Licence | Verdict | Used for |
|---|---|---|---|---|
| UI | UI/UX Pro Max | MIT | Reject | Generic agent-side data; would dilute the existing design system |
| UI | shadcn/ui, Motion, Magic UI, Tremor | MIT / Apache | Reject | React-only; native SwiftUI and `Theme.swift` already cover them |
| UI | Anthropic frontend-design skill | Apache-2.0 | Reference | Review rules only (web-oriented) |
| UI | Impeccable | Apache-2.0 | Adapt (agent-side) | Native audit rubric before UI milestones; nothing ships in the app |
| UI | Apple HIG, SF Symbols, Accessibility audit, Swift Charts, `.sensoryFeedback` | Apple | Adopt / extend | Native, no dependencies |
| UI | swift-snapshot-testing / AccessibilitySnapshot | MIT / Apache | Later / Reference | Need a hosted XCTest target first; start with UI-test screenshots |
| CV | ByteTrack association (copied, attributed) | MIT | Adapt | Replace greedy centroid matching in `core/tracking.py` (ID swaps); OC-SORT as challenger |
| CV | roboflow/trackers, supervision | MIT | Adopt on the Mac only | Evaluation harness (HOTA, IDF1), metrics; numpy>=2 conflicts with the device pin |
| CV | mediapipe 0.10.18, then Tasks API 1.3 | Apache-2.0 | Adopt (staged) | Unblocks fresh installs; then port off `mp.solutions` behind a parity gate |
| CV | Hailo zoo `mspn_regnetx_800mf` pose | Apache-2.0 | Adapt (later) | Body pose on the NPU from DAMO person boxes |
| CV | OWLv2 / Grounding-DINO-tiny | Apache-2.0 | Conditional | Mac-side verifier only with user authorization, only after per-type FP rates are measured, never suppressing fall/baby alerts |
| CV | Grounding DINO 1.5/1.6, YOLO-World, YOLOE, BoxMOT, zoo yolov8-pose | API / GPL / AGPL | Reject | Cloud-only or copyleft |
| Arch | Litestream | Apache-2.0 | Adopt | Backend SQLite durability (today: nothing backs it up) |
| Arch | Frigate review items | MIT | Adapt (pattern) | An `episodes` table: one timeline row per incident, reviewed state |
| Arch | Home Assistant repairs | Apache-2.0 | Reference | Health problems as actionable `issues[]` |
| Arch | go2rtc / MediaMTX | MIT | Reference | Only if remote live view becomes a goal; Pi 5 has no HW encoder |
| Arch | Matter, Improv, ESPHome | Apache / GPL | Reference | Confirms setup-code PoP pairing; SPAKE2+ if the code ever shortens |
| Arch | Tailscale / Headscale | BSD-3 | Adapt (fleet ops only) | Operator SSH, never customer-facing |
| Arch | Immich, AppFlowy, Scrypted | AGPL / mixed | Reference / Reject | Timeline-bucket idea only; CRDTs hide conflicts a one-owner config wants visible |
| Test | gitleaks + GitHub push protection | MIT | Adopt | One secret scanner; repository is public |
| Test | pytest-xdist | MIT | Adopt | Cut the ~14 min suite (after the live-data test fix below) |
| Test | hypothesis | MPL-2.0 | Adopt | Property tests for ingest parsers (`_alert_report`, `_finite`) |
| Test | Playwright (Python) | Apache-2.0 | Adopt (e2e tier) | `:8899` dashboard journeys, out of the default run |
| Test | Yanked-pin check | in-repo | Adopt (done) | `make check-yanked`; nothing else detects a yank |
| Test | py-spy | MIT | Adopt | Profiling on the Pi |
| Test | pytest-randomly, uv hash-locks, syft SBOM, ruff `S` rules, XCUITest on CI | various | Adapt | Nightly / release tiers |
| Test | trufflehog, detect-secrets, bandit, semgrep CE, osv-scanner | various | Reject / Reference | Overlap with chosen tools, or licence |

## Done in this pass (2026-12-10)

- `make check-yanked` (`scripts/check_yanked_pins.py`): finds `mediapipe==0.10.14` removed from PyPI.
- CI now runs on pushes to `integration/all`, the real default branch (it ran on `main` only).
- `tests/test_phase6_failure_matrix.py` no longer writes the live `data/monitoring.json` (prerequisite for xdist).
- Dynamic Type: 45 fixed point sizes in 18 files now scale; 9 justified exceptions are allowlisted and enforced by `tests/test_ios_dynamic_type.py`.

- Secret scan: full git history scanned with gitleaks 8.30.1; 18 findings, all triaged false positives (test vectors, redaction canaries, placeholder tokens, a Swift type name), fingerprinted in `.gitleaksignore`. Pre-commit hook and `make secrets-scan` added.
- Increase Contrast: text and line tokens in `SD.Colors` are adaptive (`Color.sdAdaptive`); high-contrast text is at least 7:1 and lines at least 3:1 on every surface, enforced by `tests/test_ios_contrast.py`.

Declined from the UI report: folding `SD.Motion.gentle`/`quick` into the spring
tokens. They are not duplicates: they are the non-movement (opacity, colour)
curves that `SD.Motion.resolved` keeps under Reduce Motion, while the springs
are removed. Merging them would change Reduce Motion behaviour for a cosmetic
token count.

## Queued, in order

1. gitleaks in CI (history scan is done and clean; pre-commit hook and `make secrets-scan` are in place).
2. pytest-xdist, measured before and after.
3. mediapipe 0.10.18 pin with hashes, verified rebuild; then the Tasks API port with a parity gate.
4. Snapshot matrix of device states at Large / AX XXXL / Increase Contrast in the UI tests.
5. ByteTrack in `core/tracking.py`, benchmarked against the current tracker on recorded detections.
6. Litestream for the backend database (needs an encrypted bucket: owner decision on provider).
7. Episodes table and health `issues[]`.
