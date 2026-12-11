# End-to-end matrix: pairing -> backend binding -> claim

Status: **2026-12-11**, against `docs/PAIRING_BACKEND_BINDING.md`
(`sd-bind-v1`, `sd-claim-v1`) as integrated on `fix/auto-device-credential` at
e05eaf4 (backend + device e67dd89, iOS c063378), with this branch's tests on
top. One row per customer-journey scenario. "Actual" is what the runs listed
at the end showed. Every scenario now runs as a plain test: no expected
failures remain.

## Tiers

| Tier | What runs | What is real | How to run |
|---|---|---|---|
| **a** Python, real backends | `tests/test_e2e_pairing_backend.py` | Two real backends (`cloud/app.py` via `python -m sim.backend`, uvicorn, ephemeral loopback ports, own DB and JWT secret, FIXED distinct backend ids `bk_7e57a0000001` / `bk_7e57b0000002`, the SAME email and password on both); the device's real Bluetooth provisioning + proof-of-possession code (`sim.ble_peripheral`, simulated radio over loopback TCP), which starts the real device runtime (`sim.virtual_device`, SIMULATED camera) against backend A once it joins Wi-Fi. Phone side: `sim/ble_central.py` + plain HTTP. | `SD_E2E_PAIRING=1 python -m pytest tests/test_e2e_pairing_backend.py -rxXs` (~70 s; opt-in, skipped in the unit run with that reason) |
| **b** XCUITest | `ios/UITests/OrynJourneysUITests.swift` test33-39 (+ the existing journeys) | The real app (Debug, iOS Simulator) against the uitest stack (`scripts/sim/uitest_control.py`): real backend A behind the fault proxy, optional real backend B, the virtual device; for pairing, the in-app simulated BLE transport (`-orynSimulatedBLE`, `BLESimulatedTransport.swift`) talking to `sim.ble_peripheral`. Not a radio test. | `SIM_PY=<venv python> UITEST_APP_PORT=8788 scripts/sim/ios_uitest.sh OUT SIM_UDID [-only-testing:...]` |
| **c** mocked | only where nothing else can reach: none added here (the app-side resolution rules are covered by the iOS agent's `ios/Tests`) | | |

Not-yet-implemented contract steps run as **expected failures with the
reason** (pytest `xfail` detected from what the code offers; XCTest
`XCTExpectFailure`, strict, via `Stack.expectingContractGap` /
`Stack.expectingBackendBindingDefect`). They are never skipped silently; a
strict expected failure that starts passing fails the run, so the marker is
removed when the feature lands. `ios_uitest.sh`'s summary shows them as
`XFAIL (expected failure)` with the reason.

## Harness rules (why a test can always tell which backend answered)

* Every stack backend writes its fixed id to `.backend_id` before starting, and
  the controller refuses one whose `/v1/health` says otherwise.
* The proxy logs every app request with the backend id that answered
  (`proxy.log`: `#seq METHOD path -> status [mode] backend=<id>`; for
  `/v1/health`, the id in the reply). `GET /proxy/requests?since=N` gives the
  same to the tests; `assertOnlyStackBackend` uses it.
* Every app launch passes `-orynBackendAllow <A>,<B>` (Stack.swift
  `backendAllowArguments`; the DEBUG-only argument the iOS agent is adding), so
  discovery can never adopt a backend outside the stack, such as a developer's
  real backend on the same Mac. Until the app honours it, an app request to a
  foreign backend shows up as *no* proxy traffic, and the journeys say so.
* New controls: `POST /backend/restart` (same data, id, port),
  `POST /backend-b/start[?mdns=1]` / `/backend-b/stop` (second real backend,
  own port 8798, same credentials; `mdns=1` publishes it as
  `_sensordyme-api._tcp`, bound to 0.0.0.0, so discovery is exercised for
  real), `POST /device/ip-change` (device back with its local API on 8900),
  `POST /fresh?claimed=0&ble=1` + `GET /ble/label` + `POST /ble/stop|start`
  (unpaired device reachable over simulated Bluetooth on 8791),
  `POST /session/revoke?token=`, `POST /backend/restart?rotate_secret=1`
  (new JWT secret: every session becomes invalid).
* Expected-failure helpers for future gaps: `Stack.expectingContractGap` and
  `Stack.expectingKnownDefect` (strict `XCTExpectFailure`; the environment
  switches `ORYN_UITEST_CONTRACT_DONE=1` / `ORYN_UITEST_DEFECTS_FIXED=1`, passed
  through by `ios_uitest.sh`, run them plain). Since the integration at e05eaf4
  no journey is marked: every scenario runs as a plain test.

## Matrix

Legend: **PASS**; **XFAIL-NI** expected failure, contract step not implemented
yet; **XFAIL-DEFECT** expected failure, known product defect (D-numbers below);
**FAIL**; **BLOCKED**. "Real" = real backend + real device code; "Sim" = the
simulated radio / camera / in-app BLE transport; "Mock" = a stand-in.

| # | Scenario | Tier | Test | Initial state | Action | Expected | Actual | Result | Real / sim / mock |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Fresh app, no device | a | `test_s1_fresh_account_has_no_device` | new account on A | GET /v1/devices | empty list | empty | PASS | real backend |
| 1 | | b | `test03_Discovery` (first screen), `test33_BluetoothPairingToBackend` | new account, unpaired device | launch signed in | empty account says so; setup reachable | as expected | PASS | real app + backend, sim BLE |
| 2 | Discover | a | `test_s2_s3_discover_and_select_the_unpaired_device` | device advertising | scan | advertisement with an id | seen | PASS | real device BLE code, sim radio |
| 2 | | b | `test33_BluetoothPairingToBackend` | as above | Bluetooth setup | the device is listed (`setup.connect`) | as expected | PASS | sim BLE transport |
| 3 | Select | a | `test_s2_s3_...` | found | connect, read device info | the device says its id; no key or claim code on the air | as expected | PASS | real code, sim radio |
| 3 | | b | `test33_...` | found | Connect | setup code asked | as expected | PASS | sim BLE |
| 4 | Pair (setup code, proof) | a | `test_s4_s5_s6_pair_send_wifi_and_device_reports_to_its_backend` | connected | hello/proof | mutual proof `proven` | proven | PASS | real PoP code |
| 4 | | b | `test33_...` | code asked | type code, Continue | Wi-Fi list | as expected | PASS | sim BLE |
| 5 | Wi-Fi | a | `test_s4_s5_s6_...` | proven | sealed creds | `accepted`, status `online` on that SSID | as expected | PASS | real provisioning code, VirtualWifi |
| 5 | | b | `test33_...` | Wi-Fi list | pick network, password, Connect | joins | as expected | PASS | sim |
| 6 | Device joins | a | `test_s4_s5_s6_...` | creds accepted | wait | runtime reports to A with its key; unowned; B never hears of it | as expected | PASS | real runtime + backend |
| 6 | | b | `test33_...` | | | controller sees the device report to A | as expected | PASS | real |
| 7 | Correct backend discovered | a | `test_s7_device_records_which_backend_it_reports_to` | device reporting to A | read `data/backend_binding.json` | `{v:1,url:A,id:A}`, 0600 | `{v:1,url:A,id:A}`, 0600 | PASS | real device |
| 7 | | a | `test_s7_device_tells_the_phone_its_backend_over_ble` | proven session | BLE `backend?` | url = A, id = A, verified at A's /v1/health | url = A, id = A (D5 fixed) | PASS | real device code |
| 7 | | a | `test_s9_s20_backends_have_distinct_ids_and_a_session_is_per_backend` | A and B up | /v1/health | each names its own id | as expected | PASS | real |
| 8 | Auto enroll / auth (claim) | a | `test_s8_s25_automatic_claim_with_device_attestation` | device joined, account signed in | challenge -> BLE attest -> /v1/claims/attested | claimed; again -> already_owned; replay -> 400 | claimed; already_owned; replay refused | PASS | real |
| 8 | | a | `test_s8_attested_claim_refusals` | | forged tag / unknown device / other owner | 403 / 404 / 409 owned_elsewhere, no detail | as expected | PASS | real backend, contract-formula tag |
| 8 | | b | `test34_AutomaticClaimNoCode` | joined | wait | no claim-code field; device on the account by itself | no claim-code field or offer; the device is on the account by itself; nothing asks for a token or URL | PASS | sim BLE |
| 9 | Session | a | `test_s9_s20_...` | account on A | login; use token on A and B | 200 on A, 401 on B (same email) | as expected | PASS | real |
| 9 | | b | every journey (`-orynSession`), `test38_ReopenReconnects` | | | | see 13/14 | | real |
| 10 | Correct device loaded | a | `test_s10_s11_s23_claimed_device_is_the_right_one_with_status` | claimed | GET /v1/devices | exactly one, hardware_id = the paired one | as expected | PASS | real |
| 10 | | b | `test33_...` | claimed | Done | card listed, Online; every request answered by A | as expected | PASS | real |
| 11 | Camera + status | a | `test_s10_s11_s23_...` | claimed | wait | online, status.monitoring_state reported | as expected | PASS | real runtime, sim camera |
| 11 | | b | `test04_Ready`, `test29_OfflineLocalCamera`, `test30_PresentationMode` | | | | 04, 29, 30 pass | PASS | sim camera |
| 12 | Events from correct backend | a | `test_s12_s20_events_come_from_the_devices_backend_only` | claimed on A | events on A; same path on B | 200 on A; 403/404 on B | as expected | PASS | real |
| 12 | | b | `test18_AlertHistory`, `test23_DriverSafetyCard` | | | | 18 pass; 23: device applies the stricter setting and the app confirms "running ... monitoring normally" (D3, D4 fixed), event in history | PASS | real backend, sim scenario |
| 13 | Close / reopen | b | `test38_ReopenReconnects` | signed in, device online | terminate, relaunch with no arguments | straight to the device, Online, no sign-in; only A answered | straight to the device, Online, no sign-in, only A answered | PASS | real |
| 14 | Auto reconnect | b | `test38_...`, `test17_Recovery`, `test19_InvalidResponses` | | | | 17, 19, 38 pass | PASS | real |
| 15 | Session expiry / invalid | a | `test_s15_revoked_session_is_refused_and_a_new_one_works` | token | logout, reuse | 401, new login works | as expected | PASS | real |
| 15 | | b | `test39_RevokedSessionSignsOut` | signed in | `/backend/restart?rotate_secret=1` (every session invalid; revoking only the launch token proves nothing, the app refreshes it at launch) | back at sign-in, says why | back at sign-in with the reason | PASS | real |
| 16 | Backend restart | a | `test_s16_s21_backend_unavailable_then_restarted_same_identity` | claimed, online | stop A 5 s, start same data | same id, session valid, device reports again | as expected | PASS | real |
| 16 | | b | `test35_BackendRestart` | device screen | `/backend/restart` | reloads from A, no sign-out, All clear | devices reloaded from A (200), All clear, still signed in, only A answered | PASS | real |
| 17 | Device IP change | a | `test_s17_device_address_change_keeps_identity_and_account` | claimed | runtime restarts with another local address | one row, same id and account, reports again | as expected | PASS | real |
| 17 | | b | (none yet) | | `/device/ip-change` exists | the app re-finds the device by id (Bonjour) | not written: the stack's devices are not on mDNS | BLOCKED (needs device mDNS in the stack; same LAN-exposure question as backend B) | |
| 18 | Wi-Fi drop | a | `test_s18_wifi_drop_goes_offline_then_recovers` | online | device process gone, then back | offline within 90 s, online again | as expected | PASS | real |
| 18 | | b | `test15_Offline`, `test16_Stale`, `test17_Recovery` | | | | pass | PASS | real |
| 19 | Unauthorized device | a | `test_s19_wrong_setup_code_is_refused_and_nothing_is_sent` | | wrong setup code | refused before anything is sent | as expected | PASS | real PoP |
| 19 | | a | `test_s19_unknown_device_key_is_refused_by_the_backend` | | ingest with an unknown key | 401/403 | as expected | PASS | real |
| 20 | Multiple backends, never the wrong one | a | `test_s9_s20_...`, `test_s12_s20_...`, `test_s10_...` (B has no device) | A and B, same credentials | token / device across backends | B refuses A's token, has no device | as expected | PASS | real |
| 20 | | b | `test36_SecondBackendNeverAdopted` | B up on mDNS; A down | wait | "can't reach", never signed out, never adopts B | "Can't reach" shown, not signed out, Retry back to All clear; B never answered an app request | PASS | real B on mDNS |
| 20 | | b | `test20_ErrorMessaging` (+ proxy-id check), `test29`, `test31`, `test32` | A down | | | stays on A (session bound to its id), says it can't reach the server, Retry recovers; every request after Retry answered by A | PASS (D1 fixed) | real |
| 21 | Backend unavailable | a | `test_s16_s21_...` | | A stopped | connection refused (never an auth answer); device keeps running | as expected | PASS | real |
| 21 | | b | `test20_ErrorMessaging` | | proxy down | "Can't reach the server" + Retry recovers | as expected | PASS | real |
| 22 | Malformed / incompatible backend | b | `test19_InvalidResponses`, `test27_UnreadableReplies` | | garbage, HTML, empty, 500, 502 | said in words, last good data kept | pass | PASS | proxy-injected faults (mock replies in front of a real backend) |
| 23 | Already-enrolled device | a | `test_s10_s11_s23_...` (code), `test_s8_s25_...` (attest) | owned by this account | claim again | 200 idempotent / already_owned | as expected (both) | PASS | real |
| 24 | Interrupted pairing + retry | a | `test_s24_interrupted_pairing_then_retry` | proven | link drops; new hello | proves again at once | proves again at once | PASS (D2 fixed) | real PoP code |
| 24 | | b | `test37_InterruptedPairingRetry` | Wi-Fi list | device powers off; back on; Search again | failure said; retry pairs | `setup.failure` shown, Search again, re-proved at once (D2 fixed), paired | PASS | sim BLE |
| 25 | Never asked for a backend token | a | `test_s2_s3_...` (no secret on the air), `test_s25_legacy_device_gets_no_bind_messages` | | | | as expected | PASS | real |
| 25 | | b | `test34_AutomaticClaimNoCode` | | whole flow | no claim code, token or URL field | no claim-code field or offer; the device is on the account by itself; nothing asks for a token or URL | PASS | sim BLE |

## Defects (sent to "main")

* **D1** (iOS, contract §6.1/§6.4): the session is not bound to the backend id.
  With the stack's backend unreachable, Bonjour discovery adopts another
  backend (in practice the developer's real one on the same Mac), sends it the
  token, gets 401 and shows "Signed out — your session has expired". Root cause
  of UI tests 20, 29, 31, 32. Evidence: proxy.log shows no app request after
  Retry; the app ends at sign-in. iOS agent fixing; `-orynBackendAllow` asked for.
* **D2** (device, `services/ble_pop.py` / `ble_gatt.py`): after a proof, a dropped
  Bluetooth link leaves the PoP session PROVEN; every new `hello` is refused
  `busy: setup is proven` until `proven_ttl_s` (120 s). Expected: the proving
  central's disconnect resets to ADVERTISING.
* **D3** (catalog vs role floor, `presets.yaml` / `core/roles.py`): the
  driver_safety settings allow phone_use 4.0, drowsy 3.0, distraction 5.0,
  eyes_down 4.0 s, above the role's floors (2.0/2.0/3.0/2.5); the device refuses
  them ("exceeds the safety floor"). Found by test23.
* **D4** (iOS, `ActivationStatus.evaluate`): compares the device's reported
  preset with the expected one after splitting only on ":", not on
  "@settings", so a settings change the device applied (backend confirmed it in
  4 s, reproduced against a real backend) never shows as confirmed. test23 runs
  it as XFAIL-DEFECT (`Stack.expectingKnownDefect("D4")`) until the fix.
* **D5** (sim, `sim/ble_peripheral.py`): the virtual peripheral never sets
  `service.backend_info` / `service.cloud_key` (the device runtime does), so
  `backend?` answers url=null and `attest` answers `no_cloud_key`. This blocks
  scenarios 7 (BLE) and 8/25 in tiers a and b even with the contract code
  merged. Found in the integration run below.

Status at e05eaf4: D1-D5 are all fixed (D1, D3, D4 in the iOS work, c063378;
D2 in the device work, e67dd89; D5 by main in `sim/ble_peripheral.py`), and the
tests that showed them now pass as plain tests. Main also fixed a race the
attested claim would hit on a real first pairing: /v1/claims/attested answered
404 `device_unknown` for a brand-new device whose first report had not yet
arrived (now matched by key id).

## Pre-existing UI failures: root causes

| Test | Failure | Root cause | Stale test or product? | Fix |
|---|---|---|---|---|
| test09_PresetReject (flaky) | "the details open" (`:194`) | The M14 lost-tap class: `tap()` synthesized as touch-down/up with the system-gesture gate between them on a loaded Mac; the row never opened (log shows "Synthesize event", nothing after). Passes alone. | test | `fingerTap` (a finger's short press) for the row and Done |
| test20_ErrorMessaging | banner never went away after Retry (`:395`) | D1: the app had moved to another backend | product (D1) | ran as XFAIL-DEFECT until the fix; plus an assertion that requests after Retry are answered by the stack's id. Passes since e05eaf4 |
| test23_DriverSafetyCard | "the DEVICE confirms, not the tap" (`:424`) | Since e952852 ("sends only changed settings") the running mode with unchanged settings is not re-sent: the button reads "Running on <device>" and is disabled; the tap did nothing | test (intentional change) | change a setting (stricter phone-use time), check the button becomes "Save settings", then the device's confirmation |
| test24_CompanionNode | "Simulated tests" lacked "Experimental"/"Not yet validated" (`:462`) | e952852 "one honest validation vocabulary": EvidenceRung labels (`CapabilityTier.swift`) | test (intentional change) | expect "Simulated tests", never "Verified" or "Validated for production" |
| test25_PerceptionDegraded | label "Warning" (`:484`) | `Label(text, systemImage:)` exposes its icon and its text as two elements with the same identifier; `firstMatch` was the icon (`exclamationmark.triangle` speaks "Warning") | test | match the element with that identifier whose label names "Object detection" |

## Runs

All on this branch rebased onto e05eaf4 (commit 774686e plus the two harness
fixes in the next commit), simulator iOS 26, app port 8788, never 8787.

| Run | What | Count | Result |
|---|---|---|---|
| tier a | `SD_E2E_PAIRING=1 pytest tests/test_e2e_pairing_backend.py` | 18 collected | **18 passed**, 0 xfail, 52.6 s (without `SD_E2E_PAIRING`: 18 skipped with the reason) |
| tier b, full | `scripts/sim/ios_uitest.sh` (all 40 UI tests, one xcodebuild, no retries) | 40 | 38 passed, 2 failed: test23 and test36, both test or harness faults (below) |
| tier b, re-run | test20, 23, 29, 31, 32, 36 after the two fixes (every journey that takes the backend away, plus 23) | 6 | **6 passed** |

The two failures of the full run, both ours and fixed:

* **test23** `XCTAssertTrue failed - Selected`: with D4 fixed, the confirmation
  now appears, and it is a `Label`. Its icon (`checkmark.circle.fill`, which
  reads as "Selected") and its text share the identifier, and `firstMatch`
  was the icon (the same pattern as test25). The test now matches the element
  whose label says "running".
* **test36**, no "Can't reach" banner within 60 s: a harness fault.
  `/mode?m=down` closed the proxy's listening socket, but HTTP/1.1 keep-alive
  connections the app already held were still served (proxy.log showed
  `[down] -> 200`), so the backend never looked down to the app. The proxy now
  drops any request that arrives while the mode is down.

Earlier runs (before the integration), for the record: at da30549 the
pre-existing failures 20/23/24/25 + flaky 09 were diagnosed (table above);
09/24/25 passed after their test fixes. 20/29/31/32/36 ran as XFAIL-DEFECT D1,
23 as XFAIL-DEFECT D4, 34 as XFAIL-NI. Tier a was 12 passed + 6 xfailed. On a
scratch overlay of 2de3943 + 9a77c24 it was 15 passed, 3 failed: D5 found
there.
