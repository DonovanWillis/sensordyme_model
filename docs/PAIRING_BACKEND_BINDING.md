# Pairing → backend binding → automatic claim (`sd-bind-v1`, `sd-claim-v1`)

Status: **contract, 2026-12-11.** Implementation in progress; this file is the
single source of truth the device, backend and iOS work is written against.
Change it here first.

## 1. Problem

Pairing over Bluetooth already proves the phone holds the device (setup code,
`docs/BLE_PROOF_OF_POSSESSION.md`) and gets the device onto Wi-Fi. Three things
after that were still manual or wrong:

1. **Which backend.** The app found a backend by Bonjour discovery and its own
   build setting, never from the device it just paired. A backend reached by URL
   had its id never recorded, so when it went away the app adopted whichever
   other backend answered and **sent the user's session token to it**
   (reproduced 2026-12-10: UI tests 29/31/32 received a 401 from an unrelated
   backend on the same Mac).
2. **Claim code.** Adding the device to the account needed a code printed by
   `cloud/manage.py` and typed by the user. The device never knows it.
3. **Manual backend URL** in Settings as the recovery path.

## 2. Principle

The **device** is the anchor. It already reports to exactly one backend
(`cloud.base_url`) with its own key. After proof of possession, the device tells
the phone which backend it belongs to, and vouches (with its device key) that
this phone's account may own it. Discovery is only ever used to **re-find the
same backend id** at a new address; it never chooses a different backend.

## 3. Device: learning its backend's identity

* `GET {cloud.base_url}/v1/health` returns `{"ok", "service": "sensordyme-cloud",
  "id": <backend id>, "time"}` (exists). The uplink records `id` after a
  successful authenticated exchange (a 2xx ingest/poll), never from an
  unauthenticated answer alone, into `data/backend_binding.json`
  (`{"v":1, "url", "id", "seen_at"}`, mode 0600, atomic write).
* If a later authenticated exchange shows a different id at the same URL, the
  file is updated and the change logged (`backend_id_changed`, old → new). No
  secret is logged.

## 4. BLE: two new request types on the PoP channel (5d1e0007)

Only after the PoP session reaches `proven`; encrypted and authenticated with
the existing per-session AES-256-GCM keys and counters exactly like the
credential message (same framing, same replay rules). Refused in any other
state (`{"t":"error","code":"not_proven"}`). Never available with `auth: legacy`.

### 4.1 `backend?` → `backend`

```
phone → {"t": "backend?"}
device → {"t": "backend", "v": 1, "device_id": "SD-XXXXXXXX", "kid": "<16 hex>",
          "url": "<cloud.base_url>" | null, "backend_id": "<id>" | null,
          "seen_at": <unix s> | null}
```

`url` null: the device has no cloud uplink configured (local-only device).
`backend_id` null: configured but never confirmed (device has not reached it yet,
e.g. before Wi-Fi). The phone may ask again after the device has joined.

### 4.2 `attest` → `attestation` (`sd-claim-v1`)

```
phone → {"t": "attest", "challenge": "<64 hex>"}
device → {"t": "attestation", "v": 1, "device_id": "SD-…", "kid": "<16 hex>",
          "challenge": "<64 hex>", "tag": "<64 hex>"}
claim_key = HKDF-SHA256(ikm = cloud.device_key bytes, salt = "sensordyme/sd-auth-v1",
                        info = "claim-attest", length = 32)
tag = HMAC-SHA256(claim_key, "sd-claim-v1\nattest\n<device_id>\n<kid>\n<challenge>")
```

Same HKDF salt and `kid` derivation as `sd-auth-v1` (`core/command_auth.py`).
At most 3 attestations per PoP session; challenge must be 64 lowercase hex.
`{"t":"error","code":"no_cloud_key"}` when the device has no `cloud.device_key`.

### 4.3 Wire framing (final, 2026-12-11; supersedes the earlier §4.3 draft)

Framed like the existing `creds` message in `services/ble_pop.py`:

```
phone  -> {"op":"bind","iv":b64(12),"ct":b64(AES-256-GCM(K_enc, iv, P, aad = b"sd-bind-v1|request"  || T))}
device -> {"op":"bound","iv":b64(12),"ct":b64(AES-256-GCM(K_enc, iv, R, aad = b"sd-bind-v1|response" || T))}
P = canonical {"n":1,"t":"backend?"}   or   {"challenge":"<64 lowercase hex>","n":2,"t":"attest"}
R = the §4.1 / §4.2 reply object plus "n" echoed, or {"t":"error","code":c,"n":n}
    c in {no_cloud_key, bad_challenge, attest_limit, replayed, unknown_request}
canonical = json.dumps(obj, sort_keys=True, separators=(",",":"), ensure_ascii=False).encode()
```

* `n`: integer >= 1, strictly increasing per PoP session; the device refuses
  `n <= last` (`replayed`); the phone checks the echoed `n`.
* No proven session: plaintext `{"op":"error","error":"not_proven","message":...}`.
  A `ct` that fails authentication: plaintext `{"op":"error","error":"malformed"}`.
  An older device (unknown op) or `auth: legacy` (no 5d1e0007): "not supported",
  the app falls back to the typed claim code.
* Accepted in every state that holds a proven session (`proven`,
  `credentials_received`, `applied`, `failed`); never changes state.
* Timing: `proven` expires 120 s without credentials; after a successful join
  outside the reconfigure window Bluetooth closes ~10 s later. **Phone order:**
  right after `proven`, before sending Wi-Fi credentials: `backend?` → verify →
  bind; if signed in, `/v1/claims/challenge` → `attest`; hold the attestation;
  after join + association, on `needsClaim` POST `/v1/claims/attested`.

### 4.4 Backend id is signed (device side, §3)

`/v1/ingest` responses to a request that carried a nonce add `"backend_id"` and
`"backend_auth": {"v":"sd-bind-v1","kid","rn","id","sig"}`,
`sig = HMAC-SHA256(sd-auth-v1 command-mac key, "sd-bind-v1\nbackend\n<kid>\n<rn>\n<id>")`
(`rn` = the request nonce). The device verifies before writing
`data/backend_binding.json`. Legacy responses are unchanged.

## 5. Backend endpoints (session-authenticated, `X-SD-Session`/bearer as today)

* `POST /v1/claims/challenge` → `{"challenge": <64 hex>, "expires_at": <unix s>}`.
  Stored server-side bound to the user id; TTL 300 s (covers a 120 s join plus association); single use; at most 5 open
  per user (oldest dropped).
* `POST /v1/claims/attested` body `{"device_id", "kid", "challenge", "tag"}`:
  1. challenge exists, belongs to this user, unexpired, unused → else 400
     `challenge_invalid` (mark used on every attempt that reaches step 2+);
  2. device found by `kid` (current or previous key) **and** its hardware id
     equals `device_id` → else 404 `device_unknown`;
  3. tag verifies (`hmac.compare_digest`) → else 403 `attestation_invalid`;
  4. owner null → set owner = user, 200 `{"device_id": <int>, "claimed": true}`;
     owner == user → 200 `{"device_id", "claimed": false, "already_owned": true}`
     (idempotent); other owner → 409 `owned_elsewhere` (no detail about who).
  Rate limit: same bucket as `/v1/devices/claim`.
* `/v1/devices/claim` with a typed code **stays** (legacy devices, fallback).

## 6. iOS

1. **Session is bound to a backend id.** Sign-in/sign-up/refresh record the
   backend's `/v1/health` id with the session. The bearer/session token is only
   ever sent to a base URL whose current `/v1/health` id equals the bound id. A
   different id is never adopted silently and never receives the token; the app
   says "Your SensorDyme server isn't reachable" (and offers Retry), not
   "session expired".
2. **Onboarding:** after `proven`, ask `backend?`. If `url` is set, verify
   `GET url/v1/health` (id must equal `backend_id` when the device gave one) and
   make that the account backend. If the phone is signed in to a *different*
   backend id, stop and say so (never cross-claim). After join + association:
   `needsClaim` and device supports `attest` → challenge → BLE `attest` →
   `/v1/claims/attested`, no user input. The claim-code field is only shown for a
   device without PoP/attest support (legacy), behind "Enter a claim code instead".
3. **Setup code:** scan the label's QR (`SDSETUP:1:<device id>:<code>`) with the
   camera; typing/pasting stays as the fallback. The code is never logged or
   stored after the session.
4. **Discovery** re-finds the bound id only (`BackendResolution.chooseBackend`
   with the remembered id always set once bound).
5. **Manual backend URL** moves under Settings → Diagnostics → Advanced, with
   the existing check-before-save; no onboarding or error message points to it.

## 7. Failure behaviour (user-facing state must be the true state)

| Situation | App shows | Does |
|---|---|---|
| Bound backend unreachable | "Can't reach your SensorDyme server" + Retry | bounded backoff with jitter (existing policy), local camera path keeps working |
| Bound backend at a new IP | nothing (recovers) | Bonjour finds the same id; base URL updated |
| Another backend present, bound one absent | same as unreachable | never sends the token, never adopts |
| Session expired / refresh refused (401 from the **bound** id) | "Signed out — sign in again" | only then |
| Device owned by another account | "This SensorDyme belongs to another account" | no retry loop |
| Attestation refused / device unknown to backend | plain reason + "Enter a claim code instead" | no silent fallback |

## 8. Security notes

* Nothing new is secret on the air: `backend` is inside the PoP channel; the
  claim tag is bound to a single-use, user-bound, 300 s challenge, so a captured
  attestation cannot claim for another user or be replayed.
* Possession of the setup code (physical label) is what authorises the claim —
  the same trust as the printed claim code it replaces, with the device key
  (never transmitted) proving the device is the registered one.
* `auth: legacy` devices get neither message (no proof the phone holds the
  device); they keep the typed claim code.
