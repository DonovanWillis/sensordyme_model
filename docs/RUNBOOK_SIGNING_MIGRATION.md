# Runbook: move a device to required signing and rotate its key

This runbook moves a device from bearer authentication to `sd-auth-v1`
required signing, then retires the key that travelled in cleartext. The
contract is `docs/DEVICE_AUTH_CONTRACT.md`. This document only sets the
operational order.

**Status:** this is a procedure. It has not been run on the production
backend or the Pi. Every step that touches the Pi, the LaunchAgent or the
production database needs the owner's live approval. None of these steps is
a repo edit. The repo carries only the tooling (`cloud/manage.py`) and this
text.

The order was dry-run against a simulated device: the real `cloud/app.py`
with the real `CloudUplink`, in
`tests/test_manage_rotate_key.py::test_runbook_dry_run_against_a_simulated_device`.

## Why

A read-only check during the audit (finding A7-2) found:

* The backend runs `SENSORDYME_DEVICE_AUTH=permissive`. It already signs every
  command envelope.
* The Pi runs the default `cloud.command_auth: permissive` over plain
  `http://sensordyme-backend.local:8787`. Every poll, about every 2 s, it
  sends its root device key as an `X-Device-Key` bearer header.
* In the database, device 1 has `last_auth='bearer'` and `auth_nonces` is
  empty.

**So the current device key must be treated as compromised.** Both request
and command MAC keys are derived from it. In `permissive` mode, an on-path
host can also strip an envelope and the device obeys the unsigned command.

## Commands used

Run every backend command on the Mac, from the repo, against the production
database. Set `SENSORDYME_DB` to the production database path.

| Command | Effect |
|---|---|
| `python cloud/manage.py list-devices` | Shows `kid`, `auth=signed\|bearer`, `(required)` and `rotating-from=` for each device |
| `python cloud/manage.py require-signed <id>` | That device must sign. Refused until `auth=signed` |
| `python cloud/manage.py allow-bearer <id>` | Undoes `require-signed` |
| `python cloud/manage.py rotate-key <id> [--key-file PATH]` | Issues a new key. See below |
| `python cloud/manage.py revoke-previous-key <id>` | Closes the rotation. The old key is then refused as `revoked_key` |

`rotate-key`:

* **It never prints the key.** It writes the key to a new 0600 file. The
  default is `<database dir>/keys/device-<id>-<kid>.key`. Use `--key-file` to
  choose the path, for example on an encrypted volume. It refuses to
  overwrite an existing file. If the file cannot be written, nothing is
  rotated.
* **It refuses a device whose `last_auth` is `bearer`.** The previous key is
  accepted only for signed requests, so a bearer device would be locked out.
  `--force` exists for recovery only. Do not use it in this runbook.

## Step 0: prerequisites

1. **Land the preset fixes first** (work packages WP2, WP3 and WP5). Then clear
   or supersede the stale 154-character `desired_preset` through a reviewed
   action. If you skip this, the raised preset limit switches the Pi to
   `driver_safety` as soon as it next accepts a command.
2. **Check the clocks.** NTP must be synchronized on the Pi
   (`timedatectl show -p NTPSynchronized`), and the Pi and Mac clocks must
   agree within the 300 s skew window.
3. **Run the tests** on the code you are deploying:
   ```
   pytest -q tests/test_command_auth.py tests/test_command_auth_backend.py \
     tests/test_command_auth_uplink.py tests/test_m6_security_uplink.py \
     tests/test_manage_rotate_key.py tests/test_m12_*.py
   ```
4. **Record a baseline.** Save the `list-devices` output, the
   `auth_nonces` row count, and the last 7 days of Pi journal lines that
   match `refused a remote command` or `does not sign`.

## Step 1: backend permissive and signing

This is already in place. The backend accepts both bearer and signed
requests, and signs whenever a request carries a nonce. Nothing to do.

## Step 2: Pi only, `cloud.command_auth: required`

*Live approval needed.*

1. In the Pi's `config.yaml`, set `cloud.command_auth: required`.
2. Restart the `sensordyme` service.

From then on the device sends `X-SD-Auth` only, and never sends the key.

**Check within 1 or 2 polls:**

* `list-devices` shows `auth=signed` for the device.
* The `auth_nonces` count grows.
* `backend.log` has no `device auth refused` lines.
* The Pi journal has no `missing_signature` or `clock_skew` refusals.
* A harmless command converges, for example re-sending the active preset.

**Rollback:** set `cloud.command_auth: permissive` and restart.

## Step 3: backend per-device enforcement

```
python cloud/manage.py require-signed 1
```

This is refused unless `last_auth` is `signed`. Do not pass `--force`.

**Check:** `GET /v1/devices` returns `credentials.signature_required: true`
for the device, and `list-devices` shows `auth=signed(required)`. Any bearer
request with the old key is now refused as `device_auth_signature_required`.

**Rollback:** `python cloud/manage.py allow-bearer 1`.

## Step 4: rotate the key

The old key was readable on the LAN for weeks, so replace it.

1. Rotate on the backend:
   ```
   python cloud/manage.py rotate-key 1 --key-file <path>
   ```
   This refuses if the device is still bearer. In that case go back to
   step 2.
2. Update the Pi:
   * put the new key (the contents of `<path>`) in `cloud.device_key`, or in
     the key file described in `docs/CREDENTIAL_STORAGE.md`;
   * put the old key in `cloud.previous_device_key`;
   * restart.

   Copy the key over SSH or by hand. Never paste it into a chat, a ticket or
   a shell history.
3. **Check:** ingest returns 200, and `list-devices` shows `kid=<new kid>`
   with `rotating-from=<old kid>`.
4. Close the rotation:
   ```
   python cloud/manage.py revoke-previous-key 1
   ```
5. **Check:** a request signed with the old key is refused as
   `device_auth_revoked_key`. The device keeps ingesting with the new key.
6. Clean up:
   * remove `cloud.previous_device_key` from the Pi;
   * delete the key file on the Mac.

**Never rotate while the device is still bearer.** `rotate-key` enforces
this, unless `--force` is given.

**Rollback:** before step 4.4, the old key still works for signed requests,
so put it back in `cloud.device_key` and restart. After step 4.4 there is no
rollback to the old key. Rotate again instead.

## Step 5: backend `SENSORDYME_DEVICE_AUTH=required`

*Live approval needed.*

1. In the backend LaunchAgent environment, set
   `SENSORDYME_DEVICE_AUTH=required`.
2. Reload the agent.

Device 2 has never connected, so it will be refused. That is expected: it
must start in `required` when it is provisioned.

**Rollback:** set the variable back to `permissive` and reload.

## Step 6, separately: TLS and the legacy dashboard token

### TLS

Required signing keeps the key off the wire and makes commands
tamper-evident. It does not encrypt anything. Today both links are plain HTTP
on the LAN (audit A7-2 and A7-4):

* **Pi → backend.** The request bodies (events and health) and the command
  contents are readable on the path.
* **App → backend.** The login password and the JWT travel in cleartext. The
  backend's uvicorn listener on `0.0.0.0:8787` has no `--ssl-*` arguments,
  and the app's ATS config allows arbitrary loads.

Plan:

1. **Create a backend certificate.** Use `scripts/generate_dev_cert.py`, with
   the hostname `sensordyme-backend.local`. It writes a self-signed
   certificate and a 0600 key, and prints the uvicorn
   `--ssl-keyfile/--ssl-certfile` arguments.
2. **Serve HTTPS.** Either run uvicorn with those arguments in the
   LaunchAgent, or put a TLS-terminating proxy in front of `127.0.0.1:8787`
   and stop listening on `0.0.0.0` in clear.
3. **Pi.** Set `cloud.base_url: https://sensordyme-backend.local:<port>` and
   `cloud.ca_cert_path: <cert>`. `core/uplink.py` pins trust to that
   certificate, and the plain-HTTP startup warning goes away. Never use
   `tls_insecure_skip_verify` outside development.
4. **App.** The app needs to trust the certificate. Either pin it in the app
   or install a local CA profile on the phone. Then narrow the ATS
   exceptions. This is an iOS change and is not part of this runbook.
5. **Rollback:** point `base_url` back to `http://` and restart. The signed
   authentication from steps 2 to 5 is unaffected.

### Legacy dashboard token

`dashboard.token` on the Pi is a shared secret (audit A7-5):

* it never expires;
* it is sent over HTTP;
* it authorizes every local write: preset, stop, Wi-Fi change, direct mode
  and phone enrolment;
* it is also stored on the Mac (`~/.config/sensordyme/feed_token`).

Plan:

1. Enroll every phone with its own `sd-local-v1` key
   (`docs/LOCAL_ACCESS.md`). Confirm in the Pi's `/api/local/clients` that
   every client works with its own key, not with the shared token.
2. **This needs a code change** (`core/dashboard.py`, not done in this work
   package). Add a config switch so the legacy token authorizes only `GET`,
   plus `POST /api/local/enroll` while the switch is set. Every other write
   must then require an `sd-local-v1` signature.
3. Turn the switch on. Then rotate `dashboard.token`, and update or remove the
   copy in `feed_token`. Keep the token out of any script that also holds
   write paths.
4. **Rollback:** turn the switch off. The old token is already rotated away,
   so give clients the new one.

### Observability

Show the device's `command_auth` mode and its refusals in health (WP2 and
WP3). Then a migration can be checked without SSH to the Pi.
