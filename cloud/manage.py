"""Admin CLI for the SensorDyme cloud backend.

    python cloud/manage.py create-device "Car unit"
        -> prints the device_key (goes in the device's config.yaml under cloud:)
           and the claim_code (the customer types this into the iOS app to pair)

    python cloud/manage.py list-devices

    python cloud/manage.py rotate-key <device id> [--key-file PATH] [--force]
        -> issues a new device key; the old one stays valid for SIGNED requests
           (sd-auth-v1) as `previous` until revoked. docs/DEVICE_AUTH_CONTRACT.md §6.
           The key is never printed: it is written to a new 0600 file (default
           <database dir>/keys/device-<id>-<kid>.key) and only the path and kid
           are shown. Refused while the device last authenticated with a bearer
           key (it would be locked out: `previous` is signed-only) unless
           --force; see docs/RUNBOOK_SIGNING_MIGRATION.md.

    python cloud/manage.py revoke-previous-key <device id>
        -> ends the rotation: only the current key works from now on.

    python cloud/manage.py revoke-device <device id>
        -> refuses every request from the device (current and previous key);
           the app shows its credentials as revoked. Undo with rotate-key,
           which issues a fresh key (the revoked one never works again).

    python cloud/manage.py require-signed <device id> [--force]
        -> this device must use signed requests (sd-auth-v1), whatever
           SENSORDYME_DEVICE_AUTH says. Refused until the device has been seen
           signing, unless --force. `allow-bearer <device id>` undoes it.
"""

from __future__ import annotations

import os
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/", 2)[0])

import cloud.app as _app
from cloud.app import db, init_db
from core.command_auth import key_id


def _new_key() -> str:
    return "dk_" + secrets.token_hex(24)


def create_device(name: str) -> None:
    init_db()
    claim_code = "-".join(secrets.token_hex(2) for _ in range(3)).upper()
    device_key = _new_key()
    with db() as conn:
        conn.execute(
            "INSERT INTO devices (name, claim_code, device_key, auth_kid, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, claim_code, device_key, key_id(device_key), time.time()),
        )
    print(f"device created: {name}")
    print(f"  device_key (config.yaml cloud.device_key): {device_key}")
    print(f"  claim_code (typed into the app to pair):   {claim_code}")


def list_devices() -> None:
    init_db()
    with db() as conn:
        for r in conn.execute("SELECT * FROM devices"):
            rotating = f"  rotating-from={r['previous_auth_kid']}" if r["previous_auth_kid"] else ""
            if r["auth_revoked_at"]:
                rotating += "  REVOKED"
            rotating += f"  auth={r['last_auth'] or '-'}{'(required)' if r['auth_mode'] == 'required' else ''}"
            print(
                f"[{r['id']}] {r['name']}  owner={r['owner_id']}  preset={r['active_preset']}  "
                f"claim={r['claim_code']}  kid={r['auth_kid']}{rotating}"
            )


def _remember_revoked(conn, device_id: int, secret, kid) -> None:
    """Keep a revoked key so a request made with it is reported as revoked (the
    backend never authenticates anything with it)."""
    if secret and not kid:
        try:
            kid = key_id(secret)
        except ValueError:  # a pre-sd-auth-v1 key under 16 bytes: nothing to recognise it by
            return
    if secret:
        conn.execute("INSERT OR REPLACE INTO revoked_device_keys (kid, device_id, device_key, revoked_at)"
                     " VALUES (?, ?, ?, ?)", (kid, device_id, secret, time.time()))


def _default_key_file(device_id: int, kid: str) -> Path:
    return Path(_app.DB_PATH).resolve().parent / "keys" / f"device-{device_id}-{kid}.key"


def _write_key_file(path: Path, key: str) -> Path:
    """Write a key to a NEW file only its owner can read (0600, parent 0700 when
    created here). Refuses to overwrite: an existing file may hold a key that
    is still in use."""
    path = Path(path).expanduser()
    if not path.parent.exists():
        path.parent.mkdir(parents=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(fd, 0o600)  # whatever the umask
        os.write(fd, (key + "\n").encode())
    finally:
        os.close(fd)
    return path


def rotate_key(device_id: int, *, key_file: str | Path | None = None, force: bool = False) -> str:
    """Issue a new key for one device; the old key becomes `previous`.

    Refused while a rotation is already open: a second rotation would silently
    drop the key the device may still be using. Refused while the device last
    authenticated with a bearer key, unless `force`: the previous key is only
    accepted for signed requests, so a bearer device would be locked out until
    its config changes. On a revoked device the old key is revoked outright
    instead, and the device is accepted again with the new one.

    The new key is written to a new 0600 file (`key_file`, or a default under
    the database directory) and returned; it is never printed.
    """
    init_db()
    new_key = _new_key()
    new_kid = key_id(new_key)
    path = Path(key_file) if key_file else _default_key_file(device_id, new_kid)
    with db() as conn:
        row = conn.execute("SELECT * FROM devices WHERE id = ?", (device_id,)).fetchone()
        if row is None:
            raise SystemExit(f"no device {device_id}")
        revoked = bool(row["auth_revoked_at"])
        if not revoked and row["previous_device_key"]:
            raise SystemExit(f"device {device_id} is already rotating from kid {row['previous_auth_kid']}; "
                             "run revoke-previous-key first")
        if not revoked and row["last_auth"] == "bearer" and not force:
            raise SystemExit(
                f"device {device_id} last authenticated with a bearer key; the previous key is accepted for "
                "signed requests only, so rotating now would lock it out. Set cloud.command_auth: required "
                "on the device and wait for auth=signed (list-devices), or pass --force "
                "(docs/RUNBOOK_SIGNING_MIGRATION.md)")
        # The file is written before the database changes, inside the same
        # transaction: if it cannot be written, nothing is rotated.
        _write_key_file(path, new_key)
        if revoked:
            _remember_revoked(conn, device_id, row["device_key"], row["auth_kid"])
            conn.execute(
                "UPDATE devices SET device_key = ?, auth_kid = ?, previous_device_key = NULL,"
                " previous_auth_kid = NULL, auth_revoked_at = NULL, auth_refusal = NULL WHERE id = ?",
                (new_key, new_kid, device_id),
            )
        else:
            conn.execute(
                "UPDATE devices SET previous_device_key = device_key, previous_auth_kid = auth_kid,"
                " device_key = ?, auth_kid = ? WHERE id = ?",
                (new_key, new_kid, device_id),
            )
    if revoked:
        print(f"device {device_id}: re-instated with a new key (kid {new_kid}); "
              f"revoked kid {row['auth_kid']} stays refused.")
    else:
        print(f"device {device_id}: new key issued (kid {new_kid}); previous kid {row['auth_kid']} "
              "still accepted for signed requests until `revoke-previous-key`.")
    print(f"  new device_key written to {path} (mode 0600); it is not printed.")
    if not revoked:
        print("  On the device: move the old value to cloud.previous_device_key, set the new one, restart.")
    print("  Delete the key file once the device has it.")
    return new_key


def revoke_previous_key(device_id: int) -> None:
    init_db()
    with db() as conn:
        row = conn.execute("SELECT previous_device_key, previous_auth_kid FROM devices WHERE id = ?",
                           (device_id,)).fetchone()
        if row is None:
            raise SystemExit(f"no device {device_id}")
        _remember_revoked(conn, device_id, row["previous_device_key"], row["previous_auth_kid"])
        conn.execute("UPDATE devices SET previous_device_key = NULL, previous_auth_kid = NULL WHERE id = ?",
                     (device_id,))
    print(f"device {device_id}: previous key {row['previous_auth_kid'] or '(none)'} revoked")


def revoke_device(device_id: int) -> None:
    """Refuse every request from one device until it is given a new key.

    The current key stays on the row (so its requests are recognised and the
    app is told "revoked", not "offline"); any previous key is revoked too.
    """
    init_db()
    with db() as conn:
        row = conn.execute("SELECT * FROM devices WHERE id = ?", (device_id,)).fetchone()
        if row is None:
            raise SystemExit(f"no device {device_id}")
        _remember_revoked(conn, device_id, row["previous_device_key"], row["previous_auth_kid"])
        conn.execute("UPDATE devices SET auth_revoked_at = ?, previous_device_key = NULL,"
                     " previous_auth_kid = NULL WHERE id = ?", (time.time(), device_id))
    print(f"device {device_id}: credentials revoked (kid {row['auth_kid']}). "
          "Every request from it is refused; `rotate-key` re-instates it with a new key.")


def set_auth_mode(device_id: int, required: bool, *, force: bool = False) -> None:
    """Per-device enforcement of signed requests (it can only tighten the backend mode)."""
    init_db()
    with db() as conn:
        row = conn.execute("SELECT last_auth FROM devices WHERE id = ?", (device_id,)).fetchone()
        if row is None:
            raise SystemExit(f"no device {device_id}")
        if required and row["last_auth"] != "signed" and not force:
            raise SystemExit(f"device {device_id} has not been seen signing (last: {row['last_auth'] or 'never'}); "
                             "set cloud.command_auth: required on it first, or pass --force")
        conn.execute("UPDATE devices SET auth_mode = ? WHERE id = ?", ("required" if required else None, device_id))
    print(f"device {device_id}: " + ("signed requests required" if required else "follows SENSORDYME_DEVICE_AUTH"))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "create-device":
        create_device(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "list-devices":
        list_devices()
    elif len(sys.argv) >= 3 and sys.argv[1] == "rotate-key":
        _rest = sys.argv[3:]
        _key_file = _rest[_rest.index("--key-file") + 1] if "--key-file" in _rest[:-1] else None
        rotate_key(int(sys.argv[2]), key_file=_key_file, force="--force" in _rest)
    elif len(sys.argv) >= 3 and sys.argv[1] == "revoke-previous-key":
        revoke_previous_key(int(sys.argv[2]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "revoke-device":
        revoke_device(int(sys.argv[2]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "require-signed":
        set_auth_mode(int(sys.argv[2]), True, force="--force" in sys.argv[3:])
    elif len(sys.argv) >= 3 and sys.argv[1] == "allow-bearer":
        set_auth_mode(int(sys.argv[2]), False)
    else:
        print(__doc__)
