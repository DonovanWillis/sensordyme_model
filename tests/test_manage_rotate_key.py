"""cloud/manage.py rotate-key credential hygiene (WP14).

* The new key is never printed: it goes to a new 0600 file, and only the path
  and kid are shown.
* A device that last authenticated with a bearer key is not rotated (its
  previous key would be accepted for signed requests only, locking it out),
  unless --force.
"""

from __future__ import annotations

import importlib
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

REPO = Path(__file__).resolve().parents[1]
KEY = "dk_" + "55" * 24


def _env(tmp_path, monkeypatch):
    env = {
        "SENSORDYME_AI_PROVIDER": "unavailable",
        "SENSORDYME_DB": str(tmp_path / "db" / "test.db"),
        "SENSORDYME_JWT_SECRET_FILE": str(tmp_path / "db" / ".jwt_secret"),
        "SENSORDYME_BACKEND_ID_FILE": str(tmp_path / "db" / ".backend_id"),
        "SENSORDYME_MDNS": "0",
        "SENSORDYME_DEVICE_AUTH": "permissive",
    }
    (tmp_path / "db").mkdir()
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("SENSORDYME_JWT_SECRET", raising=False)
    return env


@pytest.fixture()
def manage(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    for mod in ("cloud.app", "cloud", "cloud.ratelimit", "cloud.manage"):
        sys.modules.pop(mod, None)
    app = importlib.import_module("cloud.app")
    module = importlib.import_module("cloud.manage")
    app.init_db()
    return module


def _add_device(manage, last_auth=None, revoked=False, key=KEY) -> int:
    from core.command_auth import key_id

    with manage.db() as conn:
        cur = conn.execute(
            "INSERT INTO devices (name, claim_code, device_key, auth_kid, created_at, last_auth, auth_revoked_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("Unit", key[-8:], key, key_id(key), time.time(), last_auth, time.time() if revoked else None),
        )
        return cur.lastrowid


def _row(manage, device_id):
    with manage.db() as conn:
        return dict(conn.execute("SELECT * FROM devices WHERE id = ?", (device_id,)).fetchone())


def _key_files(tmp_path):
    keys = tmp_path / "db" / "keys"
    return sorted(keys.iterdir()) if keys.exists() else []


def test_rotating_a_bearer_device_is_refused_and_changes_nothing(manage, tmp_path, capsys):
    device_id = _add_device(manage, last_auth="bearer")
    before = _row(manage, device_id)
    with pytest.raises(SystemExit, match="bearer"):
        manage.rotate_key(device_id)
    assert _row(manage, device_id) == before
    assert _key_files(tmp_path) == []
    assert KEY not in capsys.readouterr().out


def test_a_signed_device_rotates_and_the_key_is_only_in_a_0600_file(manage, tmp_path, capsys):
    device_id = _add_device(manage, last_auth="signed")
    new_key = manage.rotate_key(device_id)
    out = capsys.readouterr()
    assert new_key not in out.out and new_key not in out.err
    assert KEY not in out.out

    (path,) = _key_files(tmp_path)
    assert str(path) in out.out
    assert path.read_text().strip() == new_key
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700

    row = _row(manage, device_id)
    assert row["device_key"] == new_key and row["previous_device_key"] == KEY
    assert row["auth_kid"] in path.name


def test_force_rotates_a_bearer_device(manage, tmp_path):
    device_id = _add_device(manage, last_auth="bearer")
    new_key = manage.rotate_key(device_id, force=True)
    assert _row(manage, device_id)["device_key"] == new_key


def test_a_never_seen_device_can_be_rotated(manage):
    device_id = _add_device(manage, last_auth=None)
    new_key = manage.rotate_key(device_id)
    assert _row(manage, device_id)["device_key"] == new_key


def test_a_revoked_bearer_device_is_reinstated(manage, capsys):
    """Re-instatement after revoke-device keeps no previous key, so the bearer
    lock-out does not apply."""
    device_id = _add_device(manage, last_auth="bearer", revoked=True)
    new_key = manage.rotate_key(device_id)
    row = _row(manage, device_id)
    assert row["device_key"] == new_key and row["auth_revoked_at"] is None and row["previous_device_key"] is None
    assert new_key not in capsys.readouterr().out


def test_an_existing_key_file_is_never_overwritten(manage, tmp_path):
    device_id = _add_device(manage, last_auth="signed")
    target = tmp_path / "out.key"
    target.write_text("keep me\n")
    before = _row(manage, device_id)
    with pytest.raises(FileExistsError):
        manage.rotate_key(device_id, key_file=target)
    assert target.read_text() == "keep me\n"
    assert _row(manage, device_id) == before


def _cli(*args, env):
    return subprocess.run(  # noqa: S603 - this repo's own script with sys.executable
        [sys.executable, str(REPO / "cloud" / "manage.py"), *args],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )


def test_the_cli_honours_key_file_and_refuses_bearer(manage, tmp_path):
    bearer = _add_device(manage, last_auth="bearer")
    signed = _add_device(manage, last_auth="signed", key="dk_" + "44" * 24)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))}

    refused = _cli("rotate-key", str(bearer), env=env)
    assert refused.returncode != 0 and "bearer" in refused.stderr

    target = tmp_path / "device.key"
    done = _cli("rotate-key", str(signed), "--key-file", str(target), env=env)
    assert done.returncode == 0, done.stderr
    new_key = target.read_text().strip()
    assert new_key.startswith("dk_") and new_key not in done.stdout + done.stderr
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert _row(manage, signed)["device_key"] == new_key
    assert _row(manage, bearer)["device_key"] == KEY


# ------------------------------------------------------------------ runbook dry run
def test_runbook_dry_run_against_a_simulated_device(tmp_path, monkeypatch, capsys):
    """docs/RUNBOOK_SIGNING_MIGRATION.md steps 2-4 against the real backend app
    and the real CloudUplink: bearer device -> rotation refused -> device moves
    to required -> require-signed -> rotate -> revoke previous -> the old key is
    refused as revoked."""
    import types

    import requests
    from fastapi.testclient import TestClient

    from core import command_auth as a
    from core.uplink import CloudUplink

    _env(tmp_path, monkeypatch)
    for mod in ("cloud.app", "cloud", "cloud.ratelimit", "cloud.manage"):
        sys.modules.pop(mod, None)
    app = importlib.import_module("cloud.app")
    manage = importlib.import_module("cloud.manage")
    app.gate.reset()
    client = TestClient(app.app, raise_server_exceptions=False)
    app.init_db()
    device_id = _add_device(manage)

    class _Requests:
        def post(self, url, json=None, data=None, headers=None, **_kwargs):
            path = "/" + url.split("://", 1)[-1].split("/", 1)[1]
            resp = (client.post(path, content=data, headers=headers) if data is not None
                    else client.post(path, json=json, headers=headers))

            def raise_for_status():
                if resp.status_code >= 400:
                    raise requests.HTTPError(str(resp.status_code), response=resp)
            return types.SimpleNamespace(status_code=resp.status_code, json=resp.json,
                                         raise_for_status=raise_for_status, headers=resp.headers)

    def device(**cloud):
        uplink = CloudUplink({"base_url": "http://localhost:8787", "device_key": KEY, "poll_interval_s": 0, **cloud})
        uplink._requests = _Requests()
        uplink.set_health({"device_id": "SD-0A1B2C3D", "state": "ok"})
        return uplink

    # Today: a permissive device authenticates with the bearer key.
    permissive = device(command_auth="permissive")
    permissive.sync_once()
    assert permissive.connected and _row(manage, device_id)["last_auth"] == "bearer"
    with pytest.raises(SystemExit, match="bearer"):
        manage.rotate_key(device_id)
    with pytest.raises(SystemExit, match="not been seen signing"):
        manage.set_auth_mode(device_id, True)

    # Step 2: the device moves to required; the backend sees it sign.
    required = device(command_auth="required")
    required.sync_once()
    assert required.connected and _row(manage, device_id)["last_auth"] == "signed"

    # Step 3: require-signed; the bearer key is now refused for this device.
    manage.set_auth_mode(device_id, True)
    bearer = client.post("/v1/ingest", json={"events": []}, headers={"X-Device-Key": KEY})
    assert bearer.status_code == 401 and bearer.json()["code"] == "device_auth_signature_required"

    # Step 4: rotate, update the device, revoke the previous key.
    new_key = manage.rotate_key(device_id)
    assert new_key not in capsys.readouterr().out
    updated = device(command_auth="required", device_key=new_key, previous_device_key=KEY)
    updated.sync_once()
    assert updated.connected and _row(manage, device_id)["previous_auth_kid"]
    manage.revoke_previous_key(device_id)
    body = b'{"events": []}'
    old = a.sign_request(a.DeviceKey(KEY), "POST", "/v1/ingest", body, nonce=a.new_nonce(),
                         issued_at=int(time.time()))
    replay = client.post("/v1/ingest", content=body, headers={"Content-Type": "application/json", "X-SD-Auth": old})
    assert replay.status_code == 401 and replay.json()["code"] == "device_auth_revoked_key"
    updated.sync_once()
    assert updated.connected
