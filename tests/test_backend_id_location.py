"""Audit: where the backend id (GET /v1/health `id`, the mDNS TXT `id`) is kept.

The iOS app binds a session to this id (docs/PAIRING_BACKEND_BINDING.md §6), so
it must survive restarts and deploys, and differ between backends.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _default_id_file(env: dict) -> str:
    code = "import cloud.mdns as m; print(m.BACKEND_ID_FILE)"
    out = subprocess.run(  # noqa: S603 - this interpreter, fixed code
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True,
        cwd=str(Path(__file__).resolve().parent.parent))
    return out.stdout.strip()


def test_the_backend_id_lives_beside_the_database_by_default(tmp_path):
    """A container keeps only its data volume (Fly: /data). The id used to default
    to cloud/.backend_id inside the image, so every deploy minted a new one -- and
    a phone bound to the old id (docs/PAIRING_BACKEND_BINDING.md §6) would refuse
    its own backend. Two backends with different databases from one checkout also
    shared one id."""
    env = {k: v for k, v in os.environ.items() if k not in ("SENSORDYME_BACKEND_ID_FILE",)}
    env["SENSORDYME_DB"] = str(tmp_path / "vol" / "sensordyme.db")
    assert _default_id_file(env) == str(tmp_path / "vol" / ".backend_id")
    env["SENSORDYME_BACKEND_ID_FILE"] = str(tmp_path / "explicit")
    assert _default_id_file(env) == str(tmp_path / "explicit")


def _minted(env: dict) -> str:
    code = "import cloud.mdns as m; print(m.backend_id())"
    return subprocess.run(  # noqa: S603 - this interpreter, fixed code
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True,
        cwd=str(Path(__file__).resolve().parent.parent)).stdout.strip()


def test_the_id_survives_a_restart_and_differs_per_database(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "SENSORDYME_BACKEND_ID_FILE"}
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    first = _minted({**env, "SENSORDYME_DB": str(tmp_path / "one" / "sensordyme.db")})
    other = _minted({**env, "SENSORDYME_DB": str(tmp_path / "two" / "sensordyme.db")})
    again = _minted({**env, "SENSORDYME_DB": str(tmp_path / "one" / "sensordyme.db")})
    assert first.startswith("bk_") and first == again and other != first
