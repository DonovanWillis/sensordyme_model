"""Backups of the backend's SQLite database: create, verify, list, restore.

    python -m cloud.backup create  --dest /data/backups [--keep 14]
    python -m cloud.backup verify  /data/backups/sensordyme-20261210T214500Z.db
    python -m cloud.backup list    --dest /data/backups
    python -m cloud.backup restore /data/backups/sensordyme-....db --to /data/sensordyme.db [--force]

The database is SENSORDYME_DB (the same variable cloud/app.py reads).

What this is, and is not (docs/BACKUP.md):
  * A consistent, ONLINE copy: SQLite's backup API, so commits still in the WAL
    are included and the service keeps running. A `cp` of a WAL-mode database is
    not a backup.
  * Every copy is checked (`PRAGMA integrity_check`) before it counts, has a
    sha256 sidecar, and is written 0600 in a 0700 directory: it holds account
    emails, password hashes and device records.
  * On the same volume as the database it protects against bad migrations,
    operator mistakes and logical corruption, NOT against losing the volume.
    Off-volume copies need either Fly's volume snapshots or an off-site replica
    (Litestream); choosing and paying for that is the owner's decision.
  * Secrets (the JWT secret file) are deliberately NOT included.

Restore refuses to replace an existing database unless --force, and even then
first takes a "pre-restore" backup of what it replaces. Stop the service before
restoring: a live process holding the old file would keep writing to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_KEEP = 14


class BackupError(RuntimeError):
    pass


@dataclass
class Verified:
    path: str
    sha256: str
    bytes: int
    integrity: str
    tables: dict[str, int]


def _db_path() -> Path:
    return Path(os.environ.get("SENSORDYME_DB", str(Path(__file__).parent / "sensordyme.db")))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _copy(src: Path, dst: Path) -> None:
    """Online, consistent copy through SQLite's backup API."""
    source = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)
    try:
        target = sqlite3.connect(dst)
        try:
            source.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")   # a backup is one self-contained file
        finally:
            target.close()
    finally:
        source.close()


def _integrity(path: Path) -> tuple[str, dict[str, int]]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        result = "; ".join(r[0] for r in conn.execute("PRAGMA integrity_check").fetchall())
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        # Table names come from the file's own schema, quoted with "" doubled: not user input.
        counts = {n: conn.execute('SELECT COUNT(*) FROM "{}"'.format(n.replace('"', '""')))  # noqa: S608
                  .fetchone()[0] for n in names}
        return result, counts
    finally:
        conn.close()


def create(dest: Path, *, db: Path | None = None, keep: int = DEFAULT_KEEP, prefix: str = "sensordyme") -> Path:
    db = db or _db_path()
    if not db.is_file():
        raise BackupError(f"no database at {db}")
    if keep < 1:
        raise BackupError("keep must be >= 1")
    dest.mkdir(parents=True, exist_ok=True)
    dest.chmod(0o700)
    final = dest / f"{prefix}-{_stamp()}.db"
    n = 1
    while final.exists():                      # two backups in one second
        final = dest / f"{prefix}-{_stamp()}-{n}.db"
        n += 1
    partial = final.with_suffix(".db.partial")
    old_umask = os.umask(0o077)
    try:
        _copy(db, partial)
    finally:
        os.umask(old_umask)
    partial.chmod(0o600)
    result = _integrity(partial)[0]
    if result != "ok":
        partial.unlink(missing_ok=True)
        raise BackupError(f"integrity check failed on the copy: {result}")
    os.replace(partial, final)
    sidecar = final.with_suffix(".db.sha256")
    sidecar.write_text(f"{_sha256(final)}  {final.name}\n")
    sidecar.chmod(0o600)
    prune(dest, keep=keep)
    return final


def backups(dest: Path) -> list[Path]:
    """Regular (not pre-restore) backups, oldest first."""
    found = [p for p in dest.glob("sensordyme-*.db") if "pre-restore" not in p.name]
    return sorted(found, key=lambda p: p.name)


def prune(dest: Path, *, keep: int) -> list[Path]:
    removed = []
    for old in backups(dest)[:-keep]:
        old.unlink()
        old.with_suffix(".db.sha256").unlink(missing_ok=True)
        removed.append(old)
    return removed


def verify(path: Path) -> Verified:
    if not path.is_file():
        raise BackupError(f"no backup at {path}")
    sidecar = path.with_suffix(".db.sha256")
    digest = _sha256(path)
    if not sidecar.is_file():
        raise BackupError(f"no checksum file next to {path.name}")
    expected = sidecar.read_text().split()[0]
    if expected != digest:
        raise BackupError(f"checksum mismatch for {path.name}: the file changed after it was written")
    result, counts = _integrity(path)
    if result != "ok":
        raise BackupError(f"integrity check failed: {result}")
    return Verified(str(path), digest, path.stat().st_size, result, counts)


def restore(path: Path, *, to: Path | None = None, force: bool = False) -> Path | None:
    """Replace the database with a verified backup. Returns the pre-restore backup, if one was taken."""
    to = to or _db_path()
    verify(path)
    safety = None
    if to.exists():
        if not force:
            raise BackupError(f"{to} exists; stop the service and pass --force to replace it")
        safety = create(path.parent, db=to, keep=10**6, prefix="sensordyme-pre-restore")
    for leftover in (Path(f"{to}-wal"), Path(f"{to}-shm")):
        if leftover.exists():
            if not force:
                raise BackupError(f"{leftover} exists: a WAL left by a running service would be replayed onto the restore")
            leftover.unlink()
    staging = to.with_name(to.name + ".restoring")
    old_umask = os.umask(0o077)
    try:
        _copy(path, staging)
    finally:
        os.umask(old_umask)
    os.replace(staging, to)
    return safety


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cloud.backup", description="Backups of the backend's SQLite database.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--dest", type=Path, required=True)
    c.add_argument("--keep", type=int, default=DEFAULT_KEEP)
    v = sub.add_parser("verify")
    v.add_argument("path", type=Path)
    ls = sub.add_parser("list")
    ls.add_argument("--dest", type=Path, required=True)
    r = sub.add_parser("restore")
    r.add_argument("path", type=Path)
    r.add_argument("--to", type=Path)
    r.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "create":
            print(create(args.dest, keep=args.keep))
        elif args.cmd == "verify":
            print(json.dumps(asdict(verify(args.path)), indent=1))
        elif args.cmd == "list":
            for p in backups(args.dest):
                print(f"{p.name}  {p.stat().st_size} bytes")
        else:
            safety = restore(args.path, to=args.to, force=args.force)
            print(f"restored {args.path.name}" + (f"; previous database saved as {safety.name}" if safety else ""))
    except BackupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
