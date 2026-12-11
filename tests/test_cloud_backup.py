"""cloud/backup.py: online consistent copies, verification, rotation, guarded restore."""

from __future__ import annotations

import sqlite3
import stat

import pytest

from cloud import backup


@pytest.fixture
def live_db(tmp_path):
    """A WAL-mode database whose latest commits are still only in the WAL, held open like the service holds it."""
    db = tmp_path / "live" / "sensordyme.db"
    db.parent.mkdir()
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT)")
    conn.executemany("INSERT INTO users (email) VALUES (?)", [(f"u{i}@example.test",) for i in range(25)])
    conn.commit()
    assert (db.parent / "sensordyme.db-wal").stat().st_size > 0
    yield db, conn
    conn.close()


def _rows(path):
    with sqlite3.connect(path) as c:
        return c.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def test_an_online_backup_includes_commits_still_in_the_wal_and_is_private(live_db, tmp_path):
    db, _conn = live_db
    out = backup.create(tmp_path / "backups", db=db)
    assert _rows(out) == 25
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert stat.S_IMODE(out.parent.stat().st_mode) == 0o700
    v = backup.verify(out)
    assert v.integrity == "ok" and v.tables == {"users": 25}
    assert not list(out.parent.glob("*.partial"))


def test_verify_catches_a_changed_file(live_db, tmp_path):
    out = backup.create(tmp_path / "b", db=live_db[0])
    with out.open("r+b") as f:
        f.seek(200)
        f.write(b"\x00\xff")
    with pytest.raises(backup.BackupError, match="checksum mismatch"):
        backup.verify(out)


def test_rotation_keeps_the_newest(live_db, tmp_path, monkeypatch):
    stamps = iter(f"20261210T0000{i:02d}Z" for i in range(10))
    monkeypatch.setattr(backup, "_stamp", lambda: next(stamps))
    for _ in range(5):
        backup.create(tmp_path / "b", db=live_db[0], keep=3)
    names = [p.name for p in backup.backups(tmp_path / "b")]
    assert names == [f"sensordyme-20261210T0000{i:02d}Z.db" for i in (2, 3, 4)]
    assert len(list((tmp_path / "b").glob("*.sha256"))) == 3


def test_restore_is_refused_over_a_database_without_force(live_db, tmp_path):
    out = backup.create(tmp_path / "b", db=live_db[0])
    target = tmp_path / "restore" / "sensordyme.db"
    target.parent.mkdir()
    sqlite3.connect(target).close()
    with pytest.raises(backup.BackupError, match="--force"):
        backup.restore(out, to=target)


def test_forced_restore_saves_what_it_replaces_and_drops_a_stale_wal(live_db, tmp_path):
    db, conn = live_db
    out = backup.create(tmp_path / "b", db=db)
    conn.execute("DELETE FROM users WHERE id > 5")        # the "mistake" the backup undoes
    conn.commit()
    conn.close()
    target = tmp_path / "t" / "sensordyme.db"
    target.parent.mkdir()
    with sqlite3.connect(target) as c:
        c.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT)")
        c.execute("INSERT INTO users (email) VALUES ('x')")
    (tmp_path / "t" / "sensordyme.db-wal").write_bytes(b"stale")
    safety = backup.restore(out, to=target, force=True)
    assert _rows(target) == 25
    assert safety is not None and "pre-restore" in safety.name and _rows(safety) == 1
    assert not (tmp_path / "t" / "sensordyme.db-wal").exists()
    assert safety not in backup.backups(tmp_path / "b"), "rotation never deletes a pre-restore copy"


def test_cli_round_trip(live_db, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SENSORDYME_DB", str(live_db[0]))
    assert backup.main(["create", "--dest", str(tmp_path / "b")]) == 0
    path = capsys.readouterr().out.strip()
    assert backup.main(["verify", path]) == 0
    assert backup.main(["restore", path, "--to", str(tmp_path / "new.db")]) == 0
    assert _rows(tmp_path / "new.db") == 25
    assert backup.main(["verify", str(tmp_path / "missing.db")]) == 1
