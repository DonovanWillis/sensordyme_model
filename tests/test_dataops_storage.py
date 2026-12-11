"""dataops: data-root configuration, guarded resumable downloads, manifests, run records."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

import pytest

from dataops import download as dl
from dataops import manifest, paths, run_record


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "data"))
    paths.ensure_layout()
    return tmp_path / "data"


class _Resp:
    def __init__(self, body: bytes, status: int = 200, length: int | None = None):
        self._buf, self.status = io.BytesIO(body), status
        self.headers = {"Content-Length": str(len(body) if length is None else length)}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _server(body: bytes, *, honour_range=True, calls=None):
    def opener(req, timeout=None):
        rng = req.headers.get("Range")
        if calls is not None:
            calls.append(rng)
        if rng and honour_range:
            start = int(rng.split("=")[1].rstrip("-"))
            return _Resp(body[start:], 206)
        return _Resp(body, 200)
    return opener


def _guard(root, free):
    return dl.SpaceGuard(root, reserve=100, free_fn=lambda p: free)


def test_root_follows_env_var_and_layout_is_complete(root):
    assert paths.data_root() == root.resolve()
    for name in paths.SUBDIRS:
        assert (root / name).is_dir()
    assert (root / "hard-negatives").stat().st_mode & 0o777 == 0o700
    with pytest.raises(ValueError, match="not one of"):
        paths.sub("not-a-dir")


def test_refuses_a_job_whose_projected_peak_cuts_into_the_reserve(root, monkeypatch):
    body = b"x" * 1000
    monkeypatch.setattr(dl, "_head_size", lambda url, timeout: len(body))
    guard = _guard(root, free=100 + 1500)  # 1500 bytes above the reserve
    with pytest.raises(dl.InsufficientSpaceError):  # 1000 download + 1.0x extraction = 2000 > 1500
        dl.fetch("https://x/a.bin", root / "raw" / "a.bin", guard=guard, extract_factor=1.0,
                 opener=_server(body))
    assert not (root / "raw" / "a.bin").exists()
    dl.fetch("https://x/a.bin", root / "raw" / "a.bin", guard=guard, extract_factor=0.4, opener=_server(body))
    assert (root / "raw" / "a.bin").read_bytes() == body


def test_aborts_mid_download_when_space_runs_out_and_resumes_with_range(root, monkeypatch):
    body = bytes(range(256)) * 40_000  # ~10 MB: several 1 MB blocks
    monkeypatch.setattr(dl, "_head_size", lambda url, timeout: len(body))
    free = {"v": 10**12}
    guard = dl.SpaceGuard(root, reserve=100, free_fn=lambda p: free["v"])
    calls: list = []
    server = _server(body, calls=calls)

    def shrinking(req, timeout=None):
        free["v"] = 50  # another process filled the disk while we were downloading
        return server(req, timeout)

    with pytest.raises(dl.InsufficientSpaceError):
        dl.fetch("https://x/b.bin", root / "raw" / "b.bin", guard=guard, check_every=1 << 20, opener=shrinking)
    part = root / "downloads" / "b.bin.part"
    assert part.exists() and 0 < part.stat().st_size < len(body)
    assert not (root / "raw" / "b.bin").exists()
    free["v"] = 10**12
    rec = dl.fetch("https://x/b.bin", root / "raw" / "b.bin", guard=guard, opener=server,
                   sha256=hashlib.sha256(body).hexdigest())
    assert calls[-1] and calls[-1].startswith("bytes=")  # resumed, not restarted
    assert (root / "raw" / "b.bin").read_bytes() == body and rec["sha256"] == hashlib.sha256(body).hexdigest()
    assert not part.exists()
    log = [json.loads(x)["action"] for x in (root / "logs" / "download.jsonl").read_text().splitlines()]
    assert "abort_space" in log and log[-1] == "done"


def test_server_ignoring_range_restarts_instead_of_corrupting(root, monkeypatch):
    body = b"abcdefghij" * 1000
    monkeypatch.setattr(dl, "_head_size", lambda url, timeout: len(body))
    (root / "downloads" / "c.bin.part").write_bytes(body[:3000])
    dl.fetch("https://x/c.bin", root / "raw" / "c.bin", guard=_guard(root, 10**9),
             opener=_server(body, honour_range=False))
    assert (root / "raw" / "c.bin").read_bytes() == body


def test_checksum_mismatch_is_rejected_and_nothing_lands_in_raw(root, monkeypatch):
    monkeypatch.setattr(dl, "_head_size", lambda url, timeout: 4)
    with pytest.raises(dl.VerificationError):
        dl.fetch("https://x/d.bin", root / "raw" / "d.bin", guard=_guard(root, 10**9), sha256="0" * 64,
                 opener=_server(b"data"))
    assert not (root / "raw" / "d.bin").exists()


def test_corrupt_zip_is_rejected_and_zip_slip_refused(root, monkeypatch):
    good = io.BytesIO()
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("ok/a.txt", "hello")
    data = bytearray(good.getvalue())
    data[data.find(b"hello")] ^= 0xFF  # flip a byte inside the member: CRC must fail
    monkeypatch.setattr(dl, "_head_size", lambda url, timeout: len(data))
    with pytest.raises(dl.VerificationError):
        dl.fetch("https://x/e.zip", root / "raw" / "e.zip", guard=_guard(root, 10**9), opener=_server(bytes(data)))
    evil = root / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../../escape.txt", "x")
    with pytest.raises(dl.VerificationError):
        dl.extract_zip(evil, root / "raw" / "evil", guard=_guard(root, 10**9))
    assert not (root.parent / "escape.txt").exists()


def test_raw_files_are_read_only_after_download(root, monkeypatch):
    monkeypatch.setattr(dl, "_head_size", lambda url, timeout: 3)
    dl.fetch("https://x/f.bin", root / "raw" / "f.bin", guard=_guard(root, 10**9), opener=_server(b"abc"))
    assert (root / "raw" / "f.bin").stat().st_mode & 0o222 == 0


def _card(root, tmp_repo):
    files = []
    for i in range(3):
        p = root / "raw" / "toy" / f"{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([i]) * 10)
        files.append(p)
    entries = manifest.hash_entries(files, {"raw/toy/0.jpg": {"licence": "CC BY 2.0"}})
    c = manifest.card(name="toy", version="v1",
                      sources=[{"url": "https://example.invalid/toy.zip", "sha256": "ab" * 32, "file": "toy.zip"}],
                      licence={"annotations": "CC BY 4.0", "media": "CC BY 2.0", "commercial_use": "subset",
                               "class": "commercial_training"},
                      attribution="toy", annotation_format="coco", class_mapping={}, splits={},
                      entries=entries,
                      subsets={"commercial_safe": {"ids_sha256": manifest.ids_digest(["0", "1"])}})
    manifest.write(c, entries, repo_dir=tmp_repo)
    return c, files


def test_manifest_detects_any_changed_file_and_keeps_repo_copy_small(root, tmp_path):
    repo = tmp_path / "repo_manifests"
    c, files = _card(root, repo)
    assert manifest.verify(c) == []
    repo_copy = json.loads((repo / "toy-v1.json").read_text())
    assert "entries" not in repo_copy and repo_copy["files"]["count"] == 3
    assert "/Users/" not in (repo / "toy-v1.json").read_text()
    files[1].write_bytes(b"tampered!!")
    assert any("sha256 changed" in p for p in manifest.verify(c))


def test_manifest_rejects_missing_licence_fields_and_absolute_paths():
    c = {"schema": manifest.SCHEMA, "licence": {"commercial_use": "yes"}, "sources": [],
         "notes": "/Users/someone/data"}
    problems = manifest.validate(c)
    assert any("licence.annotations" in p for p in problems)
    assert any("absolute private path" in p for p in problems)


def test_run_record_names_exact_versions_and_refuses_unlicensed_training(root, tmp_path):
    repo = tmp_path / "repo" / "dataops" / "manifests"
    c, _ = _card(root, repo)
    rec = {"schema": run_record.SCHEMA, "run_id": "r1", "purpose": "product", "ships": True,
           "code_revision": "abc", "model": {"arch": "damo-yolo-t"}, "seed": 0,
           "datasets": [{"name": "toy", "version": "v1", "list_sha256": c["files"]["list_sha256"],
                         "subset": "commercial_safe", "subset_ids_sha256": manifest.ids_digest(["0", "1"]),
                         "used_for": ["train"]}]}
    assert run_record.validate(rec, repo) == []
    no_subset = json.loads(json.dumps(rec))
    no_subset["datasets"][0]["subset"] = None
    assert any("commercial subset" in p for p in run_record.validate(no_subset, repo))
    stale = json.loads(json.dumps(rec))
    stale["datasets"][0]["list_sha256"] = "0" * 64
    assert any("data changed" in p for p in run_record.validate(stale, repo))
    holdout_train = json.loads(json.dumps(rec))
    holdout_train["datasets"][0]["used_for"] = ["train", "holdout"]
    assert any("holdout" in p for p in run_record.validate(holdout_train, repo))
