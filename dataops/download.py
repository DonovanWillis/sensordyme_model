"""Space-guarded, resumable, verified downloads and extraction.

Every byte that lands under the data root goes through here, so the rules hold
for every dataset instead of being remembered per script:

  * Reserve. The disk keeps at least ``reserve`` bytes free (default 100 GB,
    ``SENSORDYME_DATA_RESERVE_GB``). Before a job starts, its PROJECTED PEAK --
    the bytes still to download + the extracted size + any processing estimate
    the caller declares -- must fit above the reserve, or nothing starts.
  * During a download the free space is re-checked every ``check_every`` bytes;
    if another process ate the margin the download stops, keeps its ``.part``
    file for a later resume, logs why, and raises :class:`InsufficientSpaceError`.
  * Resumable. Partial data lives in ``downloads/<name>.part``; a rerun sends an
    HTTP ``Range`` request and appends. A server that ignores Range (200 instead
    of 206) restarts the file rather than corrupting it.
  * Verified. Size against Content-Length, sha256 / md5 when the source publishes
    one, and archive integrity (every zip member's CRC, every tar member read)
    before the file is moved into ``raw/``. Files in ``raw/`` are made read-only.
  * Logged. One JSON line per action in ``logs/download.jsonl``.
  * Clean abort. Ctrl-C or any error leaves no half-written file in ``raw/``.

Extraction refuses absolute paths, ``..`` components and links (zip-slip).

    python -m dataops.download fetch URL --dataset coco2017 --version val \
        [--sha256 HEX] [--extract-factor 1.0] [--reserve-gb 100]
    python -m dataops.download space
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dataops import paths

GB = 1_000_000_000
DEFAULT_RESERVE = 100 * GB
USER_AGENT = "sensordyme-dataops/1 (+local research download)"


class InsufficientSpaceError(RuntimeError):
    """The projected peak would cut into the reserve (or already has)."""


class VerificationError(RuntimeError):
    """Size, checksum or archive integrity does not match."""


def reserve_bytes() -> int:
    value = os.environ.get("SENSORDYME_DATA_RESERVE_GB")
    return int(float(value) * GB) if value else DEFAULT_RESERVE


def log_event(action: str, **fields) -> None:
    """Append one JSON line to logs/download.jsonl (paths are stored relative to the root)."""
    logs = paths.sub("logs")
    logs.mkdir(parents=True, exist_ok=True)
    row = {"at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "action": action, **fields}
    with (logs / "download.jsonl").open("a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


@dataclass
class SpaceGuard:
    """Free-space accounting against a fixed reserve."""

    root: Path
    reserve: int = DEFAULT_RESERVE
    free_fn: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free

    def free(self) -> int:
        probe = self.root
        while not probe.exists():
            probe = probe.parent
        return self.free_fn(probe)

    def headroom(self) -> int:
        """Bytes that may still be written before the reserve is touched."""
        return self.free() - self.reserve

    def require(self, projected_peak: int, what: str) -> None:
        room = self.headroom()
        if projected_peak > room:
            log_event("refused", what=what, projected_peak=projected_peak, headroom=room, reserve=self.reserve)
            raise InsufficientSpaceError(
                f"{what}: projected peak {projected_peak / GB:.2f} GB exceeds the {room / GB:.2f} GB "
                f"available above the {self.reserve / GB:.0f} GB reserve")


def hash_file(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _head_size(url: str, timeout: float) -> Optional[int]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})  # noqa: S310 - http(s) only, checked in fetch()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - https sources named in manifests
            length = r.headers.get("Content-Length")
            return int(length) if length else None
    except (urllib.error.URLError, ValueError):
        return None


def fetch(url: str, dest: Path, *, guard: SpaceGuard, sha256: Optional[str] = None, md5: Optional[str] = None,
          sha1: Optional[str] = None, extract_factor: float = 0.0, processing_bytes: int = 0,
          check_every: int = 256 << 20, timeout: float = 60.0, tries: int = 5,
          opener: Callable = urllib.request.urlopen, part_name: Optional[str] = None) -> dict:
    """Download ``url`` to ``dest`` (resumable, verified, space-guarded). Returns a record.

    ``extract_factor`` x the download size is added to the projected peak (1.0 for
    a zip of JPEGs, which do not compress); ``processing_bytes`` is anything else
    the job will write afterwards. ``part_name`` names the in-flight file when
    several sources share a basename (concurrent downloads must not share a .part).
    """
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"only http(s) sources are fetched, not {url.split(':', 1)[0]!r}")
    dest = Path(dest)
    if dest.exists():
        record = {"url": url, "path": dest.name, "bytes": dest.stat().st_size, "sha256": hash_file(dest)}
        for algo, want in (("sha256", sha256), ("md5", md5), ("sha1", sha1)):
            if want and hash_file(dest, algo) != want:
                raise VerificationError(f"{dest.name} exists but its {algo} differs from the published {want}")
        record["published_checks"] = [a for a, v in (("sha256", sha256), ("md5", md5), ("sha1", sha1)) if v]
        log_event("present", **record)
        return record
    part_dir = paths.sub("downloads")
    part_dir.mkdir(parents=True, exist_ok=True)
    part = part_dir / ((part_name or dest.name) + ".part")
    have = part.stat().st_size if part.exists() else 0
    total = _head_size(url, timeout)
    remaining = (total - have) if total else 0
    peak = remaining + int((total or 0) * extract_factor) + processing_bytes
    guard.require(peak, f"download {dest.name}")
    log_event("start", url=url, path=dest.name, resume_from=have, total=total, projected_peak=peak,
              headroom=guard.headroom())
    started = time.monotonic()
    attempt = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have == total:
            break
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with opener(urllib.request.Request(url, headers=headers), timeout=timeout) as r:  # noqa: S310 - http(s) only, checked above
                status = getattr(r, "status", 200)
                if have and status != 206:
                    log_event("range_ignored", path=dest.name, status=status)
                    have = 0
                    part.unlink(missing_ok=True)
                if total is None:
                    length = r.headers.get("Content-Length")
                    total = (int(length) + have) if length else None
                mode = "ab" if have else "wb"
                since_check = 0
                with part.open(mode) as out:
                    for block in iter(lambda: r.read(1 << 20), b""):
                        out.write(block)
                        since_check += len(block)
                        if since_check >= check_every:
                            since_check = 0
                            if guard.headroom() < 0:
                                out.flush()
                                log_event("abort_space", path=dest.name, have=part.stat().st_size,
                                          free=guard.free(), reserve=guard.reserve)
                                raise InsufficientSpaceError(f"{dest.name}: free space fell below the reserve; "
                                                        f".part kept for resume")
            if total is None or part.stat().st_size >= total:
                break
        except InsufficientSpaceError:
            raise
        except KeyboardInterrupt:
            log_event("abort_interrupt", path=dest.name, have=part.stat().st_size if part.exists() else 0)
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            attempt += 1
            log_event("retry", path=dest.name, attempt=attempt, error=f"{type(exc).__name__}: {exc}")
            if attempt >= tries:
                raise
            time.sleep(min(60, 2 ** attempt))
    size = part.stat().st_size
    if total is not None and size != total:
        raise VerificationError(f"{dest.name}: got {size} bytes, expected {total}")
    digest = hash_file(part)
    if sha256 and digest != sha256:
        part.unlink()
        raise VerificationError(f"{dest.name}: sha256 {digest} != published {sha256} (part deleted)")
    for algo, want in (("md5", md5), ("sha1", sha1)):
        if want and hash_file(part, algo) != want:
            part.unlink()
            raise VerificationError(f"{dest.name}: {algo} mismatch with published {want} (part deleted)")
    problem = archive_problem(part, dest.name)
    if problem:
        raise VerificationError(f"{dest.name}: {problem} (part kept for inspection)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(part, dest)
    make_read_only(dest)
    record = {"url": url, "path": dest.name, "bytes": size, "sha256": digest,
              "published_checks": [a for a, v in (("sha256", sha256), ("md5", md5), ("sha1", sha1)) if v],
              "seconds": round(time.monotonic() - started, 1)}
    log_event("done", **record)
    return record


def archive_problem(path: Path, name: Optional[str] = None) -> Optional[str]:
    """None if the archive reads end to end (every CRC checked); else the reason."""
    name = name or path.name
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
                return f"zip member {bad} fails its CRC" if bad else None
        if name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
            with tarfile.open(path) as t:
                for member in t:
                    if member.isfile():
                        f = t.extractfile(member)
                        while f is not None and f.read(1 << 20):
                            pass
            return None
    except (zipfile.BadZipFile, tarfile.TarError, OSError, EOFError) as exc:
        return f"archive does not read: {type(exc).__name__}: {exc}"
    return None


def make_read_only(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _safe_member(name: str) -> bool:
    p = Path(name)
    return not p.is_absolute() and ".." not in p.parts and name.strip() != ""


def extract_zip(archive: Path, dest: Path, *, guard: SpaceGuard, read_only: bool = True,
                only: Optional[Callable[[str], bool]] = None) -> dict:
    """Extract with a space check on the uncompressed size and zip-slip refusal.

    ``only`` selects members by name (e.g. just the val2017 json files).
    """
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if only is None or only(m.filename)]
        unpacked = sum(m.file_size for m in members)
        guard.require(unpacked, f"extract {archive.name}")
        for m in members:
            if not _safe_member(m.filename) or (m.external_attr >> 16) & 0o170000 == 0o120000:
                raise VerificationError(f"{archive.name}: unsafe member {m.filename!r}")
        dest.mkdir(parents=True, exist_ok=True)
        files = 0
        for m in members:
            target = dest / m.filename
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                if target.stat().st_size == m.file_size:
                    files += 1
                    continue
                target.chmod(0o644)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            if read_only:
                make_read_only(target)
            files += 1
    log_event("extracted", archive=archive.name, files=files, bytes=unpacked)
    return {"archive": archive.name, "files": files, "bytes": unpacked}


def space_report() -> dict:
    root = paths.data_root()
    guard = SpaceGuard(root, reserve_bytes())
    usage = shutil.disk_usage(root if root.exists() else Path.home())
    return {"root": "$" + paths.ENV_VAR, "total_gb": round(usage.total / GB, 1),
            "free_gb": round(usage.free / GB, 1), "reserve_gb": round(guard.reserve / GB, 1),
            "headroom_gb": round(guard.headroom() / GB, 1)}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Space-guarded resumable downloads")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("url")
    f.add_argument("--dataset", required=True)
    f.add_argument("--version", required=True)
    f.add_argument("--sha256")
    f.add_argument("--md5")
    f.add_argument("--sha1")
    f.add_argument("--extract-factor", type=float, default=0.0)
    f.add_argument("--processing-gb", type=float, default=0.0)
    f.add_argument("--reserve-gb", type=float)
    f.add_argument("--extract", action="store_true", help="also extract a zip next to it (under raw/)")
    sub.add_parser("space")
    args = p.parse_args(argv)
    paths.ensure_layout()
    if args.cmd == "space":
        print(json.dumps(space_report(), indent=1))
        return 0
    reserve = int(args.reserve_gb * GB) if args.reserve_gb is not None else reserve_bytes()
    guard = SpaceGuard(paths.data_root(), reserve)
    dest = paths.raw(args.dataset, args.version) / Path(args.url.split("?")[0]).name
    try:
        record = fetch(args.url, dest, guard=guard, sha256=args.sha256, md5=args.md5, sha1=args.sha1,
                       extract_factor=args.extract_factor, processing_bytes=int(args.processing_gb * GB))
        if args.extract and dest.suffix == ".zip":
            record["extracted"] = extract_zip(dest, dest.parent, guard=guard)
    except (InsufficientSpaceError, VerificationError) as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
