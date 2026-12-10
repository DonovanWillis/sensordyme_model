#!/usr/bin/env python3
"""Fail when an exact pin (`name==version`) points at a yanked or vanished PyPI release.

Why this exists: mediapipe==0.10.14 was yanked and then removed from PyPI, and
every fresh install and reprovision broke. Nothing else in the release gates
could have said so in advance -- pip-audit and osv-scanner report
vulnerabilities, not yanks, and PEP 592 lets an `==` pin keep installing a
yanked file for as long as the file exists. A yank is the warning; this turns
the warning into a release blocker instead of a surprise.

Usage:  python scripts/check_yanked_pins.py [requirements files...]
        (default: requirements.txt requirements-device.lock cloud/requirements.txt)
Exit:   0 clean, 1 a pin is yanked or gone, 2 PyPI could not be reached.

Sends only package names and versions to pypi.org; nothing else.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
DEFAULT_FILES = ("requirements.txt", "requirements-device.lock", "cloud/requirements.txt")
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*==\s*([^\s;#]+)")


class Status(NamedTuple):
    yanked: bool
    reason: str
    missing: bool


class UnreachableError(Exception):
    """PyPI could not answer: unknown, which is not the same as clean."""


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def exact_pins(path: Path) -> list[tuple[str, str]]:
    pins = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "-")):
            continue
        match = _PIN.match(line)
        if match and "*" not in match.group(2):  # `==1.4.*` is a range, not a pin
            pins.append((_normalise(match.group(1)), match.group(2)))
    return pins


def pypi_status(name: str, version: str) -> Status:
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            info = json.load(response).get("info", {})
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return Status(yanked=False, reason="", missing=True)
        raise UnreachableError(f"{name}=={version}: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise UnreachableError(f"{name}=={version}: {exc}") from exc
    return Status(yanked=bool(info.get("yanked")), reason=str(info.get("yanked_reason") or ""), missing=False)


def check(files: list[Path], lookup: Callable[[str, str], Status] = pypi_status) -> list[str]:
    problems: list[str] = []
    seen: dict[tuple[str, str], Status] = {}
    for path in files:
        for pin in exact_pins(path):
            if pin not in seen:
                seen[pin] = lookup(*pin)
            status = seen[pin]
            name, version = pin
            if status.missing:
                problems.append(f"{path.name}: {name}=={version} is not on PyPI (removed): fresh installs fail")
            elif status.yanked:
                why = f" ({status.reason})" if status.reason else ""
                problems.append(f"{path.name}: {name}=={version} is yanked{why}")
    return problems


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv] or [REPO / f for f in DEFAULT_FILES if (REPO / f).exists()]
    try:
        problems = check(files)
    except UnreachableError as exc:
        print(f"check_yanked_pins: PyPI unreachable, result unknown: {exc}", file=sys.stderr)
        return 2
    for line in problems:
        print(f"YANKED-PIN {line}")
    if not problems:
        print(f"check_yanked_pins: {sum(len(exact_pins(f)) for f in files)} exact pins checked, none yanked")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
