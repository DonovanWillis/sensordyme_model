"""scripts/check_yanked_pins.py: an exact pin to a YANKED release is a release blocker.

pip-audit, osv-scanner and an SBOM all miss this: a yank is not a vulnerability.
PEP 592 lets `==` pins still install a yanked file while it exists, so the
failure is silent until the file is gone -- which is how mediapipe==0.10.14
made every fresh install impossible. Tested with an injected lookup: no network.
"""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("check_yanked_pins", REPO / "scripts" / "check_yanked_pins.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_yanked_pins"] = module
    spec.loader.exec_module(module)
    return module


def test_parses_exact_pins_and_ignores_everything_else(tmp_path):
    m = _load()
    req = tmp_path / "r.txt"
    req.write_text(
        "# comment\n"
        "fastapi==0.115.0  # trailing comment\n"
        "Pillow[extras]==11.0.0 ; python_version >= '3.11'\n"
        "numpy>=1.26\n"
        "starlette==1.4.*\n"
        "-r other.txt\n"
        "  --hash=sha256:abc\n"
        "\n"
    )
    assert m.exact_pins(req) == [("fastapi", "0.115.0"), ("pillow", "11.0.0")]


def test_a_yanked_pin_is_reported_with_its_reason(tmp_path):
    m = _load()
    req = tmp_path / "r.txt"
    req.write_text("mediapipe==0.10.14\nfastapi==0.115.0\n")

    def lookup(name, version):
        return {"mediapipe": m.Status(yanked=True, reason="broken wheel", missing=False)}.get(
            name, m.Status(yanked=False, reason="", missing=False))

    problems = m.check([req], lookup)
    assert len(problems) == 1
    assert "mediapipe==0.10.14" in problems[0] and "yanked" in problems[0] and "broken wheel" in problems[0]


def test_a_release_that_no_longer_exists_is_reported(tmp_path):
    m = _load()
    req = tmp_path / "r.txt"
    req.write_text("gone==1.0\n")
    problems = m.check([req], lambda n, v: m.Status(yanked=False, reason="", missing=True))
    assert problems and "not on PyPI" in problems[0]


def test_clean_pins_report_nothing(tmp_path):
    m = _load()
    req = tmp_path / "r.txt"
    req.write_text("fastapi==0.115.0\n")
    assert m.check([req], lambda n, v: m.Status(yanked=False, reason="", missing=False)) == []


def test_the_same_pin_in_two_files_is_looked_up_once(tmp_path):
    m = _load()
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("x==1\n")
    b.write_text("x==1\n")
    calls = []

    def lookup(name, version):
        calls.append((name, version))
        return m.Status(yanked=False, reason="", missing=False)

    m.check([a, b], lookup)
    assert calls == [("x", "1")]
