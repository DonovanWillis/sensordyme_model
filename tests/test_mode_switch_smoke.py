"""WP13: the hardware harness scripts, run against a device SIMULATOR (never the real Pi).

mode_switch_smoke.py runs against the real local API (core.dashboard.DashboardServer)
on loopback, with a fake runtime loop applying queued switches the way
services/runtime.py does (pop the pending preset, report it active). Pins that
`switch` without --yes is a dry run that sends NOTHING, that --yes records the
before/after preset, latency and outcome, that refusals, rejections, degraded
switches and silent timeouts are told apart, that simulator data is labelled
SIMULATED, and that the token is never written. room_session.py: --fake runs and
cue-schedule scoring never produce a claim, and `run` never writes to a device.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts" / "hw_validation"))

import mode_switch_smoke as mss  # noqa: E402
import room_session as rs  # noqa: E402

from core.dashboard import DashboardServer  # noqa: E402
from evaluation import fall_metrics as fm  # noqa: E402

TOKEN = "wp13-sim-token-0123456789"  # a test fixture, not a secret
PRESETS = {
    "driver_safety": {"title": "Driver Safety", "module": "driver_attention", "variants": {"teen": {}}},
    "elderly_monitoring": {"title": "Elderly", "module": "fall_detection"},
    "occupancy": {"title": "Occupancy", "module": "occupancy"},
}


class SimDevice:
    """The local API plus a stand-in runtime loop. SIMULATED (device id SD-SIM-...)."""

    def __init__(self, *, behaviour: str = "apply", delay_s: float = 0.15, guard=None) -> None:
        self.active = "driver_safety"
        self.behaviour = behaviour  # apply | ignore | reject | degrade
        self.delay_s = delay_s
        self.switch_state: dict | None = None
        self.server = DashboardServer(host="127.0.0.1", port=0, token=TOKEN, presets=PRESETS,
                                      active_preset=self.active, module_name="driver_attention",
                                      health_provider=self.health)
        self.server.preset_guard = guard
        self.applied: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def health(self) -> dict:
        monitoring = {"state": "ready", "active_preset": self.active,
                      "module": PRESETS[self.active.partition(":")[0]]["module"],
                      "versions": {"software": "sim"}, "perception": {"simulated": True}}
        if self.switch_state is not None:
            monitoring["preset_switch"] = self.switch_state
        return {"device_id": "SD-SIM-WP13", "simulated": True, "monitoring": monitoring}

    def _loop(self) -> None:
        while not self._stop.is_set():
            pending = self.server.pop_pending_preset()
            if pending is not None:
                time.sleep(self.delay_s)
                if self.behaviour == "apply":
                    self.active = pending
                    self.applied.append(pending)
                    self.server.set_active_preset(pending, "x")
                elif self.behaviour == "reject":
                    self.server.set_policy_state({"last_rejection": {
                        "kind": "preset", "subject": pending, "reasons": ["invalid setting"], "at": time.time(),
                        "code": "invalid_setting"}})
                elif self.behaviour == "degrade":
                    self.active = pending
                    self.switch_state = {"target": pending, "state": "degraded", "source": "local",
                                         "code": "detector_backend_failed"}
            time.sleep(0.02)

    def __enter__(self) -> SimDevice:
        self.server.start()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.server.close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server._port}"


@pytest.fixture(autouse=True)
def _token(monkeypatch):
    monkeypatch.setenv("SENSORDYME_TOKEN", TOKEN)


def _run(sim: SimDevice, *argv: str, out: Path | None = None) -> tuple[int, dict | None]:
    args = [argv[0], "--device", sim.url, "--operator", "OP1", *argv[1:]]
    if out is not None:
        args += ["--out", str(out)]
    rc = mss.main(args)
    return rc, json.loads(out.read_text()) if out is not None and out.exists() else None


# ------------------------------------------------------------------ mode_switch_smoke
def test_status_is_read_only_and_reports_the_active_preset(tmp_path):
    with SimDevice() as sim:
        rc, rec = _run(sim, "status", out=tmp_path / "s.json")
    assert rc == mss.SIMULATED
    assert rec["before"]["active_preset"] == "driver_safety"
    assert rec["before"]["simulated"] is True
    assert sim.applied == []


def test_switch_without_yes_is_a_dry_run_that_sends_nothing(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(mss.Device, "request_switch", lambda self, name: sent.append(name) or (202, {}))
    with SimDevice() as sim:
        rc, rec = _run(sim, "switch", "--to", "elderly_monitoring", out=tmp_path / "d.json")
        time.sleep(0.3)
        assert sim.server.pop_pending_preset() is None  # nothing was queued on the device
        active = sim.active
    assert rc == mss.DRY_RUN
    assert sent == [] and active == "driver_safety" and sim.applied == []
    assert rec["dry_run"] is True and rec["sent"] is False
    assert rec["plan"] == {"method": "POST", "path": "/api/preset", "body": {"preset": "elderly_monitoring"},
                           "from": "driver_safety", "to": "elderly_monitoring"}


def test_switch_with_yes_records_before_after_latency_and_converges(tmp_path):
    with SimDevice(delay_s=0.2) as sim:
        rc, rec = _run(sim, "switch", "--to", "elderly_monitoring", "--yes", "--timeout", "5", "--poll", "0.05",
                       out=tmp_path / "y.json")
    assert rc == mss.SIMULATED  # converged, but simulator data is never hardware evidence
    assert rec["outcome"] == "converged" and rec["verdict"] == "SIMULATED"
    assert rec["before"]["active_preset"] == "driver_safety"
    assert rec["after"]["active_preset"] == "elderly_monitoring"
    assert rec["after"]["module"] == "fall_detection"
    assert 0.15 <= rec["latency_s"] < 5
    assert rec["http_status"] == 202 and sim.applied == ["elderly_monitoring"]


def test_a_variant_converges_on_its_base_preset(tmp_path):
    with SimDevice() as sim:
        rc, rec = _run(sim, "switch", "--to", "driver_safety:teen", "--yes", "--timeout", "5", "--poll", "0.05",
                       out=tmp_path / "v.json")
    assert rc == mss.SIMULATED
    assert rec["outcome"] == "converged" and rec["after"]["active_preset"] == "driver_safety:teen"
    assert rec["latency_s"] >= 0.1  # not "converged" on the variant it started from


def test_an_immediate_refusal_is_recorded_as_refused(tmp_path):
    with SimDevice(guard=lambda name: "this device's role forbids it") as sim:
        rc, rec = _run(sim, "switch", "--to", "occupancy", "--yes", "--timeout", "2", out=tmp_path / "r.json")
    assert rec["outcome"] == "refused" and rec["http_status"] == 409
    assert rec["reply"]["refused"] is True
    assert rc == mss.SIMULATED  # an explicit refusal is a pass outcome (the device said what happened)


def test_a_runtime_rejection_is_recorded_as_rejected(tmp_path):
    with SimDevice(behaviour="reject") as sim:
        rc, rec = _run(sim, "switch", "--to", "occupancy", "--yes", "--timeout", "5", "--poll", "0.05",
                       out=tmp_path / "j.json")
    assert (rc, rec["outcome"]) == (mss.SIMULATED, "rejected")
    assert rec["after"]["last_rejection"]["code"] == "invalid_setting"


def test_a_degraded_switch_and_a_silent_timeout_fail(tmp_path):
    with SimDevice(behaviour="degrade") as sim:
        rc, rec = _run(sim, "switch", "--to", "occupancy", "--yes", "--timeout", "5", "--poll", "0.05",
                       out=tmp_path / "g.json")
    assert (rc, rec["outcome"]) == (mss.FAIL, "degraded")
    with SimDevice(behaviour="ignore") as sim:
        rc, rec = _run(sim, "switch", "--to", "occupancy", "--yes", "--timeout", "0.6", "--poll", "0.1",
                       out=tmp_path / "t.json")
    assert (rc, rec["outcome"], rec["latency_s"]) == (mss.FAIL, "timeout", None)
    assert rec["after"]["active_preset"] == "driver_safety"


def test_switching_to_the_active_preset_proves_nothing(tmp_path):
    with SimDevice() as sim:
        rc, rec = _run(sim, "switch", "--to", "driver_safety", "--yes", "--timeout", "2", "--poll", "0.05",
                       out=tmp_path / "a.json")
    assert (rc, rec["outcome"]) == (mss.FAIL, "already_active")


def test_an_unknown_preset_is_blocked_before_anything_is_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(mss.Device, "request_switch", lambda *a: pytest.fail("must not send"))
    with SimDevice() as sim:
        rc, _ = _run(sim, "switch", "--to", "no_such_mode", "--yes")
    assert rc == mss.BLOCKED


def test_watch_is_read_only_and_records_a_switch_made_elsewhere(tmp_path, monkeypatch):
    monkeypatch.setattr(mss.Device, "request_switch", lambda *a: pytest.fail("watch must never write"))
    with SimDevice() as sim:
        timer = threading.Timer(0.2, lambda: sim.server.request_preset("occupancy"))  # "the app" switches it
        timer.start()
        rc, rec = _run(sim, "watch", "--expect", "occupancy", "--timeout", "5", "--poll", "0.05",
                       out=tmp_path / "w.json")
        timer.cancel()
    assert (rc, rec["outcome"], rec["source"]) == (mss.SIMULATED, "converged", "cloud")
    assert rec["after"]["active_preset"] == "occupancy"


def test_the_token_is_never_written_and_never_sent_over_lan_http(tmp_path, capsys):
    with SimDevice() as sim:
        _run(sim, "switch", "--to", "occupancy", "--yes", "--timeout", "5", "--poll", "0.05",
             out=tmp_path / "k.json")
    assert TOKEN not in (tmp_path / "k.json").read_text()
    assert TOKEN not in capsys.readouterr().out
    rc = mss.main(["status", "--device", "http://192.0.2.10:8899"])  # TEST-NET: refused before any request
    assert rc == mss.BLOCKED
    assert "plain http" in capsys.readouterr().err


def test_a_wrong_token_is_blocked_not_failed(monkeypatch):
    monkeypatch.setenv("SENSORDYME_TOKEN", "wrong")
    with SimDevice() as sim:
        rc, _ = _run(sim, "status")
    assert rc == mss.BLOCKED


@pytest.mark.parametrize(("snap", "outcome"), [
    ({"active_preset": "a", "preset_switch": {"target": "b", "state": "applying"}}, None),
    ({"active_preset": "b", "preset_switch": {"target": "b", "state": "applying"}}, None),
    ({"active_preset": "b", "preset_switch": {"target": "b", "state": "active"}}, "converged"),
    ({"active_preset": "b", "preset_switch": {"target": "b", "state": "failed"}}, "degraded"),
    ({"active_preset": "a", "last_rejection": {"kind": "preset", "at": 50.0}}, None),  # older than the request
    ({"active_preset": "a", "last_rejection": {"kind": "rules", "at": 200.0}}, None),
    ({"active_preset": "a", "last_rejection": {"kind": "preset", "at": 200.0}}, "rejected"),
])
def test_classify(snap, outcome):
    assert mss.classify(snap, "b", 100.0) == outcome


# ------------------------------------------------------------------ room_session
def _room_args(plan: Path, **over) -> list[str]:
    base = {"subject": "S01", "session": "S01-a", "site": "LAB01", "distance": "near_2_4m", "angle": "side",
            "lighting": "day", "occlusion": "none"}
    base.update(over)
    return ["run", "--plan", str(plan), "--fake", *[x for k, v in base.items() for x in (f"--{k.replace('_', '-')}", v)]]


def test_every_block_plans_into_a_valid_matrix_cell(tmp_path):
    for bid, block in rs.BLOCKS.items():
        domain, steps = rs.build_plan([bid])
        matrix = fm.load_matrix(domain)
        assert block["cell"] in matrix.cells
        assert all(s["event"] is None or s["event"] in matrix.rules for s in steps)
    with pytest.raises(SystemExit, match="one domain"):
        rs.build_plan(["F1", "R1"])


def test_a_fake_fall_session_is_simulated_and_its_cue_score_claims_nothing(tmp_path):
    plan = tmp_path / "p"
    assert rs.main(["plan", "--blocks", "F1,N1", "--out", str(plan)]) == 0
    assert rs.main(_room_args(plan)) == 0
    session = json.loads((plan / "session_SIMULATED.json").read_text())
    assert session["simulated"] is True and session["device"]["url"] is None
    assert session["data_minimisation"]["video"] is False
    result = rs.score_session(session, bootstrap_n=20)
    assert result["evidence_level"] == rs.EVIDENCE_CUE
    det = result["scores"]["overall"]["detection"]["fall"]
    assert det["claim"] is None
    assert det["diagnostic_not_a_claim"]["recall"] == 1.0  # the fake raises each cued fall


def test_a_session_refuses_names_and_off_matrix_conditions_before_recording(tmp_path, capsys):
    plan = tmp_path / "p"
    rs.main(["plan", "--blocks", "F1", "--out", str(plan)])
    assert rs.main(_room_args(plan, subject="Jane Doe", lighting="moonlight")) == 2
    err = capsys.readouterr().err
    assert "not a pseudonym" in err and "--lighting" in err
    assert not (plan / "session_SIMULATED.json").exists()


def test_verified_labels_are_checked_against_the_session(tmp_path):
    plan = tmp_path / "p"
    rs.main(["plan", "--blocks", "F1", "--out", str(plan)])
    rs.main(_room_args(plan))
    session = json.loads((plan / "session_SIMULATED.json").read_text())
    doc = json.loads(json.dumps(fm.vocabulary()["document"]["example"]))
    result = rs.score_session(session, [doc], bootstrap_n=20)
    assert any("is not this session" in p for p in result["problems"]) and result["scores"] is None
    doc["clip"]["session"] = "S01-a"
    doc["clip"]["subject"] = "S01"
    result = rs.score_session(session, [doc], bootstrap_n=20)
    assert result["problems"] == [] and result["evidence_level"] == rs.EVIDENCE_VERIFIED
    assert result["scores"]["overall"]["detection"]["fall"]["claim"] is None  # simulated: withheld


def test_room_session_only_reads_the_device():
    source = (REPO / "scripts" / "hw_validation" / "room_session.py").read_text()
    assert 'method="GET"' in source
    assert "POST" not in source and "/api/preset" not in source


def test_run_refuses_a_device_in_the_wrong_mode(tmp_path, capsys):
    plan = tmp_path / "p"
    rs.main(["plan", "--blocks", "F1", "--out", str(plan)])
    with SimDevice() as sim:  # driver_safety / driver_attention, not fall_detection
        args = [a for a in _room_args(plan, consent_ref="CR-1") if a != "--fake"] + ["--url", sim.url]
        assert rs.main(args) == 2
        assert sim.applied == []
    assert "never switches modes" in capsys.readouterr().err
    assert not (plan / "session.json").exists()


def test_read_path_never_guesses():
    health = {"monitoring": {"perception": {"people": 3, "flag": True}}}
    assert rs.read_path(health, "monitoring.perception.people") == 3
    assert rs.read_path(health, "monitoring.perception.flag") is None
    assert rs.read_path(health, "monitoring.missing") is None
