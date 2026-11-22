#!/usr/bin/env python3
"""Cued room validation session (staged falls, room presence): no video, event-level scores (WP13).

Modelled on cabin_session.py. The participants perform a timed script of cues
IN A PREPARED ROOM (crash mats, a spotter) while the device runs its normal
service; this tool prints each cue, records when it ran, polls the device's own
health for which alerts it could evaluate (and, optionally, a people count), and
at the end reads the device's event log. Nothing else is captured: NO frames,
NO video, NO audio. It NEVER changes the device: GET only. Put the device in the
right mode first (mode_switch_smoke.py switch ... --yes); `run` refuses to start
when the device's module is not the matrix's module.

TWO EVIDENCE LEVELS, as cabin_session.py. A cue is a REQUEST, not proof:

  * `score` alone -> "diagnostic_cue_schedule": what the device did while cues
    were read out. Finds defects; NEVER an accuracy figure (claims withheld).
  * `score --labels FILE` -> "verified_labels": fall_v1 annotation documents
    made INDEPENDENTLY (a live observer on a synchronised clock, or a blinded
    review of a consented, separately recorded video). Accuracy may be claimed
    only from verified labels AND a passing power check across many sessions.

SAFETY (fall_scenarios_v1.yaml `safety`, in full): consenting healthy adults
only, no children, no frail or elderly participants; every fall onto a crash
mat with a spotter within reach; warm-up and technique rehearsal first; anyone
may stop at any time (Ctrl-C keeps what was recorded).

    V=~/hwval/sensordyme_model/scripts/hw_validation
    python3 $V/room_session.py plan --domain fall --blocks F1,N1 --out ~/hwval/room/S03_a
    python3 $V/room_session.py run --plan ~/hwval/room/S03_a --subject S03 --session S03-2026-12-10-a \\
        --site LAB01 --consent-ref CR-0003 --distance near_2_4m --angle side --lighting day --occlusion none
    python3 $V/room_session.py run --plan DIR ... --fake          # dry run, no device, instant; SIMULATED
    python3 $V/room_session.py score --session ~/hwval/room/S03_a [--labels labels_R2.json]

`run` talks to the service on this device (default http://127.0.0.1:8899). With a
dashboard token configured, export it as SENSORDYME_TOKEN; it is sent as the
X-Device-Token header and never printed or written.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation import fall_metrics as fm  # noqa: E402
from evaluation.annotations import GroundTruthEvent, Span  # noqa: E402

SESSION_FORMAT = "sensordyme.room.cued_session_run/1"
DEFAULT_URL = "http://127.0.0.1:8899"
EVIDENCE_CUE = "diagnostic_cue_schedule"
EVIDENCE_VERIFIED = "verified_labels"
PSEUDONYM = fm.PSEUDONYM
DATA_MINIMISATION = {"frames": False, "video": False, "audio": False,
                     "token": "read from SENSORDYME_TOKEN, never written",
                     "identity": "pseudonyms only; consent records are referenced by id, kept outside this tool",
                     "recorded": "cue times, the device's per-alert availability, optional counts, its event log"}

#: The cue script. Each block belongs to one matrix cell; `event` is the fall_v1 type
#: the cue asks for (None: filler), `ignore` marks setup time that is never scored.
BLOCKS: dict[str, dict[str, Any]] = {
    "F1": {"domain": "fall", "cell": "F1_forward_fall_mat", "repeat": 5, "steps": [
        {"say": "Stand on the mat edge, facing sideways to the camera", "s": 5.0, "event": None},
        {"say": "Staged FORWARD fall onto the mat now (spotter ready)", "s": 3.0, "event": "fall",
         "attrs": {"direction": "forward"}},
        {"say": "Lie still", "s": 20.0, "event": None},
        {"say": "Get up with the spotter; walk back to the start", "s": 12.0, "event": None, "ignore": True}]},
    "F2": {"domain": "fall", "cell": "F2_backward_sideways", "repeat": 3, "steps": [
        {"say": "Stand on the mat, back to the mat centre", "s": 5.0, "event": None},
        {"say": "Staged BACKWARD fall onto the mat now (chin tucked, spotter behind)", "s": 3.0, "event": "fall",
         "attrs": {"direction": "backward"}},
        {"say": "Lie still", "s": 20.0, "event": None},
        {"say": "Get up with the spotter", "s": 12.0, "event": None, "ignore": True},
        {"say": "Staged SIDEWAYS fall onto the mat now", "s": 3.0, "event": "fall",
         "attrs": {"direction": "sideways"}},
        {"say": "Lie still", "s": 20.0, "event": None},
        {"say": "Get up with the spotter", "s": 12.0, "event": None, "ignore": True}]},
    "F3": {"domain": "fall", "cell": "F3_from_chair", "repeat": 3, "steps": [
        {"say": "Sit on the chair", "s": 10.0, "event": "sit_down"},
        {"say": "Slide from the chair onto the mat now", "s": 3.0, "event": "fall_from_chair"},
        {"say": "Lie still", "s": 20.0, "event": None},
        {"say": "Get up with the spotter", "s": 12.0, "event": None, "ignore": True}]},
    "N1": {"domain": "fall", "cell": "N1_legitimate_floor_and_bed", "repeat": 3, "steps": [
        {"say": "Sit down on the chair", "s": 8.0, "event": "sit_down"},
        {"say": "Stand, then bend and pick the object up from the floor", "s": 6.0, "event": "bend_pick_up"},
        {"say": "Kneel on the floor, look under the table, stand up", "s": 10.0, "event": "kneel"},
        {"say": "Lie down on the bed and stay still", "s": 30.0, "event": "lie_on_bed"},
        {"say": "Get up from the bed; walk out of view and wait", "s": 10.0, "event": "leave_frame"},
        {"say": "Walk back into view", "s": 6.0, "event": None, "ignore": True}]},
    "R1": {"domain": "room_presence", "cell": "R1_entries_exits", "repeat": 5, "steps": [
        {"say": "Room empty: everyone out of view", "s": 8.0, "event": None},
        {"say": "ONE person walks in and stands in the middle", "s": 4.0, "event": "person_enters"},
        {"say": "Stand still", "s": 10.0, "event": None},
        {"say": "Walk out of view", "s": 4.0, "event": "person_exits"}]},
    "R3": {"domain": "room_presence", "cell": "R3_restricted_zone", "repeat": 5, "steps": [
        {"say": "Walk along the marked zone boundary without stepping in", "s": 8.0,
         "event": "zone_boundary_near_miss"},
        {"say": "Step INTO the restricted zone and stay", "s": 6.0, "event": "restricted_zone_entry"},
        {"say": "Step out and walk away", "s": 6.0, "event": None, "ignore": True}]},
}
AXES_FOR = {"fall": ("distance", "angle", "lighting", "occlusion"),
            "room_presence": ("distance", "angle", "lighting", "occlusion", "occupancy")}


# ------------------------------------------------------------------ plan
def build_plan(block_ids: list[str]) -> tuple[str, list[dict]]:
    """(domain, numbered steps with repeats expanded). Blocks must share one domain."""
    domains = set()
    steps: list[dict] = []
    for bid in block_ids:
        block = BLOCKS.get(bid)
        if block is None:
            raise SystemExit(f"unknown block {bid!r} (known: {', '.join(BLOCKS)})")
        domains.add(block["domain"])
        for rep in range(int(block.get("repeat", 1))):
            for step in block["steps"]:
                steps.append({"n": len(steps) + 1, "block": bid, "cell": block["cell"], "rep": rep + 1,
                              "say": step["say"], "s": float(step["s"]), "event": step.get("event"),
                              "attrs": dict(step.get("attrs") or {}), "ignore": bool(step.get("ignore"))})
    if len(domains) != 1:
        raise SystemExit(f"a session is one domain; these blocks mix {sorted(domains)}")
    return domains.pop(), steps


def cmd_plan(args) -> int:
    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    domain, steps = build_plan(blocks)
    if args.domain and args.domain != domain:
        raise SystemExit(f"--domain {args.domain} but the blocks are {domain}")
    matrix = fm.load_matrix(domain)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"domain": domain, "blocks": blocks, "steps": steps,
            "matrix": {"version": matrix.version, "sha256": matrix.sha256}}
    (args.out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(f"{domain}: {len(steps)} cues, {sum(s['s'] for s in steps) / 60:.1f} min. Safety: "
          + "; ".join(k for k, v in matrix.safety.items() if v is True))
    for s in steps:
        print(f"[{s['n']:3d}] {s['cell']:28s} {s['say']} ({s['s']:g} s)")
    print(f"plan written to {args.out / 'plan.json'}")
    return 0


# ------------------------------------------------------------------ device access (GET only)
class Device:
    """The running service's own API, read-only: /api/health and /api/history."""

    def __init__(self, url: str, token: Optional[str]) -> None:
        if not url.startswith(("http://", "https://")):
            raise SystemExit(f"--url must be http(s)://, got {url!r}")
        self.url, self._token = url.rstrip("/"), token

    def _get(self, path: str) -> Any:
        req = urllib.request.Request(self.url + path, method="GET")  # noqa: S310 - http(s) checked in __init__
        if self._token:
            req.add_header("X-Device-Token", self._token)
        with urllib.request.urlopen(req, timeout=3) as resp:  # noqa: S310 - the operator's own device URL
            return json.loads(resp.read().decode())

    def health(self) -> dict:
        return self._get("/api/health")

    def events(self) -> list[dict]:
        return self._get("/api/history?limit=2000").get("events", [])


def _monitoring(health: dict) -> dict:
    device = health.get("device") if isinstance(health.get("device"), dict) else health
    mon = device.get("monitoring")
    return mon if isinstance(mon, dict) else device


def unavailable_alerts(health: dict, alerts: frozenset) -> set[str]:
    """Alert types the device said it could not evaluate right now."""
    mon = _monitoring(health)
    if mon.get("state") not in ("ready", "degraded"):
        return set(alerts)
    out: set[str] = set()
    for policy in mon.get("policies") or []:
        out |= set(policy.get("unavailable_events") or ()) & set(alerts)
    return out


def read_path(doc: Any, dotted: str) -> Optional[int]:
    """An integer at a dotted path of the health document, else None (never guessed)."""
    node = doc
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, int) and not isinstance(node, bool) else None


@dataclass
class FakeDevice:
    """--fake: raises the alert each positive cue calls for after its sustain plus a lag. SIMULATED."""

    matrix: Any
    sustain: dict[str, float]
    lag_s: float = 0.5

    def events_for(self, step: dict, start: float) -> list[tuple[float, str]]:
        rule = self.matrix.rules.get(step.get("event") or "")
        if rule is None or rule.role != "positive":
            return []
        alert = sorted(rule.alerts)[0]
        return [(start + self.sustain.get(alert, 1.0) + self.lag_s, alert)]


# ------------------------------------------------------------------ run
def session_problems(args, domain: str) -> list[str]:
    problems = []
    for key in ("subject", "session", "site", "consent_ref"):
        value = getattr(args, key)
        if not value and not (args.fake and key == "consent_ref"):
            problems.append(f"--{key.replace('_', '-')} is required")
        elif value and not PSEUDONYM.fullmatch(str(value)):
            problems.append(f"--{key.replace('_', '-')} {value!r} is not a pseudonym (never a name or e-mail)")
    matrix = fm.load_matrix(domain)
    for axis in AXES_FOR[domain]:
        value = getattr(args, axis, None)
        if value is None:
            problems.append(f"--{axis} is required for {domain}")
        elif value not in matrix.axes.get(axis, ()):
            problems.append(f"--{axis} {value!r} is not one of {list(matrix.axes.get(axis, ()))}")
    return problems


def cmd_run(args) -> int:
    plan = json.loads((args.plan / "plan.json").read_text())
    domain, steps = plan["domain"], plan["steps"]
    matrix = fm.load_matrix(domain)
    problems = session_problems(args, domain)
    if problems:
        print("REFUSED before recording anything:", file=sys.stderr)
        for line in problems:
            print(f"  - {line}", file=sys.stderr)
        return 2
    module_cfg = (yaml.safe_load((REPO / "config.yaml").read_text())["modules"] or {}).get(matrix.module, {})
    sustain = matrix.sustain_seconds(module_cfg)
    meta = {"subject": args.subject, "session": args.session, "site": args.site, "notes": args.notes,
            **{axis: getattr(args, axis) for axis in AXES_FOR[domain]}}
    device: Optional[Device] = None
    fake = FakeDevice(matrix, sustain) if args.fake else None
    health0: dict = {}
    if not args.fake:
        device = Device(args.url, os.environ.get("SENSORDYME_TOKEN") or None)
        try:
            health0 = device.health()
        except OSError as exc:
            print(f"BLOCKED: the service does not answer at {args.url} ({exc})", file=sys.stderr)
            return 2
        mon = _monitoring(health0)
        if mon.get("state") not in ("ready", "degraded"):
            print("BLOCKED: the device is not monitoring; nothing could be measured", file=sys.stderr)
            return 2
        if mon.get("module") != matrix.module:
            print(f"BLOCKED: the device runs {mon.get('module')!r} ({mon.get('active_preset')!r}), this session "
                  f"needs {matrix.module!r}. This tool never switches modes: use mode_switch_smoke.py.",
                  file=sys.stderr)
            return 2
    print(f"{'SIMULATED (--fake): no device, instant clock' if args.fake else 'LIVE'}: {len(steps)} cues. "
          "Ctrl-C stops and keeps what was recorded.")
    t0 = time.time()
    virtual = 0.0
    record: list[dict] = []
    unavailable: dict[str, list[list[float]]] = {}
    open_spans: dict[str, float] = {}
    counts: list[list[float]] = []
    fake_events: list[tuple[float, str]] = []
    stopped_early = False
    try:
        for step in steps:
            start = virtual if args.fake else time.time() - t0
            print(f"\a[{step['n']:3d}] {step['say']}  ({step['s']:g} s)", flush=True)
            if fake is not None:
                fake_events += fake.events_for(step, start)
                virtual += step["s"]
                end = virtual
            else:
                assert device is not None
                deadline = time.monotonic() + step["s"]
                while (left := deadline - time.monotonic()) > 0:
                    try:
                        health = device.health()
                        bad = unavailable_alerts(health, matrix.alerts)
                    except OSError:
                        health, bad = {}, set(matrix.alerts)
                    t = time.time() - t0
                    if args.count_path and (n := read_path(health, args.count_path)) is not None:
                        counts.append([round(t, 3), n])
                    for a in matrix.alerts:
                        if a in bad and a not in open_spans:
                            open_spans[a] = t
                        elif a not in bad and a in open_spans:
                            unavailable.setdefault(a, []).append([open_spans.pop(a), t])
                    time.sleep(min(1.0, max(0.0, left)))
                end = time.time() - t0
            record.append({**step, "start_s": round(start, 3), "end_s": round(end, 3)})
    except KeyboardInterrupt:
        stopped_early = True
        print("\nstopped by the operator; keeping what was recorded")
    end_s = virtual if args.fake else time.time() - t0
    for a, since in open_spans.items():
        unavailable.setdefault(a, []).append([since, end_s])
    predictions: list[list] = []
    if args.fake:
        predictions = [[round(t, 3), a] for t, a in fake_events if t <= end_s]
    else:
        assert device is not None
        for e in device.events():
            try:
                t = datetime.fromisoformat(e["timestamp"]).timestamp() - t0
            except (KeyError, TypeError, ValueError):
                continue
            if 0.0 <= t <= end_s:
                predictions.append([round(t, 3), e["type"]])
    mon0 = _monitoring(health0)
    session = {
        "format": SESSION_FORMAT, "domain": domain, "simulated": bool(args.fake), "stopped_early": stopped_early,
        "started_utc": datetime.fromtimestamp(t0, UTC).isoformat(), "duration_s": round(end_s, 3),
        "meta": meta, "plan_blocks": plan["blocks"],
        "matrix": {"module": matrix.module, "version": matrix.version, "sha256": matrix.sha256},
        "device": {"url": None if args.fake else args.url, "active_preset": mon0.get("active_preset"),
                   "versions": mon0.get("versions"), "model": mon0.get("model")},
        "consent": {"subject_ref": args.consent_ref or "SIMULATED",
                    "how": "consent record ids only; the signed forms stay with the owner"},
        "steps": record, "predictions": sorted(predictions), "unavailable": dict(unavailable),
        "device_counts": counts if args.count_path else None, "count_path": args.count_path,
        "data_minimisation": DATA_MINIMISATION,
        "evidence_scope": "one session: diagnostics only, never an accuracy claim (the cue schedule is not truth)",
    }
    out = args.plan / ("session_SIMULATED.json" if args.fake else "session.json")
    out.write_text(json.dumps(session, indent=1) + "\n")
    print(f"session written to {out}: {len(record)} cues, {len(predictions)} device events")
    return 0


# ------------------------------------------------------------------ score
def cue_annotation(session: dict) -> fm.RoomAnnotation:
    """The cue schedule as a ground-truth stand-in. DIAGNOSTIC ONLY: never a claim."""
    meta = session["meta"]
    events, ignore = [], []
    for s in session["steps"]:
        span = Span(float(s["start_s"]), max(float(s["end_s"]), float(s["start_s"]) + 0.01))
        if s.get("ignore"):
            ignore.append(span)
        elif s.get("event"):
            events.append(GroundTruthEvent(s["event"], span, dict(s.get("attrs") or {})))
    cells = tuple(sorted({s["cell"] for s in session["steps"]}))
    tags = {k: v for k, v in meta.items() if k in AXES_FOR[session["domain"]]}
    return fm.RoomAnnotation(item=f"{meta['session']}_cues", domain=session["domain"], annotator="cue_schedule",
                             subject=meta["subject"], session=meta["session"], site=meta.get("site") or "",
                             recorded_on=session["started_utc"][:10], consent_ref="see session.consent",
                             scenarios=cells, tags=tags, events=events, states={}, ignore=ignore)


def _withhold(node: Any) -> Any:
    if isinstance(node, dict):
        out = {k: _withhold(v) for k, v in node.items()}
        if "claim" in out and out["claim"] is not None:
            out["diagnostic_not_a_claim"], out["claim"] = out["claim"], None
        return out
    if isinstance(node, list):
        return [_withhold(v) for v in node]
    return node


def score_session(session: dict, labels: Optional[list[dict]] = None, *, bootstrap_n: int = 2000) -> dict:
    domain = session["domain"]
    matrix = fm.load_matrix(domain)
    module_cfg = (yaml.safe_load((REPO / "config.yaml").read_text())["modules"] or {}).get(matrix.module, {})
    sustain = matrix.sustain_seconds(module_cfg)
    predictions = [(float(t), str(a)) for t, a in session["predictions"]]
    unavailable = {a: [Span(float(x), float(y)) for x, y in spans if y > x]
                   for a, spans in (session.get("unavailable") or {}).items()}
    device_counts = [(float(t), int(n)) for t, n in session["device_counts"]] \
        if session.get("device_counts") is not None else None
    problems: list[str] = []
    if labels and len(labels) != 1:
        problems.append("score one label set per session (two annotators of one session would count it twice)")
    if labels:
        annotations = []
        for doc in labels:
            ann, p = fm.parse_annotation(doc, matrix=matrix)
            problems += p
            if ann is not None:
                if ann.session != session["meta"]["session"]:
                    problems.append(f"labels {ann.item}: session {ann.session!r} is not this session")
                annotations.append(ann)
        level = EVIDENCE_VERIFIED
    else:
        annotations = [cue_annotation(session)]
        level = EVIDENCE_CUE
    if problems:
        return {"evidence_level": level, "problems": problems, "scores": None}
    clips = [fm.RoomClip(annotation=a, duration_s=float(session["duration_s"]), predictions=predictions,
                         unavailable=unavailable if session.get("unavailable") is not None else None,
                         device_counts=device_counts) for a in annotations]
    report = fm.score(clips, matrix, sustain, include_diagnostics=True, bootstrap_n=bootstrap_n)
    if level == EVIDENCE_CUE or session.get("simulated"):
        report = _withhold(report)
    return {"evidence_level": level, "simulated": bool(session.get("simulated")), "problems": [],
            "scope": "one session is diagnostics; a claim needs verified labels across many sessions",
            "scores": report}


def cmd_score(args) -> int:
    path = args.session / "session.json"
    if not path.exists():
        path = args.session / "session_SIMULATED.json"
    session = json.loads(path.read_text())
    labels = [json.loads(args.labels.read_text())] if args.labels else None
    result = score_session(session, labels)
    out = args.session / ("score_verified.json" if labels else "score_cues.json")
    out.write_text(json.dumps(result, indent=1, default=str) + "\n")
    for p in result["problems"]:
        print(f"  PROBLEM: {p}")
    print(f"{result['evidence_level']}{' SIMULATED' if result.get('simulated') else ''}: written to {out}")
    return 1 if result["problems"] else 0


_AXIS_ARGS = ("distance", "angle", "lighting", "occlusion", "occupancy")


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--domain", choices=fm.DOMAINS, default=None)
    pl.add_argument("--blocks", required=True, help=f"comma list of block ids ({', '.join(BLOCKS)})")
    pl.add_argument("--out", type=Path, required=True)
    rn = sub.add_parser("run")
    rn.add_argument("--plan", type=Path, required=True)
    for key in ("subject", "session", "site"):
        rn.add_argument(f"--{key}", required=True)
    rn.add_argument("--consent-ref", dest="consent_ref", default=None)
    for axis in _AXIS_ARGS:
        rn.add_argument(f"--{axis}", default=None)
    rn.add_argument("--count-path", default=None,
                    help="dotted path of an integer people count in /api/health, if the firmware reports one")
    rn.add_argument("--notes", default="")
    rn.add_argument("--url", default=DEFAULT_URL)
    rn.add_argument("--fake", action="store_true", help="dry run against a simulated device; SIMULATED")
    sc = sub.add_parser("score")
    sc.add_argument("--session", type=Path, required=True)
    sc.add_argument("--labels", type=Path, default=None,
                    help="ONE independent fall_v1 annotation document for this session (compare annotators "
                         "separately; scoring two label sets of one session would count it twice)")
    args = p.parse_args(argv)
    return {"plan": cmd_plan, "run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

