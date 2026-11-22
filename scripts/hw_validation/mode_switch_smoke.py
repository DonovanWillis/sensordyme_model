#!/usr/bin/env python3
"""Supervised mode-switch smoke recorder: before/after active preset, latency, outcome (WP13).

READ-ONLY BY DEFAULT. Three commands:

  status   GET only: what the device says its mode is now (active preset, the
           monitoring state, any preset_switch / last_rejection it reports).
  watch    GET only: an operator switches the mode ELSEWHERE (the app, the
           cloud) and names the target here with --expect; this records when
           the device reports it, or the refusal, or that nothing happened.
  switch   Asks the device to switch with POST /api/preset (the local API the
           device's own dashboard uses). WITHOUT --yes it is a dry run: it reads
           the device, checks the target, prints exactly what it would send and
           exits 4 without sending anything. Only --yes sends the request.

    V=~/hwval/sensordyme_model/scripts/hw_validation
    SENSORDYME_TOKEN=... $PY $V/mode_switch_smoke.py status --device http://127.0.0.1:8899
    SENSORDYME_TOKEN=... $PY $V/mode_switch_smoke.py switch --device http://127.0.0.1:8899 \\
        --to elderly_monitoring --operator OP1 --out ~/hwval/modes/run1.json          # dry run
    SENSORDYME_TOKEN=... $PY $V/mode_switch_smoke.py switch ... --yes                  # really switch
    SENSORDYME_TOKEN=... $PY $V/mode_switch_smoke.py watch --device http://127.0.0.1:8899 \\
        --expect driver_safety --source cloud --operator OP1 --timeout 60

The record (format sensordyme.validation.mode_switch_smoke/1) holds the
operator's intended target (the ground truth for this check), the request time,
the before and after snapshots, the time the device first reported the target
(latency, at the poll resolution), and the outcome:

  converged  the device reports the target as its active preset
  refused    the device said no at once (HTTP 400/409: unknown preset, role)
  rejected   the device accepted the request but recorded a preset rejection
  degraded   the device reports the switch as degraded or failed (preset_switch)
  timeout    nothing within --timeout: a SILENT failure (the defect class of A1-1)
  already_active  the target was already active: nothing was tested (FAIL, rerun from another mode)

Exit codes (as check_live_status.py): 0 PASS (converged, or an explicit refusal
or rejection: the device said what happened), 1 FAIL (timeout, degraded, or the
wrong mode), 2 BLOCKED (unreachable, unauthorised, bad arguments), 3 SIMULATED
(the data comes from the virtual device: NOT hardware evidence), 4 DRY RUN.

The device token comes from the environment (--token-env, default
SENSORDYME_TOKEN), is sent as X-Device-Token, and is never printed or written.
It is not sent over plain http to anything but this machine unless
--allow-lan-http says so (run the tool ON the device instead).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

FORMAT = "sensordyme.validation.mode_switch_smoke/1"
PASS, FAIL, BLOCKED, SIMULATED, DRY_RUN = 0, 1, 2, 3, 4
LABELS = {PASS: "PASS", FAIL: "FAIL", BLOCKED: "BLOCKED", SIMULATED: "SIMULATED", DRY_RUN: "DRY RUN"}
SIM_ID_PREFIX = "SD-SIM-"
OUTCOMES_PASS = ("converged", "refused", "rejected")
SOURCES = ("local", "cloud", "app", "dashboard")


class UnavailableError(Exception):
    """The device could not be read (unreachable, refused, not JSON): BLOCKED, not FAIL."""


def preset_base(name: Optional[str]) -> str:
    """The preset name without settings (@...) or variant (:...)."""
    return str(name or "").partition("@")[0].partition(":")[0]


def is_loopback(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Device:
    """The device's local API. GETs always; POST only through ``request_switch``."""

    def __init__(self, url: str, token: Optional[str], *, timeout: float = 4.0) -> None:
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"--device must be http(s)://, got {url!r}")
        self.url, self._token, self.timeout = url.rstrip("/"), token, timeout
        self.posts = 0  # how many writes this object made (the dry-run guarantee is tested on it)

    def _request(self, method: str, path: str, body: Optional[dict] = None) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method)  # noqa: S310 - scheme checked
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self._token:
            req.add_header("X-Device-Token", self._token)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - operator's device
                return resp.status, json.loads(resp.read().decode() or "null")
        except urllib.error.HTTPError as exc:
            try:
                payload = json.loads(exc.read().decode() or "null")
            except ValueError:
                payload = None
            return exc.code, payload
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise UnavailableError(f"{method} {path}: {exc}") from None

    def get(self, path: str) -> Any:
        status, payload = self._request("GET", path)
        if status == 401:
            raise UnavailableError(f"GET {path}: HTTP 401 (set the device token in the token environment variable)")
        if status != 200:
            raise UnavailableError(f"GET {path}: HTTP {status}")
        return payload

    def request_switch(self, name: str) -> tuple[int, Any]:
        self.posts += 1
        return self._request("POST", "/api/preset", {"preset": name})


# ------------------------------------------------------------------ snapshots (pure; tested on fixtures)
def snapshot(health: dict, presets: Optional[dict], state: Optional[dict]) -> dict:
    """The selected fields one side of a switch needs, nothing more (no network block)."""
    device = health.get("device") if isinstance(health.get("device"), dict) else health
    monitoring = device.get("monitoring") if isinstance(device.get("monitoring"), dict) else {}
    perception = monitoring.get("perception") if isinstance(monitoring.get("perception"), dict) else {}
    policy = (state or {}).get("policy") if isinstance((state or {}).get("policy"), dict) else {}
    device_id = str(device.get("device_id") or "")
    return {
        "device_id": device_id or None,
        "active_preset": monitoring.get("active_preset"),
        "presets_active": (presets or {}).get("active"),
        "module": monitoring.get("module"),
        "monitoring_state": monitoring.get("state"),
        "reasons": monitoring.get("reasons"),
        "preset_switch": monitoring.get("preset_switch") or device.get("preset_switch"),
        "last_rejection": policy.get("last_rejection"),
        "versions": monitoring.get("versions"),
        "simulated": bool(device.get("simulated")) or bool(perception.get("simulated"))
        or device_id.startswith(SIM_ID_PREFIX),
        "taken_utc": datetime.now(UTC).isoformat(),
    }


def known_presets(presets: Optional[dict]) -> list[str]:
    return [str(p.get("name")) for p in (presets or {}).get("presets") or [] if isinstance(p, dict) and p.get("name")]


def classify(snap: dict, target: str, requested_at: float, before_rejection: Optional[dict] = None,
             before_active: Optional[str] = None) -> Optional[str]:
    """The outcome this snapshot shows for a switch to ``target`` requested at ``requested_at``, or None.

    A preset rejection counts only when it is new: not the one the device already
    reported before the request (``before_rejection``), and not stamped before it.
    Convergence is the exact target, or the same base preset in another spelling
    (an alias or normalised settings) ONLY once the active preset has changed from
    ``before_active``: a switch between variants of one preset must not "converge"
    on the variant it started from.
    """
    switch = snap.get("preset_switch") if isinstance(snap.get("preset_switch"), dict) else None
    if (switch and preset_base(switch.get("target")) == preset_base(target)
            and switch.get("state") in ("failed", "degraded")):
        return "degraded"
    rejection = snap.get("last_rejection") if isinstance(snap.get("last_rejection"), dict) else None
    if rejection and rejection.get("kind") == "preset" and rejection != before_rejection:
        at = rejection.get("at")
        if not isinstance(at, (int, float)) or at >= requested_at - 1.0:
            return "rejected"
    active = snap.get("active_preset") or snap.get("presets_active")
    changed = before_active is not None and active != before_active
    if active and (active == target or (changed and preset_base(active) == preset_base(target))):
        if switch and switch.get("state") == "applying":
            return None
        return "converged"
    return None


def verdict(outcome: str, simulated: bool) -> int:
    if outcome not in OUTCOMES_PASS:
        return FAIL
    return SIMULATED if simulated else PASS


# ------------------------------------------------------------------ commands
def read(device: Device) -> dict:
    health = device.get("/api/health")
    presets = device.get("/api/presets")
    try:
        state = device.get("/api/state")
    except UnavailableError:
        state = None  # older firmware or a narrower token: the rejection field is then unknown
    return snapshot(health, presets, state) | {"known_presets": known_presets(presets)}


def await_outcome(device: Device, target: str, requested_at: float, *, timeout_s: float, poll_s: float,
                  before_rejection: Optional[dict] = None, before_active: Optional[str] = None,
                  clock: Callable[[], float] = time.time,
                  sleep: Callable[[float], None] = time.sleep
                  ) -> tuple[str, Optional[float], Optional[dict], int]:
    """Poll (GET only) until the device shows an outcome or ``timeout_s`` passes."""
    polls = 0
    last: Optional[dict] = None
    deadline = requested_at + timeout_s
    while True:
        try:
            last = read(device)
            polls += 1
        except UnavailableError:
            last = None  # a restart mid-switch is possible; keep polling until the deadline
        now = clock()
        outcome = classify(last, target, requested_at, before_rejection, before_active) if last else None
        if outcome is not None:
            return outcome, round(now - requested_at, 3), last, polls
        if now >= deadline:
            return "timeout", None, last, polls
        sleep(poll_s)


def _record(args, kind: str, before: Optional[dict], **extra) -> dict:
    return {"format": FORMAT, "command": kind, "operator": args.operator, "source": getattr(args, "source", None),
            "device_url": args.device, "before": before,
            "token": "read from the environment; never written", **extra}


def _write(args, record: dict) -> None:
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n")
        print(f"record written to {out}")


def _device(args) -> Device:
    token = os.environ.get(args.token_env) or None
    if token and args.device.startswith("http://") and not is_loopback(args.device) and not args.allow_lan_http:
        raise ValueError("refusing to send the device token over plain http to another host; run this ON the "
                         "device (--device http://127.0.0.1:8899) or pass --allow-lan-http")
    return Device(args.device, token, timeout=args.http_timeout)


def cmd_status(args) -> int:
    device = _device(args)
    snap = read(device)
    print(f"active_preset={snap['active_preset']!r} monitoring={snap['monitoring_state']} "
          f"module={snap['module']} simulated={snap['simulated']}")
    _write(args, _record(args, "status", snap, outcome=None))
    return SIMULATED if snap["simulated"] else PASS


def cmd_switch(args) -> int:
    device = _device(args)
    before = read(device)
    target = args.to
    if preset_base(target) not in before["known_presets"]:
        print(f"BLOCKED: {preset_base(target)!r} is not a preset on this device "
              f"(known: {', '.join(before['known_presets'])})", file=sys.stderr)
        return BLOCKED
    plan = {"method": "POST", "path": "/api/preset", "body": {"preset": target},
            "from": before["active_preset"], "to": target}
    if not args.yes:
        print(f"DRY RUN: would POST /api/preset {{'preset': {target!r}}} "
              f"(device now {before['active_preset']!r}). Nothing was sent; rerun with --yes to switch.")
        _write(args, _record(args, "switch", before, dry_run=True, plan=plan, outcome=None, sent=False))
        return DRY_RUN
    print(f"SWITCHING {before['active_preset']!r} -> {target!r} (operator {args.operator})", flush=True)
    requested_at = time.time()
    status, reply = device.request_switch(target)
    if status in (400, 403, 409):
        outcome, latency, after, polls = "refused", round(time.time() - requested_at, 3), read(device), 1
    elif status == 401:
        print("BLOCKED: the device refused the token (HTTP 401)", file=sys.stderr)
        return BLOCKED
    elif status not in (200, 202):
        outcome, latency, after, polls = f"http_{status}", None, None, 0
    else:
        outcome, latency, after, polls = await_outcome(device, target, requested_at, timeout_s=args.timeout,
                                                       poll_s=args.poll, before_rejection=before["last_rejection"],
                                                   before_active=before["active_preset"])
        if outcome == "converged" and before["active_preset"] == target:
            outcome = "already_active"  # the device had nothing to do: this proves nothing about a switch
    simulated = bool(before["simulated"] or (after or {}).get("simulated"))
    record = _record(args, "switch", before, dry_run=False, plan=plan, sent=True,
                     requested_utc=datetime.fromtimestamp(requested_at, UTC).isoformat(),
                     http_status=status, reply={k: reply.get(k) for k in ("ok", "switching_to", "error", "refused")}
                     if isinstance(reply, dict) else None,
                     after=after, outcome=outcome, latency_s=latency, poll_s=args.poll, polls=polls,
                     simulated=simulated, verdict=LABELS[verdict(outcome, simulated)])
    print(f"{record['verdict']}: {outcome}" + (f" after {latency:.2f} s" if latency is not None else ""))
    _write(args, record)
    return verdict(outcome, simulated)


def cmd_watch(args) -> int:
    device = _device(args)
    before = read(device)
    started = time.time()
    print(f"WATCHING (read-only) for {args.expect!r}; switch it from the {args.source} now", flush=True)
    outcome, latency, after, polls = await_outcome(device, args.expect, started, timeout_s=args.timeout,
                                                   poll_s=args.poll, before_rejection=before["last_rejection"],
                                                   before_active=before["active_preset"])
    if outcome == "converged" and before["active_preset"] == args.expect:
        outcome = "already_active"  # nothing changed: this proves nothing about a switch
    simulated = bool(before["simulated"] or (after or {}).get("simulated"))
    record = _record(args, "watch", before, expect=args.expect,
                     watch_started_utc=datetime.fromtimestamp(started, UTC).isoformat(), after=after,
                     outcome=outcome, latency_s=latency, latency_note="from when watching started, not from "
                     "the operator's tap: record the tap time separately for a request-to-device latency",
                     poll_s=args.poll, polls=polls, simulated=simulated,
                     verdict=LABELS[verdict(outcome, simulated)])
    print(f"{record['verdict']}: {outcome}")
    _write(args, record)
    return verdict(outcome, simulated)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("status", "switch", "watch"):
        s = sub.add_parser(name)
        s.add_argument("--device", required=True, help="the device's local API, e.g. http://127.0.0.1:8899")
        s.add_argument("--token-env", default="SENSORDYME_TOKEN", help="environment variable holding the token")
        s.add_argument("--allow-lan-http", action="store_true",
                       help="send the token over plain http to another host (prefer running on the device)")
        s.add_argument("--http-timeout", type=float, default=4.0)
        s.add_argument("--operator", default=None, help="the operator's pseudonym (never a name)")
        s.add_argument("--out", default=None, help="write the JSON record here")
        if name in ("switch", "watch"):
            s.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for an outcome")
            s.add_argument("--poll", type=float, default=0.25, help="poll interval (latency resolution), s")
    sw = sub.choices["switch"]
    sw.add_argument("--to", required=True, help="preset name, optionally :variant (as the device accepts)")
    sw.add_argument("--source", default="local", choices=["local"])
    sw.add_argument("--yes", action="store_true", help="really send the switch (otherwise a dry run)")
    wa = sub.choices["watch"]
    wa.add_argument("--expect", required=True, help="the target the operator is switching to elsewhere")
    wa.add_argument("--source", default="cloud", choices=[s for s in SOURCES if s != "local"])
    args = p.parse_args(argv)
    try:
        return {"status": cmd_status, "switch": cmd_switch, "watch": cmd_watch}[args.cmd](args)
    except (UnavailableError, ValueError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return BLOCKED
    except KeyboardInterrupt:
        print("stopped by the operator", file=sys.stderr)
        return BLOCKED


if __name__ == "__main__":
    sys.exit(main())
