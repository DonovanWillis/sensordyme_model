"""Room ground truth (staged falls, room presence), its scenario matrices, and the evidence record.

Three things, all data-checked and all offline (no device, no network):

  * the ANNOTATION format for room clips (``schemas/fall_v1.json``): staged-fall
    and room-presence events, states, a people-count step series, ignore and
    uncertain spans, the clip's subject/session/site and consent reference;
  * the SCENARIO MATRICES (``schemas/fall_scenarios_v1.yaml``), loaded into the
    same ``evaluation.scenarios.Matrix`` the in-cabin matrix uses, so clips are
    scored by ``evaluation.event_metrics`` exactly like in-cabin clips: recall
    and latency per positive type, false alerts (and per hour), alerts on
    legitimate behaviour, abstentions, all behind the power check. Fall-specific
    extras: latency measured from when the person is on the floor, and people-
    count agreement for room presence;
  * the EVIDENCE RECORD (``fall_v1.json`` ``evidence_record``): what one measured
    run must state (device, release commit, artifact sha256s, hardware target,
    decoder, config hash, dataset manifest with a sha and consent reference per
    clip, an independent labeller, granularity, metrics with intervals) and how
    it maps onto ``core/model_registry.yaml``: an ``evidence_bindings`` entry and,
    for an event-level on-device run, an ``on_device_hardware`` card evidence item.
    ``registry_preview`` runs the registry's own validators on that mapping and
    says which tier it WOULD support. Nothing here writes the registry: a person
    reviews the record and edits the registry by hand (docs/VALIDATION_EVIDENCE.md).

    python -m evaluation.fall_metrics matrix                 # validate both matrices, print a summary
    python -m evaluation.fall_metrics annotation FILE.json   # check one annotation document
    python -m evaluation.fall_metrics evidence FILE.json     # check a record + registry preview
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from evaluation import event_metrics as em
from evaluation.annotations import GroundTruthEvent, Span, _span
from evaluation.annotations import parse as parse_v1
from evaluation.annotations_v2 import UncertainSpan
from evaluation.scenarios import MINIMUM_KEYS, ROLES, Cell, EventRule, Matrix, MatrixError, Minimums

SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
VOCAB_PATH = SCHEMA_DIR / "fall_v1.json"
MATRIX_PATH = SCHEMA_DIR / "fall_scenarios_v1.yaml"
ANNOTATION_SCHEMA = "sensordyme.room.annotation"
MATRIX_SCHEMA = "sensordyme.room.scenario_matrix"
EVIDENCE_SCHEMA = "sensordyme.validation.evidence"
DOMAINS = ("fall", "room_presence")

#: Safety flags the room matrices must carry with exactly these values.
REQUIRED_SAFETY = {
    "consenting_adults_only": True,
    "children_allowed": False,
    "frail_or_elderly_participants": False,
    "real_falls_claimed": False,
    "crash_mat_required": True,
    "spotter_present": True,
    "operator_present": True,
    "stop_any_time": True,
}
#: Pseudonyms only: never a name or an e-mail address (same rule as cabin_session.py).
PSEUDONYM = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
#: Data the product may never cite (mirrors core/model_registry.py's rule).
_FORBIDDEN_DATA = re.compile(r"state[ _-]?farm|kaggle|competition", re.IGNORECASE)
#: Fall positives whose attrs.on_floor_s is required (stillness timing starts there).
FLOOR_TYPES = ("fall", "fall_from_chair")


def vocabulary(path: str | Path = VOCAB_PATH) -> dict:
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------ scenario matrices
def _minimums(raw, fallback: Optional[Minimums], where: str, problems: list[str]) -> Minimums:
    raw = dict(raw or {})
    values: dict = {}
    for key in MINIMUM_KEYS:
        value = raw.get(key, getattr(fallback, key) if fallback else None)
        cast = float if key == "exposure_hours" else int
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            problems.append(f"{where}.minimums.{key} must be a positive number, got {value!r}")
            value = 1
        values[key] = cast(value)
    if unknown := sorted(set(raw) - set(MINIMUM_KEYS)):
        problems.append(f"{where}.minimums: unknown keys {unknown}")
    return Minimums(**values)


def parse_matrix(raw: dict, kind: str, *, vocab: Optional[dict] = None, sha256: str = "",
                 path: str = "") -> Matrix:
    """One matrix (``fall`` or ``room_presence``) of the room file. Raises MatrixError."""
    vocab = vocab if vocab is not None else vocabulary()
    known_events = set(vocab.get("events", {}))
    problems: list[str] = []
    if raw.get("schema") != MATRIX_SCHEMA:
        problems.append(f"schema must be {MATRIX_SCHEMA!r}")
    version = raw.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        problems.append("version must be a positive integer")
    if raw.get("annotation_schema") != vocab.get("version"):
        problems.append(f"annotation_schema {raw.get('annotation_schema')!r} does not match the "
                        f"vocabulary version {vocab.get('version')!r}")
    safety = dict(raw.get("safety") or {})
    for key, required in REQUIRED_SAFETY.items():
        if safety.get(key) is not required:
            problems.append(f"safety.{key} must be {required} (consenting healthy adults, mats, spotter, "
                            f"no real falls)")
    spec = (raw.get("matrices") or {}).get(kind)
    if not isinstance(spec, dict):
        raise MatrixError([*problems, f"matrices.{kind}: missing"])
    if spec.get("domain") != kind:
        problems.append(f"matrices.{kind}.domain must be {kind!r}")

    axes = {str(k): tuple(str(v) for v in values) for k, values in (spec.get("axes") or {}).items()}
    if not axes:
        problems.append(f"matrices.{kind}.axes: no tag vocabulary")
    required_tags = tuple(spec.get("required_clip_tags") or ())
    problems += [f"required_clip_tags: {a!r} is not an axis" for a in required_tags if a not in axes]
    defaults = _minimums((spec.get("defaults") or {}).get("minimums"), None, f"{kind}.defaults", problems)
    overall = _minimums((spec.get("overall") or {}).get("minimums"), defaults, f"{kind}.overall", problems)

    scoring = spec.get("scoring") or {}
    sustain_keys = {str(k): str(v) for k, v in (scoring.get("alerts") or {}).items()}
    if not sustain_keys:
        problems.append(f"{kind}.scoring.alerts: no alert types are scored")
    window = scoring.get("window") or {}
    early, late = float(window.get("early_s", 0.0)), float(window.get("late_s", 2.0))
    rules: dict[str, EventRule] = {}
    for gt_type, raw_rule in (scoring.get("events") or {}).items():
        rule = raw_rule or {}
        where = f"{kind}.scoring.events.{gt_type}"
        if gt_type not in known_events:
            problems.append(f"{where}: not a fall_v1 event type")
        role = rule.get("role")
        if role not in ROLES:
            problems.append(f"{where}: role {role!r} is not one of {ROLES}")
        alerts = frozenset(rule.get("alerts") or ())
        if not alerts:
            problems.append(f"{where}: no alerts listed")
        if unknown := sorted(alerts - set(sustain_keys)):
            problems.append(f"{where}: alerts {unknown} are not in scoring.alerts")
        e, lt = float(rule.get("early_s", early)), float(rule.get("late_s", late))
        if e < 0 or lt < 0:
            problems.append(f"{where}: early_s/late_s must be >= 0")
        rules[str(gt_type)] = EventRule(str(gt_type), str(role), alerts, e, lt)
    abstain = float(scoring.get("abstain_fraction", 0.5))
    if not 0 < abstain <= 1:
        problems.append(f"{kind}.scoring.abstain_fraction must be in (0, 1]")

    cells: dict[str, Cell] = {}
    for n, c in enumerate(spec.get("cells") or []):
        cid = str(c.get("id") or "")
        where = f"{kind}.cells[{n}]" + (f" ({cid})" if cid else "")
        if not cid:
            problems.append(f"{where}: no id")
            continue
        if cid in cells:
            problems.append(f"{where}: duplicate cell id")
        tags: dict[str, tuple[str, ...]] = {}
        for axis, raw_values in (c.get("tags") or {}).items():
            values = tuple(raw_values if isinstance(raw_values, list) else [raw_values])
            if axis not in axes:
                problems.append(f"{where}.tags.{axis}: not an axis")
            elif bad := [v for v in values if v not in axes[axis]]:
                problems.append(f"{where}.tags.{axis}: {bad} not in the axis vocabulary")
            tags[str(axis)] = tuple(str(v) for v in values)
        if not tags:
            problems.append(f"{where}: a cell needs at least one tag (which clips count toward it)")
        groups = {}
        for role_key, role in (("positives", "positive"), ("negatives", "negative"), ("boundary", "boundary")):
            types = tuple(str(t) for t in (c.get(role_key) or ()))
            for t in types:
                rule = rules.get(t)
                if rule is None:
                    problems.append(f"{where}.{role_key}: {t!r} has no scoring rule")
                elif rule.role != role:
                    problems.append(f"{where}.{role_key}: {t!r} is scored as {rule.role}, not {role}")
            groups[role_key] = types
        if c.get("safety_exempt") or c.get("exemptions"):
            problems.append(f"{where}: no cell may be exempt from the matrix safety rules")
        cells[cid] = Cell(
            id=cid, title=str(c.get("title") or cid), tags=tags,
            positives=groups["positives"], negatives=groups["negatives"], boundary=groups["boundary"],
            minimums=_minimums(c.get("minimums"), defaults, where, problems),
            cases=tuple(str(x) for x in c.get("cases") or ()),
            checklist=tuple(str(x) for x in c.get("checklist") or ()),
            safety=tuple(str(x) for x in c.get("safety") or ()),
        )
    if not cells:
        problems.append(f"{kind}.cells: the matrix has no cells")
    if problems:
        raise MatrixError(problems)
    return Matrix(version=int(version), sha256=sha256, path=path,
                  annotation_schema=int(raw["annotation_schema"]), safety=safety, axes=axes,
                  required_clip_tags=required_tags, cells=cells, rules=rules,
                  alert_sustain_keys=sustain_keys, module=str(scoring.get("module") or ""),
                  abstain_fraction=abstain, overall=overall)


def load_matrix(kind: str, path: str | Path = MATRIX_PATH, *, vocab: Optional[dict] = None) -> Matrix:
    if kind not in DOMAINS:
        raise MatrixError([f"unknown matrix {kind!r}; expected one of {DOMAINS}"])
    data = Path(path).read_bytes()
    return parse_matrix(yaml.safe_load(data), kind, vocab=vocab,
                        sha256=hashlib.sha256(data).hexdigest(), path=str(path))


# ------------------------------------------------------------------ annotations
@dataclass(frozen=True)
class CountSpan:
    span: Span
    count: int


@dataclass
class RoomAnnotation:
    """One room clip's ground truth. Duck-types AnnotationV2 for event_metrics.score_clip."""

    item: str
    domain: str
    annotator: str
    subject: str
    session: str
    site: str
    recorded_on: str
    consent_ref: str
    scenarios: tuple[str, ...]
    tags: dict
    events: list[GroundTruthEvent]
    states: dict[str, list[Span]]
    ignore: list[Span]
    uncertain: list[UncertainSpan] = field(default_factory=list)
    counts: list[CountSpan] = field(default_factory=list)
    duration_s: Optional[float] = None
    occupants: tuple[str, ...] = ()

    def excluded_for(self, event_types: set[str] | frozenset[str]) -> list[Span]:
        """Ignore spans plus every uncertain span covering any of ``event_types``."""
        return list(self.ignore) + [u.span for u in self.uncertain
                                    if not u.types or (u.types & set(event_types))]


def _date(text: Any) -> Optional[str]:
    try:
        return dt.date.fromisoformat(str(text)).isoformat()
    except ValueError:
        return None


def parse_annotation(doc: dict, *, vocab: Optional[dict] = None,
                     matrix: Optional[Matrix] = None) -> tuple[Optional[RoomAnnotation], list[str]]:
    """Validate a room annotation document. Returns (annotation or None, every problem found)."""
    vocab = vocab if vocab is not None else vocabulary()
    problems: list[str] = []
    if not isinstance(doc, dict):
        return None, ["not a JSON object"]
    if doc.get("schema") != ANNOTATION_SCHEMA or doc.get("version") != vocab.get("version"):
        problems.append(f"not a {ANNOTATION_SCHEMA} v{vocab.get('version')} document "
                        f"(schema {doc.get('schema')!r}, version {doc.get('version')!r})")
    domain = doc.get("domain")
    if domain not in DOMAINS:
        problems.append(f"domain must be one of {DOMAINS}, got {domain!r}")
    elif matrix is not None and matrix.module and domain != _domain_of(matrix):
        problems.append(f"domain {domain!r} does not match the {matrix.module} matrix")
    known_events = set(vocab.get("events", {}))
    known_states = set(vocab.get("states", {}))
    base, base_problems = parse_v1(doc, known_types=known_events)
    problems += base_problems
    annotator = str(doc.get("annotator") or "")
    if not annotator:
        problems.append("annotator is required (double annotation compares annotators)")
    elif not PSEUDONYM.fullmatch(annotator):
        problems.append("annotator must be a pseudonym (letters, digits, . _ -), never a name")

    clip: dict = doc["clip"] if isinstance(doc.get("clip"), dict) else {}
    for key in vocab.get("document", {}).get("clip_required", ()):
        if not clip.get(key):
            problems.append(f"clip.{key} is required")
    for key in ("subject", "session", "site", "consent_ref"):
        value = clip.get(key)
        if value and not PSEUDONYM.fullmatch(str(value)):
            problems.append(f"clip.{key} {value!r} is not a pseudonym (never a name or e-mail)")
    recorded_on = _date(clip.get("recorded_on")) if clip.get("recorded_on") else None
    if clip.get("recorded_on") and recorded_on is None:
        problems.append(f"clip.recorded_on: {clip.get('recorded_on')!r} is not YYYY-MM-DD")
    duration = clip.get("duration_s")
    if duration is not None and (isinstance(duration, bool) or not isinstance(duration, (int, float))
                                 or duration <= 0):
        problems.append(f"clip.duration_s must be a positive number, got {duration!r}")
        duration = None
    occupants = clip.get("occupants") or []
    if not isinstance(occupants, list) or not all(isinstance(o, str) and PSEUDONYM.fullmatch(o)
                                                  for o in occupants):
        problems.append("clip.occupants must be a list of pseudonyms")
        occupants = []
    occupant_refs = clip.get("occupant_consent_refs") or []
    if occupants and (not isinstance(occupant_refs, list) or len(occupant_refs) != len(occupants)):
        problems.append("clip.occupant_consent_refs: every other person in view needs their own consent ref")

    for name in (doc.get("states") or {}):
        if name not in known_states:
            problems.append(f"states.{name}: unknown state")
    ignore_reasons = set(vocab.get("ignore_reasons", ()))
    for n, raw in enumerate(doc.get("ignore") or []):
        if isinstance(raw, dict) and raw.get("reason") not in ignore_reasons:
            problems.append(f"ignore[{n}]: reason {raw.get('reason')!r} is not one of {sorted(ignore_reasons)}")
    uncertain = []
    reasons = set(vocab.get("uncertain_reasons", ()))
    for n, raw in enumerate(doc.get("uncertain") or []):
        if not isinstance(raw, dict):
            problems.append(f"uncertain[{n}]: not an object")
            continue
        span = _span(raw, f"uncertain[{n}]", problems)
        if raw.get("reason") not in reasons:
            problems.append(f"uncertain[{n}]: reason {raw.get('reason')!r} is not one of {sorted(reasons)}")
        types = frozenset(raw.get("types") or ())
        if bad := sorted(types - known_events):
            problems.append(f"uncertain[{n}]: unknown event types {bad}")
        if span is not None:
            uncertain.append(UncertainSpan(span, str(raw.get("reason")), types))

    counts: list[CountSpan] = []
    raw_counts = doc.get("counts") or []
    if raw_counts and domain != "room_presence":
        problems.append("counts: only room_presence clips carry a people-count series")
    for n, raw in enumerate(raw_counts):
        span = _span(raw, f"counts[{n}]", problems)
        value = raw.get("count") if isinstance(raw, dict) else None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            problems.append(f"counts[{n}]: count must be a non-negative integer, got {value!r}")
            continue
        if span is not None:
            counts.append(CountSpan(span, value))
    counts.sort(key=lambda c: c.span.start_s)
    for a, b in itertools.pairwise(counts):
        if b.span.start_s < a.span.end_s - 1e-9:
            problems.append(f"counts: spans overlap at {b.span.start_s}s (a step series cannot)")

    scenarios = tuple(str(s) for s in (doc.get("scenarios") or ()))
    tags = dict(doc.get("tags") or {})
    if matrix is not None:
        problems += matrix.clip_tag_problems(scenarios, tags)
    elif not scenarios:
        problems.append("scenarios: a clip must name at least one matrix cell")

    if base is not None:
        for e in base.events:
            if duration is not None and e.span.end_s > float(duration) + 1e-6:
                problems.append(f"{e.type} ends at {e.span.end_s}s, after the clip ({duration}s)")
            if e.type in FLOOR_TYPES:
                floor = e.attrs.get("on_floor_s")
                if isinstance(floor, bool) or not isinstance(floor, (int, float)):
                    problems.append(f"{e.type} at {e.span.start_s}s: attrs.on_floor_s is required")
                elif not e.span.start_s <= float(floor) <= e.span.end_s + 1e-6:
                    problems.append(f"{e.type} at {e.span.start_s}s: attrs.on_floor_s {floor} is outside "
                                    f"the event ({e.span.start_s}..{e.span.end_s})")
            for u in uncertain:
                if u.covers(e.type) and u.span.start_s <= e.span.start_s and e.span.end_s <= u.span.end_s:
                    problems.append(f"{e.type} at {e.span.start_s}s lies wholly inside an uncertain span "
                                    f"for its type: label it or mark it uncertain, not both")
    if problems or base is None:
        return None, problems
    return RoomAnnotation(
        item=base.item, domain=str(domain), annotator=annotator, subject=str(clip["subject"]),
        session=str(clip["session"]), site=str(clip["site"]), recorded_on=str(recorded_on),
        consent_ref=str(clip["consent_ref"]), scenarios=scenarios, tags=tags, events=base.events,
        states=base.states, ignore=base.ignore, uncertain=uncertain, counts=counts,
        duration_s=float(duration) if duration is not None else None, occupants=tuple(occupants)), []


def _domain_of(matrix: Matrix) -> str:
    return "fall" if matrix.module == "fall_detection" else "room_presence"


# ------------------------------------------------------------------ scoring
@dataclass
class RoomClip:
    """One scored clip: its ground truth, the module's alerts and (optionally) its count series."""

    annotation: RoomAnnotation
    duration_s: float
    predictions: list[tuple[float, str]]
    unavailable: Optional[dict[str, list[Span]]] = None  # alert -> spans it could not be evaluated; None: unknown
    device_counts: Optional[list[tuple[float, int]]] = None  # (t, count) samples; None: not recorded


def floor_latencies(clip: RoomClip, matrix: Matrix) -> list[float]:
    """Seconds from attrs.on_floor_s to the first catching alert, for each caught fall."""
    out: list[float] = []
    for e in clip.annotation.events:
        rule = matrix.rules.get(e.type)
        floor = e.attrs.get("on_floor_s")
        if rule is None or rule.role != "positive" or not isinstance(floor, (int, float)):
            continue
        lo, hi = rule.window(e.span.start_s, e.span.end_s)
        hits = sorted(t for t, a in clip.predictions if a in rule.alerts and lo <= t <= hi)
        if hits:
            out.append(round(hits[0] - float(floor), 3))
    return out


def _count_at(series: list[CountSpan], t: float) -> Optional[int]:
    for c in series:
        if c.span.start_s <= t < c.span.end_s:
            return c.count
    return None


def count_agreement(clip: RoomClip) -> Optional[dict]:
    """Per-sample agreement of the device's count with the labelled count (None: not recorded)."""
    if clip.device_counts is None or not clip.annotation.counts:
        return None
    excluded = clip.annotation.excluded_for(set())
    errors: list[int] = []
    for t, n in clip.device_counts:
        if any(s.contains(t) for s in excluded):
            continue
        truth = _count_at(clip.annotation.counts, t)
        if truth is not None:
            errors.append(abs(int(n) - truth))
    if not errors:
        return {"samples": 0, "mae": None, "exact_share": None}
    return {"samples": len(errors), "mae": sum(errors) / len(errors),
            "exact_share": sum(1 for e in errors if e == 0) / len(errors)}


def score(clips: Iterable[RoomClip], matrix: Matrix, sustain_s: dict[str, float], *,
          include_diagnostics: bool = False, bootstrap_n: int = 2000, seed: int = 0) -> dict:
    """Every metric for these clips: overall and per cell, each behind the power check."""
    clips = list(clips)
    per_subject: dict[str, em.Scores] = {}
    per_cell: dict[str, dict[str, em.Scores]] = {cid: {} for cid in matrix.cells}
    floor: list[float] = []
    count_rows: list[dict] = []
    for clip in clips:
        ann = clip.annotation
        scores = em.score_clip(em.ClipInput(item=ann.item, subject=ann.subject, annotation=ann,  # type: ignore[arg-type]
                                            duration_s=clip.duration_s, predictions=list(clip.predictions),
                                            unavailable=clip.unavailable), matrix, sustain_s)
        per_subject[ann.subject] = per_subject.get(ann.subject, em.Scores()).add(scores)
        for cid in ann.scenarios:
            if cid in per_cell:
                per_cell[cid][ann.subject] = per_cell[cid].get(ann.subject, em.Scores()).add(scores)
        floor += floor_latencies(clip, matrix)
        if (agreement := count_agreement(clip)) is not None:
            count_rows.append({"item": ann.item, "subject": ann.subject, **agreement})
    report: dict = {
        "matrix": {"module": matrix.module, "version": matrix.version, "sha256": matrix.sha256},
        "sustain_s": dict(sustain_s),
        "overall": em.summarise(per_subject, matrix=matrix, minimums=matrix.overall,
                                include_diagnostics=include_diagnostics, bootstrap_n=bootstrap_n, seed=seed),
        "cells": {},
        "scope": "staged scenarios by consenting healthy adults only; never evidence about real falls "
                 "of elderly or frail people",
    }
    for cid, cell in matrix.cells.items():
        report["cells"][cid] = em.summarise(per_cell[cid], matrix=matrix, minimums=cell.minimums,
                                            positives=cell.positives, negatives=cell.negatives,
                                            include_diagnostics=include_diagnostics,
                                            bootstrap_n=bootstrap_n, seed=seed)
    if _domain_of(matrix) == "fall":
        report["latency_from_floor_s"] = em._dist(floor)
    else:
        samples = sum(r["samples"] for r in count_rows)
        mae = (sum((r["mae"] or 0.0) * r["samples"] for r in count_rows) / samples) if samples else None
        exact = (sum((r["exact_share"] or 0.0) * r["samples"] for r in count_rows) / samples) if samples else None
        status, reasons = em.power(subjects=len({r["subject"] for r in count_rows if r["samples"]}),
                                   clips=len(count_rows), minimums=matrix.overall,
                                   events=samples or None) if count_rows else (em.NO_DATA, ["no count series"])
        report["count_agreement"] = {"status": status, "reasons": reasons,
                                     "n": {"clips": len(count_rows), "samples": samples},
                                     "claim": {"mae": mae, "exact_share": exact} if status == em.OK else None}
        if include_diagnostics and status == em.INSUFFICIENT:
            report["count_agreement"]["diagnostic_not_a_claim"] = {"mae": mae, "exact_share": exact,
                                                                   "per_clip": count_rows}
    return report


# ------------------------------------------------------------------ the evidence record
def _spec(vocab: Optional[dict] = None) -> dict:
    return (vocab if vocab is not None else vocabulary())["evidence_record"]


def evidence_record_problems(record: dict, *, vocab: Optional[dict] = None) -> list[str]:
    """Every way a record is incomplete or claims more than it measured (empty: well formed)."""
    spec = _spec(vocab)
    problems: list[str] = []
    if not isinstance(record, dict):
        return ["not a JSON object"]
    if record.get("schema") != spec["schema"] or record.get("version") != spec["version"]:
        problems.append(f"not a {spec['schema']} v{spec['version']} record")
    for key in spec["required"]:
        if record.get(key) in (None, "", [], {}):
            problems.append(f"{key} is required")
    if record.get("date") and _date(record["date"]) is None:
        problems.append(f"date {record['date']!r} is not YYYY-MM-DD")
    tier = record.get("tier")
    if tier is not None and tier not in spec["measurement_tiers"]:
        problems.append(f"tier must be one of {spec['measurement_tiers']} (production_permitted is an "
                        f"approval, never a measurement), got {tier!r}")
    kind = record.get("evidence_kind")
    if kind is not None and kind not in spec["evidence_kinds"]:
        problems.append(f"evidence_kind must be one of {spec['evidence_kinds']}, got {kind!r}")
    gran = record.get("granularity")
    if gran is not None and gran not in spec["granularities"]:
        problems.append(f"granularity must be one of {spec['granularities']}, got {gran!r}")

    device = record.get("device") if isinstance(record.get("device"), dict) else {}
    for key in spec["device_required"]:
        if key not in device:
            problems.append(f"device.{key} is required")
    simulated = device.get("simulated") is not False
    if simulated and (record.get("hardware_target") != "sim" or tier not in (None, "synthetic_tests")):
        problems.append("device.simulated: simulated data is never hardware evidence; it may only be "
                        "recorded with hardware_target sim at tier synthetic_tests")
    if str(device.get("id") or "").startswith("SD-SIM-") and not simulated:
        problems.append("device.id is a virtual device (SD-SIM-...) but device.simulated is false")

    release = record.get("release") if isinstance(record.get("release"), dict) else {}
    for key in spec["release_required"]:
        if not release.get(key):
            problems.append(f"release.{key} is required")
    if release.get("commit") and not _COMMIT.match(str(release["commit"])):
        problems.append("release.commit must be a full 40-character lowercase git sha")
    if release.get("config_sha256") and not _SHA256.match(str(release["config_sha256"])):
        problems.append("release.config_sha256 must be 64 lowercase hex characters")

    artifacts = record.get("artifacts") if isinstance(record.get("artifacts"), list) else []
    for n, a in enumerate(artifacts):
        if not isinstance(a, dict) or not a.get("path") or not _SHA256.match(str(a.get("sha256") or "")):
            problems.append(f"artifacts[{n}]: needs a path and a 64-hex sha256")

    data = record.get("dataset") if isinstance(record.get("dataset"), dict) else {}
    for key in spec["dataset_required"]:
        if data.get(key) in (None, "", []):
            problems.append(f"dataset.{key} is required")
    if str(data.get("split") or "").lower() == "train":
        problems.append("dataset.split: measured on the training split; that supports no claim")
    if data.get("manifest_sha256") and not _SHA256.match(str(data["manifest_sha256"])):
        problems.append("dataset.manifest_sha256 must be 64 lowercase hex characters")
    real_data = not str(data.get("manifest_id") or "").startswith("synthetic:")
    if real_data and data.get("consented") is not True:
        problems.append("dataset.consented must be true for any recorded footage or session")
    for n, clip in enumerate(data.get("clips") or []):
        if not isinstance(clip, dict):
            problems.append(f"dataset.clips[{n}]: not an object")
            continue
        for key in spec["clip_required"]:
            if not clip.get(key):
                problems.append(f"dataset.clips[{n}].{key} is required")
        if clip.get("sha256") and not _SHA256.match(str(clip["sha256"])):
            problems.append(f"dataset.clips[{n}].sha256 must be 64 lowercase hex characters")
        for key in ("subject", "consent_ref"):
            if clip.get(key) and not PSEUDONYM.fullmatch(str(clip[key])):
                problems.append(f"dataset.clips[{n}].{key} is not a pseudonym")

    gt = record.get("ground_truth") if isinstance(record.get("ground_truth"), dict) else {}
    for key in spec["ground_truth_required"]:
        if key not in gt:
            problems.append(f"ground_truth.{key} is required")
    if gt.get("method") is not None and gt["method"] not in spec["ground_truth_methods"]:
        problems.append(f"ground_truth.method must be one of {spec['ground_truth_methods']} (a cue schedule or "
                        f"the device's own output is never ground truth), got {gt['method']!r}")
    if "independent_of_system" in gt and gt["independent_of_system"] is not True:
        problems.append("ground_truth.independent_of_system must be true: labels made from the system's "
                        "output prove nothing about it")
    if gt.get("clock") is not None and gt["clock"] not in spec["clock_methods"]:
        problems.append(f"ground_truth.clock must be one of {spec['clock_methods']}")
    unc = gt.get("clock_uncertainty_s")
    if unc is not None and (isinstance(unc, bool) or not isinstance(unc, (int, float))
                            or unc > spec["max_clock_uncertainty_s"] or unc < 0):
        problems.append(f"ground_truth.clock_uncertainty_s must be 0..{spec['max_clock_uncertainty_s']} s")
    annotators = gt.get("annotators")
    if annotators is not None and (not isinstance(annotators, list) or not annotators
                                   or not all(isinstance(a, str) and PSEUDONYM.fullmatch(a) for a in annotators)):
        problems.append("ground_truth.annotators must be a non-empty list of pseudonyms")

    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    for name, m in metrics.items():
        where = f"metrics.{name}"
        if not isinstance(m, dict):
            problems.append(f"{where}: must be {{value, ci95, n, status}}")
            continue
        status = m.get("status")
        if status not in spec["metric_statuses"]:
            problems.append(f"{where}.status must be one of {spec['metric_statuses']}")
        if status == "ok":
            ci = m.get("ci95")
            if not isinstance(m.get("value"), (int, float)) or isinstance(m.get("value"), bool):
                problems.append(f"{where}: an ok metric needs a numeric value")
            if (not isinstance(ci, list) or len(ci) != 2
                    or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in ci)
                    or ci[0] > ci[1]):
                problems.append(f"{where}: an ok metric needs ci95 [low, high]")
            n = m.get("n")
            if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
                problems.append(f"{where}: an ok metric needs n (events, samples or seconds measured)")
        elif m.get("value") is not None:
            problems.append(f"{where}: a {status} metric must not carry a value (it is not a claim)")
    if real_data and tier not in (None, "synthetic_tests") and not any(
            isinstance(m, dict) and m.get("status") == "ok" for m in metrics.values()):
        problems.append(f"tier {tier}: no metric passed the power check; a run with only insufficient_data "
                        f"metrics is diagnostics, not evidence")

    if kind == "on_device_hardware":
        if gran != "event":
            problems.append("on_device_hardware evidence must be event-level")
        if simulated:
            problems.append("on_device_hardware evidence cannot come from a simulated device")
    if tier == "device_verified" and gran != "event":
        problems.append("device_verified needs event-level measurement")
    for value in (record.get("test_id"), data.get("manifest_id"), record.get("notes"), record.get("protocol")):
        if value and _FORBIDDEN_DATA.search(str(value)):
            problems.append(f"cites competition-only data ({value!r}); it can support nothing")
    return problems


def _ok_metrics(record: dict) -> dict:
    return {name: m["value"] for name, m in (record.get("metrics") or {}).items()
            if isinstance(m, dict) and m.get("status") == "ok"}


def _model_sha(record: dict, card) -> Optional[str]:
    """The measured artifact's sha: the one that is also a card artifact, else the first listed."""
    shas = [str(a.get("sha256")) for a in record.get("artifacts") or [] if isinstance(a, dict)]
    if card is not None:
        for sha in shas:
            if card.has_artifact(sha):
                return sha
    return shas[0] if shas else None


def to_registry_binding(record: dict, *, card=None, status: str = "current") -> dict:
    """The ``evidence_bindings`` entry this record maps onto (YAML-shaped dict)."""
    data = record.get("dataset") or {}
    release = record.get("release") or {}
    return {
        "id": f"{record.get('capability')}.{record.get('report_id')}",
        "capability": record.get("capability"),
        "tier": record.get("tier"),
        "model": record.get("model"),
        "model_sha256": _model_sha(record, card),
        "decoder": record.get("decoder"),
        "test_id": record.get("test_id"),
        "dataset_manifest": data.get("manifest_id"),
        "hardware_target": record.get("hardware_target"),
        "status": status,
        "date": record.get("date"),
        "metrics": _ok_metrics(record),
        "notes": (f"evidence record {record.get('report_id')}; device {(record.get('device') or {}).get('id')}; "
                  f"commit {str(release.get('commit') or '')[:12]}; config {str(release.get('config_sha256') or '')[:12]}; "
                  f"labels {(record.get('ground_truth') or {}).get('method')}"),
    }


def to_card_evidence(record: dict, *, card=None) -> dict:
    """The model-card ``evaluation.evidence`` item this record maps onto (YAML-shaped dict)."""
    data = record.get("dataset") or {}
    device = record.get("device") or {}
    return {
        "kind": record.get("evidence_kind"),
        "report_id": record.get("report_id"),
        "manifest_id": data.get("manifest_id"),
        "split": data.get("split"),
        "protocol": record.get("protocol"),
        "date": record.get("date"),
        "metrics": _ok_metrics(record),
        "backend": record.get("hardware_target"),
        "granularity": record.get("granularity"),
        "device": device.get("id") or "",
        "artifact_sha256": _model_sha(record, card),
        "consented": data.get("consented") is True,
        "shipped_config": record.get("shipped_config", True) is not False,
    }


def registry_preview(record: dict, registry=None) -> dict:
    """What this record would support, checked by core/model_registry.py's own rules.

    Read-only: the registry file is loaded, never written. ``supported_tier`` is
    the highest tier the binding would support for its capability on its own.
    """
    from core import model_registry as mr

    if registry is None:
        registry = mr.load_registry(validate=False)
    problems = evidence_record_problems(record)
    card = registry.card(str(record.get("model") or ""))
    binding_raw = to_registry_binding(record, card=card)
    evidence_raw = to_card_evidence(record, card=card)
    metrics = tuple((str(k), v) for k, v in binding_raw["metrics"].items())
    binding = mr.EvidenceBinding(
        id=str(binding_raw["id"]), capability=str(binding_raw["capability"] or ""),
        tier=str(binding_raw["tier"] or ""), model=str(binding_raw["model"] or ""),
        model_sha256=binding_raw["model_sha256"], decoder=str(binding_raw["decoder"] or ""),
        test_id=str(binding_raw["test_id"] or ""), dataset_manifest=str(binding_raw["dataset_manifest"] or ""),
        hardware_target=str(binding_raw["hardware_target"] or ""), status="current",
        date=str(binding_raw["date"] or ""), metrics=metrics, notes=binding_raw["notes"])
    binding_problems = mr.binding_violations(registry, binding)
    cap = registry.product_capability(binding.capability)
    supported = "exists_in_code"
    if cap is not None and not problems and not binding_problems:
        for tier in reversed(mr.TIERS[:-1]):  # never production_permitted: that is an approval
            if mr._supports(registry, cap, binding, tier):
                supported = tier
                break
    notes: list[str] = []
    if cap is None:
        notes.append(f"capability {binding.capability!r} is not a product capability")
    elif binding.hardware_target != cap.deployed_target:
        notes.append(f"hardware_target {binding.hardware_target} is not the deployed target "
                     f"{cap.deployed_target}: this can never make {cap.id} device_verified")
    card_problems: list[str] = []
    if record.get("evidence_kind") and card is not None:
        card_problems = mr._evidence_violations(card, len(card.evaluation.evidence),
                                                mr._evidence(evidence_raw))
    elif card is None:
        card_problems = [f"model {record.get('model')!r} is not registered"]
    return {"record_problems": problems, "binding": binding_raw, "binding_problems": binding_problems,
            "card_evidence": evidence_raw, "card_evidence_problems": card_problems,
            "supported_tier": supported, "notes": notes,
            "registry_written": False,
            "next_step": "review this preview; a person edits core/model_registry.yaml by hand"}


# ------------------------------------------------------------------ CLI
def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("matrix", "annotation", "evidence"):
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "matrix":
        rc = 0
        for kind in DOMAINS:
            try:
                m = load_matrix(kind)
            except MatrixError as exc:
                rc = 1
                for p in exc.problems:
                    print(f"  PROBLEM ({kind}): {p}")
                continue
            print(f"{kind} matrix v{m.version} sha256={m.sha256[:16]}: {len(m.cells)} cells, "
                  f"{len(m.rules)} scored event types, alerts {sorted(m.alerts)}")
        return rc
    if not rest:
        print(f"usage: python -m evaluation.fall_metrics {cmd} FILE.json")
        return 2
    try:
        doc = json.loads(Path(rest[0]).read_text())
    except (OSError, ValueError) as exc:
        print(f"cannot read {rest[0]}: {exc}")
        return 2
    if cmd == "annotation":
        domain = doc.get("domain") if isinstance(doc, dict) else None
        matrix = load_matrix(domain) if domain in DOMAINS else None
        ann, problems = parse_annotation(doc, matrix=matrix)
        for p in problems:
            print(f"  PROBLEM: {p}")
        if ann is not None:
            print(f"OK: {ann.item} ({ann.domain}), {len(ann.events)} events, annotator {ann.annotator}")
        return 0 if ann is not None else 1
    preview = registry_preview(doc)
    print(json.dumps(preview, indent=1, default=str))
    bad = preview["record_problems"] or preview["binding_problems"] or preview["card_evidence_problems"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
