"""WP13: room ground truth (staged falls, room presence), its scenario matrices, and the evidence record.

Offline only: synthetic fixtures through evaluation/fall_metrics.py and the real
evaluation.event_metrics scoring. Pins that the matrices load and refuse to be
weakened (safety), that the annotation format refuses what it must (names,
missing on-floor time, overlapping counts, unconsented occupants), that scoring
counts what the hardware plan needs (caught falls and latency from the floor,
alerts on legitimate behaviour, boundary alerts tallied apart, count agreement),
that nothing is claimed below the power check, and that an evidence record maps
onto core/model_registry.yaml through the registry's OWN validators without the
registry file being written or gaining any claim.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from core import model_registry as mr
from evaluation import fall_metrics as fm
from evaluation.annotations import GroundTruthEvent, Span
from evaluation.scenarios import MatrixError

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "core" / "model_registry.yaml"
POSE_LANDMARK_SHA = "e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f"
SHIPPED_HEF_SHA = "e69136d3ebf3cc8ebaf3da5417a59962b139f3d3d67d715e9a9b1ae10963960e"
FLOAT_ONNX_SHA = "02d7ef7f35da6abfecdf2e04505b560451eb2dd9eff1cf335ab8e5370c126657"


def _raw() -> dict:
    return yaml.safe_load(fm.MATRIX_PATH.read_text())


# ------------------------------------------------------------------ matrices
@pytest.mark.parametrize("kind", fm.DOMAINS)
def test_both_matrices_load_and_every_cell_type_is_in_the_vocabulary(kind):
    m = fm.load_matrix(kind)
    vocab = fm.vocabulary()
    assert m.cells and m.rules
    assert set(m.rules) <= set(vocab["events"])
    for cell in m.cells.values():
        assert set(cell.positives) | set(cell.negatives) | set(cell.boundary) <= set(m.rules)
    assert m.safety["real_falls_claimed"] is False


def test_the_fall_matrix_scores_the_modules_fall_event_with_its_stillness_sustain():
    m = fm.load_matrix("fall")
    assert m.module == "fall_detection"
    assert m.alert_sustain_keys == {"fall": "stillness_duration_s"}
    config = yaml.safe_load((REPO / "config.yaml").read_text())["modules"]["fall_detection"]
    assert m.sustain_seconds(config)["fall"] == pytest.approx(float(config["stillness_duration_s"]))
    roles = {t: r.role for t, r in m.rules.items()}
    assert roles["fall"] == roles["fall_from_chair"] == "positive"
    assert {roles[t] for t in ("lie_on_bed", "sit_down", "bend_pick_up", "kneel", "leave_frame")} == {"negative"}
    assert roles["controlled_lie_floor"] == "boundary"


@pytest.mark.parametrize(("flag", "value"), [("consenting_adults_only", False), ("children_allowed", True),
                                        ("frail_or_elderly_participants", True), ("real_falls_claimed", True),
                                        ("crash_mat_required", False), ("spotter_present", False)])
def test_a_matrix_that_weakens_safety_is_refused(flag, value):
    raw = _raw()
    raw["safety"][flag] = value
    with pytest.raises(MatrixError, match=flag):
        fm.parse_matrix(raw, "fall")


def test_a_cell_claiming_an_exemption_or_a_misrolled_type_is_refused():
    raw = _raw()
    raw["matrices"]["fall"]["cells"][0]["safety_exempt"] = True
    raw["matrices"]["fall"]["cells"][1]["negatives"] = ["fall"]
    with pytest.raises(MatrixError) as exc:
        fm.parse_matrix(raw, "fall")
    text = str(exc.value)
    assert "exempt" in text and "scored as positive, not negative" in text


# ------------------------------------------------------------------ annotations
def _fall_doc(**over) -> dict:
    doc = copy.deepcopy(fm.vocabulary()["document"]["example"])
    doc.update(over)
    return doc


@pytest.mark.parametrize("key", ["example", "room_example"])
def test_the_schema_examples_are_valid_documents(key):
    doc = fm.vocabulary()["document"][key]
    ann, problems = fm.parse_annotation(doc, matrix=fm.load_matrix(doc["domain"]))
    assert problems == [] and ann is not None


def test_a_fall_without_its_on_floor_time_is_refused():
    doc = _fall_doc()
    doc["events"][0]["attrs"].pop("on_floor_s")
    ann, problems = fm.parse_annotation(doc, matrix=fm.load_matrix("fall"))
    assert ann is None and any("on_floor_s is required" in p for p in problems)


def test_identities_must_be_pseudonyms_and_occupants_need_consent():
    doc = _fall_doc()
    doc["clip"]["subject"] = "Jane Doe"
    doc["clip"]["occupants"] = ["S09"]
    ann, problems = fm.parse_annotation(doc, matrix=fm.load_matrix("fall"))
    assert ann is None
    assert any("not a pseudonym" in p for p in problems)
    assert any("occupant_consent_refs" in p for p in problems)


def test_counts_must_be_a_step_series_and_only_for_room_presence():
    room = copy.deepcopy(fm.vocabulary()["document"]["room_example"])
    room["counts"].append({"start_s": 40.0, "end_s": 60.0, "count": 2})
    _, problems = fm.parse_annotation(room, matrix=fm.load_matrix("room_presence"))
    assert any("overlap" in p for p in problems)
    fall = _fall_doc(counts=[{"start_s": 0.0, "end_s": 5.0, "count": 1}])
    _, problems = fm.parse_annotation(fall, matrix=fm.load_matrix("fall"))
    assert any("only room_presence" in p for p in problems)


def test_tags_outside_the_matrix_and_a_wrong_domain_are_refused():
    doc = _fall_doc()
    doc["tags"]["surface"] = "concrete"
    _, problems = fm.parse_annotation(doc, matrix=fm.load_matrix("fall"))
    assert any("tags.surface" in p for p in problems)
    _, problems = fm.parse_annotation(_fall_doc(), matrix=fm.load_matrix("room_presence"))
    assert any("does not match" in p for p in problems)


# ------------------------------------------------------------------ scoring (synthetic fixtures)
def _ann(subject: str, events: list[tuple[str, float, float, dict]], *, cells=("F1_forward_fall_mat",),
         domain="fall", counts=None, ignore=()) -> fm.RoomAnnotation:
    return fm.RoomAnnotation(
        item=f"{subject}_clip", domain=domain, annotator="R1", subject=subject, session=f"{subject}-a",
        site="LAB01", recorded_on="2026-12-10", consent_ref=f"CR-{subject}", scenarios=tuple(cells),
        tags={}, events=[GroundTruthEvent(t, Span(a, b), attrs) for t, a, b, attrs in events],
        states={}, ignore=[Span(a, b) for a, b in ignore], counts=counts or [])


def test_a_staged_fall_is_caught_and_latency_is_measured_from_onset_and_from_the_floor():
    m = fm.load_matrix("fall")
    ann = _ann("S01", [("fall", 10.0, 12.0, {"on_floor_s": 11.5}), ("sit_down", 40.0, 42.0, {}),
                       ("controlled_lie_floor", 60.0, 70.0, {})])
    clip = fm.RoomClip(ann, 120.0, predictions=[(13.6, "fall"), (41.0, "fall"), (65.0, "fall"), (100.0, "fall")],
                       unavailable={})
    report = fm.score([clip], m, {"fall": 1.5}, include_diagnostics=True, bootstrap_n=50)
    det = report["overall"]["detection"]["fall"]
    assert det["status"] == "insufficient_data" and det["claim"] is None  # one subject is never a claim
    diag = det["diagnostic_not_a_claim"]
    assert diag["recall"] == 1.0 and diag["latency_s"]["p50"] == pytest.approx(3.6)
    assert report["latency_from_floor_s"]["p50"] == pytest.approx(2.1)
    alerts = report["overall"]["alerts"]["fall"]["diagnostic_not_a_claim"]
    assert alerts["false_alerts"] == 2  # the sit_down alert and the unexplained one at 100 s
    assert alerts["false_alerts_on_legitimate_behaviour"] == 1
    assert alerts["boundary_alerts"] == 1  # the controlled lie-down: neither true nor false
    assert "real falls" in report["scope"]


def test_a_missed_fall_while_the_device_said_pose_was_unavailable_is_an_abstention():
    m = fm.load_matrix("fall")
    ann = _ann("S01", [("fall", 10.0, 12.0, {"on_floor_s": 11.5})])
    clip = fm.RoomClip(ann, 60.0, predictions=[], unavailable={"fall": [Span(9.0, 13.0)]})
    diag = fm.score([clip], m, {}, include_diagnostics=True, bootstrap_n=10)["overall"]["detection"]["fall"]
    assert diag["diagnostic_not_a_claim"]["missed_abstained"] == 1
    assert diag["diagnostic_not_a_claim"]["missed_silent"] == 0


def test_with_enough_subjects_and_events_a_claim_carries_intervals():
    raw = _raw()
    small = {"subjects": 3, "clips": 3, "events": 3, "negative_events": 1, "exposure_hours": 0.01}
    raw["matrices"]["fall"]["overall"]["minimums"] = small
    m = fm.parse_matrix(raw, "fall")
    clips = [fm.RoomClip(_ann(s, [("fall", 10.0, 12.0, {"on_floor_s": 11.0})]), 60.0,
                         predictions=[(13.0, "fall")] if s != "S3" else [], unavailable={})
             for s in ("S1", "S2", "S3", "S4")]
    det = fm.score(clips, m, {"fall": 1.5}, bootstrap_n=200)["overall"]["detection"]["fall"]
    assert det["status"] == "ok"
    claim = det["claim"]
    assert claim["recall"] == pytest.approx(0.75)
    lo, hi = claim["recall_wilson95"]
    assert lo < 0.75 < hi
    assert claim["recall_subject_bootstrap95"] is not None


def test_room_presence_scores_entries_and_count_agreement():
    m = fm.load_matrix("room_presence")
    counts = [fm.CountSpan(Span(0.0, 10.0), 0), fm.CountSpan(Span(10.0, 30.0), 1), fm.CountSpan(Span(30.0, 40.0), 0)]
    ann = _ann("S01", [("person_enters", 10.0, 11.0, {}), ("person_exits", 30.0, 31.0, {})],
               cells=("R1_entries_exits",), domain="room_presence", counts=counts)
    device_counts = [(5.0, 0), (15.0, 1), (25.0, 2), (35.0, 0)]
    clip = fm.RoomClip(ann, 40.0, predictions=[(11.5, "occupancy_change")], unavailable={},
                       device_counts=device_counts)
    report = fm.score([clip], m, {}, include_diagnostics=True, bootstrap_n=10)
    det = report["overall"]["detection"]
    assert det["person_enters"]["diagnostic_not_a_claim"]["recall"] == 1.0
    assert det["person_exits"]["diagnostic_not_a_claim"]["recall"] == 0.0
    agreement = fm.count_agreement(clip)
    assert agreement == {"samples": 4, "mae": 0.25, "exact_share": 0.75}
    assert report["count_agreement"]["status"] == "insufficient_data"
    assert report["count_agreement"]["claim"] is None


def test_count_agreement_is_absent_when_the_device_did_not_report_counts():
    ann = _ann("S01", [], cells=("R1_entries_exits",), domain="room_presence",
               counts=[fm.CountSpan(Span(0.0, 10.0), 1)])
    assert fm.count_agreement(fm.RoomClip(ann, 10.0, predictions=[])) is None


# ------------------------------------------------------------------ the evidence record
def _record(**over) -> dict:
    """A SYNTHETIC, well-formed record (a fixture: no such run exists)."""
    rec = {
        "schema": fm.EVIDENCE_SCHEMA, "version": 1, "report_id": "fixture-fall-001", "date": "2026-12-20",
        "capability": "fall_detection", "model": "mediapipe_pose", "decoder": "n/a", "hardware_target": "pi5_cpu",
        "tier": "device_verified", "evidence_kind": "on_device_hardware", "granularity": "event",
        "protocol": "docs/VALIDATION_EVIDENCE.md", "test_id": "scripts/hw_validation/room_session.py:F1",
        "device": {"id": "PI-FIXTURE-01", "hardware": "Pi 5 + Camera Module 3 NoIR", "simulated": False},
        "release": {"commit": "a" * 40, "config_sha256": "b" * 64},
        "artifacts": [{"path": "mediapipe/modules/pose_landmark/pose_landmark_full.tflite",
                       "sha256": POSE_LANDMARK_SHA}],
        "dataset": {"manifest_id": "fixture-manifest", "manifest_sha256": "c" * 64, "split": "test",
                    "consented": True,
                    "clips": [{"id": "S01_fall_001", "sha256": "d" * 64, "subject": "S01", "consent_ref": "CR-1"}]},
        "ground_truth": {"method": "video_review", "independent_of_system": True, "blinded": True,
                         "clock": "video_clock_overlay", "clock_uncertainty_s": 0.2, "annotators": ["R1", "R2"]},
        "metrics": {"fall_recall": {"value": 0.92, "ci95": [0.83, 0.96], "n": 75, "status": "ok"},
                    "false_alerts_per_hour": {"value": None, "ci95": None, "n": 2, "status": "insufficient_data"}},
    }
    rec.update(over)
    return rec


def test_a_complete_record_is_well_formed():
    assert fm.evidence_record_problems(_record()) == []


@pytest.mark.parametrize(("change", "needle"), [
    ({"tier": "production_permitted"}, "approval"),
    ({"device": {"id": "SD-SIM-1", "hardware": "virtual", "simulated": True}}, "simulated"),
    ({"ground_truth": {"method": "cue_schedule", "independent_of_system": False, "clock": "same_host",
                       "clock_uncertainty_s": 1.0, "annotators": ["R1"]}}, "independent_of_system"),
    ({"granularity": "frame"}, "event-level"),
    ({"release": {"commit": "abc", "config_sha256": "b" * 64}}, "40-character"),
    ({"metrics": {"fall_recall": {"value": 0.9, "n": 10, "status": "ok"}}}, "ci95"),
    ({"metrics": {"fall_recall": {"value": 0.9, "n": 3, "status": "insufficient_data"}}}, "not a claim"),
    ({"test_id": "kaggle fall set"}, "competition"),
])
def test_records_that_claim_more_than_they_measured_are_refused(change, needle):
    problems = fm.evidence_record_problems(_record(**change))
    assert any(needle in p for p in problems), problems


def test_a_train_split_and_unconsented_clips_are_refused():
    rec = _record()
    rec["dataset"] = {**rec["dataset"], "split": "train", "consented": False}
    rec["dataset"]["clips"] = [{"id": "x", "sha256": "d" * 64, "subject": "S01"}]
    problems = fm.evidence_record_problems(rec)
    assert any("training split" in p for p in problems)
    assert any("consented" in p for p in problems)
    assert any("consent_ref" in p for p in problems)


def test_the_record_maps_onto_the_registry_through_its_own_validators_without_writing_it():
    before = hashlib.sha256(REGISTRY.read_bytes()).hexdigest()
    preview = fm.registry_preview(_record())
    assert preview["record_problems"] == []
    assert preview["binding_problems"] == [] and preview["card_evidence_problems"] == []
    assert preview["supported_tier"] == "device_verified"
    assert preview["binding"]["model_sha256"] == POSE_LANDMARK_SHA
    assert preview["binding"]["metrics"] == {"fall_recall": 0.92}  # insufficient metrics are not exported
    assert preview["card_evidence"]["kind"] == "on_device_hardware"
    assert preview["registry_written"] is False
    assert hashlib.sha256(REGISTRY.read_bytes()).hexdigest() == before
    # the registry itself still claims nothing new: fall_detection stays at synthetic_tests
    registry = mr.load_registry()
    assert registry.product_capability("fall_detection").claimed_tier == "synthetic_tests"
    assert not any(b.capability == "fall_detection" and b.tier == "device_verified" for b in registry.bindings)


def test_a_float_onnx_measurement_can_never_make_the_detector_device_verified():
    """V4: the shipped artifact is the .hef; a surrogate's sha supports less, and a wrong target never does."""
    rec = _record(capability="person_detection", model="damo_yolo_tinynasl20_t_coco80", decoder="legacy",
                  hardware_target="hailo8l_int8",
                  artifacts=[{"path": "damo_yolo_t.onnx", "sha256": FLOAT_ONNX_SHA}])
    preview = fm.registry_preview(rec)
    assert preview["supported_tier"] == "video_evidence"
    assert any("sha256 of one of this card's artifacts" in p for p in preview["card_evidence_problems"])
    rec["artifacts"] = [{"path": "models/damoyolo_tinynasL20_T.hef", "sha256": SHIPPED_HEF_SHA}]
    assert fm.registry_preview(rec)["supported_tier"] == "device_verified"
    rec["hardware_target"] = "oryn_gpu_float"
    preview = fm.registry_preview(rec)
    assert preview["supported_tier"] == "video_evidence"
    assert any("deployed target" in n for n in preview["notes"])


def test_the_cli_checks_the_matrices_and_a_record(tmp_path, capsys):
    assert fm.main(["matrix"]) == 0
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(_record()))
    assert fm.main(["evidence", str(path)]) == 0
    assert '"registry_written": false' in capsys.readouterr().out
