"""dataops.hardneg: categories, privacy, review queue, and the human-only label gate."""

from __future__ import annotations

import json
import stat

import pytest

from dataops import hardneg, paths


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "data"))
    paths.ensure_layout()
    return tmp_path / "data"


def _frame(i, dets=(), events=(), luma=None, session="aaaaaaaaaaaa"):
    f = {"frame_id": f"f{i}", "session": session, "timestamp": 1000.0 + i, "device_id": "HW-SERIAL-123",
         "model_version": "damo-yolo-t@test", "module": "fall_detection", "image": f"cap/f{i}.jpg",
         "width": 640, "height": 480, "detections": list(dets), "events": list(events),
         "face_landmarks": [[1, 2]], "owner_email": "someone@example.invalid"}
    if luma:
        f["luma"] = luma
    return f


P = {"label": "person", "confidence": 0.9}


def _frames():
    return [
        _frame(0, [dict(P, box=[100, 100, 200, 300], track_id=1)]),
        _frame(1, [dict(P, box=[102, 100, 202, 300], track_id=2)]),  # same place, new id: id switch
        _frame(2, [dict(P, box=[300, 100, 400, 300], track_id=2), dict(P, box=[302, 101, 401, 301], track_id=3)]),
        _frame(3, [dict(P, box=[0, 50, 90, 300], track_id=2)]),  # truncated at the border
        _frame(4, [{"label": "person", "confidence": 0.3, "box": [10, 10, 50, 50]}],
               luma={"mean": 12.0, "std": 5.0}),
        _frame(5, [dict(P, box=[500, 100, 600, 300])],
               events=[{"type": "fall", "event_id": "e" * 32, "confidence": 0.8}]),
        _frame(6, [{"label": "dog", "confidence": 0.8, "box": [100, 300, 200, 400]}],
               events=[{"type": "zone_intrusion", "event_id": "z" * 32}]),
        _frame(30, []),
    ]


def _gt():
    return {
        "f5": {"frame_id": "f5", "boxes": [], "events": []},  # nobody there, no fall
        "f6": {"frame_id": "f6", "boxes": [{"label": "cat", "box": [100, 300, 200, 400]}], "events": []},
        "f30": {"frame_id": "f30", "boxes": [{"label": "person", "box": [10, 10, 100, 200]}],
                "events": [{"type": "fall"}]},
    }


def _outcomes():
    return [{"event_id": "z" * 32, "event_type": "zone_intrusion", "review": "false_positive"},
            {"event_type": "fall", "review": "missed", "frame_id": "f2"}]


def _mine(root):
    salt = hardneg._salt(root / "hard-negatives")
    frames = [hardneg.sanitize(f, salt) for f in _frames()]
    return frames, hardneg.mine(frames, gt=_gt(), outcomes=_outcomes(), window=2)


def test_every_category_is_found(root):
    _, cands = _mine(root)
    found = {c["category"] for c in cands}
    assert set(hardneg.CATEGORIES) <= found, set(hardneg.CATEGORIES) - found


def test_sanitize_hashes_device_and_drops_unlisted_fields(root):
    frames, cands = _mine(root)
    text = json.dumps(frames) + json.dumps(cands)
    assert "HW-SERIAL-123" not in text and "example.invalid" not in text and "face_landmarks" not in text
    assert all(c["device"].startswith("dev_") for c in cands)
    with pytest.raises(ValueError, match="relative"):
        hardneg.sanitize(dict(_frame(9), image="/abs/path.jpg"), b"k")


def test_candidates_keep_context_and_metadata_but_no_label(root):
    _, cands = _mine(root)
    c = next(c for c in cands if c["category"] == "id_switch")
    assert c["context_frames"] == ["f0", "f1", "f2", "f3"]  # +-2 around f1
    assert c["model_version"] == "damo-yolo-t@test" and c["timestamp"] == 1001.0
    assert all(c["label"] is None and c["status"] == "pending_review" for c in cands)
    fp = next(c for c in cands if c["category"] == "false_security_alert")
    assert fp["event_id"] == "z" * 32


def test_queue_files_are_private_and_model_output_is_only_a_prediction(root):
    _, cands = _mine(root)
    summary = hardneg.export_queue(cands, "run1")
    qdir = hardneg.queue_dir("run1")
    for name in ("queue.jsonl", "labelstudio_tasks.json", "summary.json"):
        assert stat.S_IMODE((qdir / name).stat().st_mode) == 0o600
    assert stat.S_IMODE(qdir.stat().st_mode) == 0o700
    tasks = json.loads((qdir / "labelstudio_tasks.json").read_text())
    assert tasks and all("annotations" not in t and "predictions" in t for t in tasks)
    assert summary["candidates"] == len(cands)


def test_only_named_human_labels_become_a_new_immutable_version(root):
    _, cands = _mine(root)
    hardneg.export_queue(cands, "run2")
    fp = next(c for c in cands if c["category"] == "fp_person")
    with pytest.raises(hardneg.ReviewRefusedError):  # model output offered as ground truth
        hardneg.apply_reviews("run2", [{"candidate_id": fp["candidate_id"], "decision": "approved",
                                        "source": "model", "label": {"boxes": []}}], dataset="hn", version="v1")
    copied = {"boxes": [{"label": d["label"], "box": d["box"]} for d in fp["model_said"]["detections"]]}
    with pytest.raises(hardneg.ReviewRefusedError):  # identical to the model's boxes, not confirmed by eye
        hardneg.apply_reviews("run2", [{"candidate_id": fp["candidate_id"], "decision": "approved",
                                        "source": "human", "reviewer": "r1", "label": copied}],
                              dataset="hn", version="v1")
    card = hardneg.apply_reviews("run2", [
        {"candidate_id": fp["candidate_id"], "decision": "approved", "source": "human", "reviewer": "r1",
         "label": {"boxes": [], "note": "no person: reflection"}},
        {"candidate_id": cands[0]["candidate_id"], "decision": "rejected", "source": "human", "reviewer": "r1"},
    ], dataset="hn", version="v1")
    assert card["count"] == 1 and card["refused"] == {"decision:rejected": 1}
    out = root / "hard-negatives" / "datasets" / "hn" / "v1"
    assert stat.S_IMODE((out / "labels.jsonl").stat().st_mode) == 0o600
    with pytest.raises(hardneg.ReviewRefusedError):  # versions are immutable
        hardneg.apply_reviews("run2", [], dataset="hn", version="v1")


def test_cli_end_to_end(root, tmp_path):
    preds = tmp_path / "p.jsonl"
    preds.write_text("".join(json.dumps(f) + "\n" for f in _frames()))
    gt = tmp_path / "gt.jsonl"
    gt.write_text("".join(json.dumps(g) + "\n" for g in _gt().values()))
    assert hardneg.main(["mine", "--predictions", str(preds), "--gt", str(gt), "--run", "cli"]) == 0
    assert (hardneg.queue_dir("cli") / "queue.jsonl").exists()
