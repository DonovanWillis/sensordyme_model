"""dataops.splits: the split tooling cannot leak, and the holdout is fixed by its hash list."""

from __future__ import annotations

import hashlib
import itertools
import json

import pytest

from dataops import splits


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _records():
    """6 subjects x 2 videos x 30 frames at 1 fps, plus cameras shared by subject pairs, plus a re-encode."""
    recs = []
    for s in range(6):
        for v in range(2):
            for f in range(30):
                rid = f"s{s}v{v}f{f}"
                recs.append({"id": rid, "sha256": _h(rid), "subject": f"subj{s}", "video": f"s{s}v{v}",
                             "camera": f"cam{s // 2}", "scene": f"room{s}", "source": f"s{s}v{v}",
                             "timestamp": 1000.0 * s + 100 * v + f})
    # a frame without subject/video ids, adjacent in time to subj5's stream on the same source
    recs.append({"id": "orphan", "sha256": _h("orphan"), "source": "s5v1", "timestamp": 1000.0 * 5 + 100 + 30.5})
    # an exact duplicate file of a subj0 frame filed under another subject
    recs.append({"id": "dup", "sha256": _h("s0v0f3"), "subject": "subj-x"})
    # a near-duplicate (re-encode) by dhash of a subj1 frame
    recs[30 * 2 * 1 + 5]["dhash"] = "f0f0f0f0f0f0f0f0"
    recs.append({"id": "reenc", "sha256": _h("reenc"), "subject": "subj-y", "dhash": "f0f0f0f0f0f0f0f1"})
    return recs


def test_groups_link_shared_keys_adjacent_frames_and_duplicates():
    recs = _records()
    g = splits.groups(recs)
    assert g["s0v0f0"] == g["s1v1f29"]  # share camera cam0
    assert g["s0v0f0"] != g["s2v0f0"]
    assert g["orphan"] == g["s5v1f29"]  # temporal adjacency on the same source
    assert g["dup"] == g["s0v0f3"]  # identical sha256
    assert g["reenc"] == g["s1v0f5"]  # dhash within 4 bits


@pytest.mark.parametrize("seed", range(8))
def test_assignment_never_puts_a_group_adjacent_frame_or_duplicate_in_two_splits(seed):
    recs = _records()
    holdout = splits.select_holdout(recs, 0.3, seed=seed)
    lock = {"sha256": sorted({r["sha256"] for r in holdout})}
    lock["digest"] = hashlib.sha256("\n".join(lock["sha256"]).encode()).hexdigest()
    out = splits.assign(recs, {"train": 0.7, "val": 0.3}, seed=seed, lock=lock)
    assert splits.check(recs, out, lock=lock) == []
    by_id = {r["id"]: r for r in recs}
    for key in ("subject", "video", "camera", "scene"):
        seen: dict = {}
        for rid, split in out.items():
            value = by_id[rid].get(key)
            if value:
                seen.setdefault(value, set()).add(split)
        assert all(len(v) == 1 for v in seen.values()), key
    # no two frames of one source within 10 s straddle splits
    stream = sorted((r for r in recs if r.get("source")), key=lambda r: (r["source"], r["timestamp"]))
    for a, b in itertools.pairwise(stream):
        if a["source"] == b["source"] and b["timestamp"] - a["timestamp"] <= 10:
            assert out[a["id"]] == out[b["id"]]
    assert out["dup"] == out["s0v0f3"] and out["reenc"] == out["s1v0f5"]


def test_check_catches_a_hand_made_leak():
    recs = _records()
    out = splits.assign(recs, {"train": 0.5, "val": 0.5}, seed=1)
    victim = next(r["id"] for r in recs if r.get("video") == "s3v0")
    out[victim] = "val" if out[victim] == "train" else "train"
    assert any("leakage" in p for p in splits.check(recs, out))


def test_holdout_is_fixed_by_hash_list_and_survives_new_data(tmp_path):
    recs = _records()
    members = splits.select_holdout(recs, 0.25, seed=3)
    lock = splits.freeze_holdout("toy", members, seed=3, fraction=0.25, out_dir=tmp_path)
    loaded = splits.load_lock(tmp_path / "toy.json")
    assert loaded["digest"] == lock["digest"]
    first = splits.assign(recs, {"train": 0.8, "val": 0.2}, seed=0, lock=loaded)
    # new data arrives, and a different seed is used for train/val: the holdout does not move
    more = recs + [{"id": f"new{i}", "sha256": _h(f"new{i}"), "subject": f"new{i}"} for i in range(50)]
    second = splits.assign(more, {"train": 0.8, "val": 0.2}, seed=99, lock=loaded)
    assert {k for k, v in first.items() if v == "holdout"} == {k for k, v in second.items() if v == "holdout"}
    assert splits.check(more, second, lock=loaded) == []
    # moving one holdout member to train is reported
    member = next(k for k, v in second.items() if v == "holdout")
    second[member] = "train"
    assert any("holdout member" in p or "leakage" in p for p in splits.check(more, second, lock=loaded))
    # a different membership under the same name is refused; an edited lock is detected
    with pytest.raises(splits.LeakageError):
        splits.freeze_holdout("toy", members[:-1], seed=3, fraction=0.25, out_dir=tmp_path)
    raw = json.loads((tmp_path / "toy.json").read_text())
    raw["sha256"] = raw["sha256"][1:]
    (tmp_path / "toy.json").write_text(json.dumps(raw))
    with pytest.raises(splits.LeakageError):
        splits.load_lock(tmp_path / "toy.json")


def test_removed_holdout_file_is_reported():
    recs = _records()
    members = splits.select_holdout(recs, 0.2, seed=0)
    lock = {"sha256": sorted({m["sha256"] for m in members})}
    gone = {members[0]["id"]}
    kept = [r for r in recs if r["id"] not in gone]
    out = splits.assign(kept, {"train": 0.8, "val": 0.2}, lock=lock)
    assert any("absent" in p for p in splits.check(kept, out, lock=lock))
