"""Fall evaluation on CAUCAFall v5 + GMDCSA-24 v2.0: labels, subject split, replay, scores.

    python -m research.fall_eval.run labels                 # per-video GT from the datasets' own labels
    python -m research.fall_eval.run split                  # subject-level holdout, frozen lock
    python -m research.fall_eval.run live   [--workers 4]   # production module + MediaPipe on every frame
    python -m research.fall_eval.run verify-cache           # cached replay == live (baseline)
    python -m research.fall_eval.run score --variant baseline --split holdout

Everything bulky (landmark caches, per-video replays) stays under the data root
(``evaluation/fall_eval/``); ``research/fall_eval/results/`` gets small JSON
summaries that carry no path, image or face.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from dataops import paths
from research.fall_eval import labels as lb
from research.fall_eval import metrics as mt

REPO = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results")
HOLDOUT_NAME = "fall-eval-caucafall-gmdcsa24-v1"
HOLDOUT_FRACTION = {"caucafall": 0.4, "gmdcsa24": 0.5}
SPLIT_SEED = 0


def work_dir() -> Path:
    return paths.sub("evaluation", "fall_eval")


def records_path() -> Path:
    return paths.sub("processed", "fall_eval", "v1", "videos.jsonl")


def load_records() -> list[dict]:
    return [json.loads(x) for x in records_path().read_text().splitlines() if x.strip()]


def module_config(overrides: Optional[dict] = None) -> dict:
    cfg = yaml.safe_load((REPO / "config.yaml").read_text())
    return {**cfg["modules"]["fall_detection"], **(overrides or {})}


def _safe_id(rid: str) -> str:
    return rid.replace("/", "__")


# ------------------------------------------------------------------ labels
def cmd_labels(_args) -> int:
    root = paths.data_root()
    cauca = paths.raw("caucafall", "v5") / "extracted"
    cauca_root = next((p.parent for p in cauca.rglob("Subject.1") if p.is_dir()), None)
    gm = paths.raw("gmdcsa24", "v2.0") / "extracted"
    gm_root = next((p.parent for p in gm.rglob("Subject 1") if p.is_dir()), None)
    from research.fall_eval.acquire import GMDCSA_LABEL_COMMIT

    gm_labels = paths.raw("gmdcsa24", f"labels-{GMDCSA_LABEL_COMMIT[:10]}")
    recs: list[dict] = []
    if cauca_root:
        details = next(cauca.rglob("Dataset details.xlsx"), None)
        light = lb.read_cauca_details(details) if details else {}
        recs += lb.cauca_records(cauca_root, root, lb.video_frame_count, light)
    if gm_root:
        recs += lb.gmdcsa_records(gm_root, gm_labels, root, lb.video_frame_count)
    gm_vids = {r["video"] for r in recs if r["dataset"] == "gmdcsa24"}
    if gm_root:
        on_disk = {paths.relative(p) for p in gm_root.rglob("*.mp4")}
        for missing in sorted(on_disk - gm_vids):
            print("UNLABELLED VIDEO (skipped):", missing)
    from dataops.download import hash_file

    for r in recs:
        if r.get("video"):
            r["sha256"] = hash_file(root / r["video"])
    out = records_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    RESULTS.mkdir(exist_ok=True)
    public = [{k: v for k, v in r.items() if k not in ("frame_labels", "video", "classes")} for r in recs]
    (RESULTS / "videos.json").write_text(json.dumps(public, indent=0, sort_keys=True) + "\n")
    probs = [r for r in recs if r.get("label_problem") or not r.get("video")]
    print(f"{len(recs)} videos ({sum(r['kind'] == 'fall' for r in recs)} falls); "
          f"{len({r['subject'] for r in recs})} subjects; {len(probs)} with label notes")
    for r in probs:
        print("  NOTE", r["id"], r.get("label_problem"), r.get("frame_alignment"), r.get("onset_s"), r.get("video"))
    return 0


# ------------------------------------------------------------------ split
def subject_split(recs: list[dict]) -> dict[str, str]:
    """video id -> 'tune' | 'holdout', chosen by SUBJECT within each dataset (dataops.splits)."""
    from dataops import splits

    out = {}
    for ds, frac in HOLDOUT_FRACTION.items():
        rows = [{"id": r["id"], "subject": r["subject"], "sha256": r["sha256"]} for r in recs if r["dataset"] == ds]
        if not rows:
            continue
        chosen = {m["id"] for m in splits.select_holdout(rows, frac, SPLIT_SEED, group_keys=("subject",))}
        out.update({r["id"]: ("holdout" if r["id"] in chosen else "tune") for r in rows})
    return out


def cmd_split(_args) -> int:
    from dataops import splits

    recs = [r for r in load_records() if r.get("video")]
    assign = subject_split(recs)
    rows = [{"id": r["id"], "subject": r["subject"], "sha256": r["sha256"]} for r in recs]
    members = [r for r in rows if assign[r["id"]] == "holdout"]
    lock = splits.freeze_holdout(HOLDOUT_NAME, members, seed=SPLIT_SEED, fraction=0.45,
                                 data_copy=paths.sub("testing"))
    check = splits.check(rows, {k: ("holdout" if v == "holdout" else "train") for k, v in assign.items()},
                         lock=lock, group_keys=("subject",), near_dup_bits=-1)
    summary = {"lock": f"dataops/holdouts/{HOLDOUT_NAME}.json", "digest": lock["digest"],
               "holdout_subjects": sorted({r["subject"] for r in recs if assign[r["id"]] == "holdout"}),
               "tune_subjects": sorted({r["subject"] for r in recs if assign[r["id"]] == "tune"}),
               "videos": {s: sum(1 for v in assign.values() if v == s) for s in ("tune", "holdout")},
               "leak_check": check or "OK"}
    (RESULTS / "split.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 1 if check else 0


def split_of(recs: list[dict]) -> dict[str, str]:
    from dataops import splits

    lock = splits.load_lock(splits.HOLDOUT_DIR / f"{HOLDOUT_NAME}.json")
    frozen = set(lock["sha256"])
    return {r["id"]: ("holdout" if r["sha256"] in frozen else "tune") for r in recs}


# ------------------------------------------------------------------ live replay
def _live_one(rec: dict) -> dict:
    os.environ.setdefault("GLOG_minloglevel", "2")
    from modules.fall_detection import FallDetectionModule
    from research.fall_eval import replay_fall as rf

    cfg = module_config()
    out = rf.replay_live(lambda: FallDetectionModule(dict(cfg)), str(paths.data_root() / rec["video"]))
    d = work_dir()
    present, arr = rf.pack(out.poses)
    np.savez_compressed(d / "pose" / f"{_safe_id(rec['id'])}.npz", present=present, landmarks=arr,
                        fps=out.fps, size=np.array(out.frame_size))
    row = {"id": rec["id"], "events": out.events, "fps": out.fps, "frames": len(out.times),
           "duration_s": out.duration_s, "frame_size": list(out.frame_size), "person": out.person,
           "posture": out.posture, "pending": out.pending, "active": out.active,
           "host_ms_p50": float(np.median(out.process_ms)) if out.process_ms else None}
    (d / "live" / f"{_safe_id(rec['id'])}.json").write_text(json.dumps(row))
    return {"id": rec["id"], "falls": sum(e["type"] == "fall" for e in out.events), "frames": len(out.times)}


def cmd_live(args) -> int:
    recs = [r for r in load_records() if r.get("video")]
    if args.only:
        recs = [r for r in recs if args.only in r["id"]]
    d = work_dir()
    (d / "pose").mkdir(parents=True, exist_ok=True)
    (d / "live").mkdir(parents=True, exist_ok=True)
    todo = [r for r in recs if args.force or not (d / "live" / f"{_safe_id(r['id'])}.json").exists()]
    print(f"{len(todo)} of {len(recs)} videos to replay", flush=True)
    with cf.ProcessPoolExecutor(max_workers=min(4, args.workers)) as pool:
        for i, res in enumerate(pool.map(_live_one, todo, chunksize=1), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} {res}", flush=True)
    return 0


# ------------------------------------------------------------------ cached replay + scoring
def cached_replay(rec: dict, variant: str, fps_override: Optional[float] = None) -> dict:
    from research.fall_eval import candidates
    from research.fall_eval import replay_fall as rf

    z = np.load(work_dir() / "pose" / f"{_safe_id(rec['id'])}.npz")
    poses = rf.unpack(z["present"], z["landmarks"])
    factory = candidates.factory(variant, module_config())
    fps = fps_override or float(z["fps"])
    out = rf.replay_cached(factory, poses, fps, tuple(int(v) for v in z["size"]))
    return {"id": rec["id"], "events": out.events, "duration_s": out.duration_s, "person": out.person,
            "posture": out.posture, "active": out.active, "fps": fps, "container_fps": float(z["fps"])}


def _cached_job(job: tuple) -> dict:
    return cached_replay(*job)


def evaluate(recs: list[dict], variant: str, workers: int = 4,
             cauca_fps: Optional[float] = None) -> tuple[list[dict], list[dict]]:
    """``cauca_fps`` re-times CAUCAFall clips (the AVI header says 20 fps, the dataset text 23)."""
    cfg = module_config()
    stillness = float(cfg["stillness_duration_s"])
    rows, image = [], []
    jobs = [(r, variant, cauca_fps if r["dataset"] == "caucafall" else None) for r in recs]
    with cf.ProcessPoolExecutor(max_workers=min(4, workers)) as pool:
        outs = list(pool.map(_cached_job, jobs, chunksize=4))
    by_id = {r["id"]: r for r in recs}
    for o in outs:
        rec = by_id[o["id"]]
        if o["fps"] != o["container_fps"] and rec.get("onset_s") is not None:
            rec = {**rec, "onset_s": round(rec["onset_s"] * o["container_fps"] / o["fps"], 3)}
        falls = [e["t"] for e in o["events"] if e["type"] == "fall"]
        row = mt.score_video(rec, falls, o["duration_s"], stillness_s=stillness)
        row["confidences"] = [e["confidence"] for e in o["events"] if e["type"] == "fall"]
        row["pose_rate"] = round(sum(o["person"]) / len(o["person"]), 3) if o["person"] else None
        row["lighting"] = rec.get("lighting")
        rows.append(row)
        if rec.get("frame_labels"):
            image.append(mt.image_level(rec["frame_labels"], o["posture"], o["active"], o["person"]))
    return rows, image


def report(rows: list[dict], image: list[dict]) -> dict:
    by_ds = {}
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds]
        by_ds[ds] = mt.summarise(sub)
    pose = {}
    for key in sorted({(r["dataset"], r["kind"]) for r in rows}):
        sub = [r["pose_rate"] for r in rows if (r["dataset"], r["kind"]) == key and r["pose_rate"] is not None]
        pose[f"{key[0]}:{key[1]}"] = round(sum(sub) / len(sub), 3) if sub else None
    for light in sorted({r["lighting"] for r in rows if r["lighting"]}):
        sub = [r["pose_rate"] for r in rows if r["lighting"] == light and r["pose_rate"] is not None]
        pose[f"lighting:{light}"] = round(sum(sub) / len(sub), 3) if sub else None
    per_light = {}
    for light in sorted({f"{r['dataset']}:{r['lighting']}" for r in rows if r["lighting"]}):
        sub = [r for r in rows if f"{r['dataset']}:{r['lighting']}" == light]
        fl = [r for r in sub if r["kind"] == "fall" and r.get("detected") is not None]
        per_light[light] = {"fall_videos": len(fl), "detected": sum(1 for r in fl if r["detected"]),
                            "adl_videos": sum(1 for r in sub if r["kind"] == "adl"),
                            "adl_false_alarms": sum(r["false_alarms"] for r in sub if r["kind"] == "adl"),
                            "pose_rate_mean": round(sum(r["pose_rate"] or 0 for r in sub) / len(sub), 3)}
    conf = [c for r in rows for c in r.get("confidences", [])]
    return {"pooled": mt.summarise(rows), "per_dataset": by_ds, "confusion": mt.confusion(rows),
            "pose_detection_rate_mean_per_video": pose, "per_lighting": per_light,
            "image_level_caucafall": mt.image_summary(image) if image else None,
            "fall_event_confidence": {"n": len(conf), "min": min(conf) if conf else None,
                                      "max": max(conf) if conf else None,
                                      "below_priority_0.55": sum(1 for c in conf if c < 0.55)}}


def cmd_score(args) -> int:
    recs = [r for r in load_records() if r.get("video")]
    split = split_of(recs)
    if args.split != "all":
        recs = [r for r in recs if split[r["id"]] == args.split]
    rows, image = evaluate(recs, args.variant, args.workers, args.cauca_fps)
    tag = f"{args.variant}-{args.split}" + (f"-caucafps{args.cauca_fps:g}" if args.cauca_fps else "")
    rep = {"variant": args.variant, "split": args.split, "caucafall_fps": args.cauca_fps or "container (20)",
           **report(rows, image)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"score-{tag}.json").write_text(json.dumps(rep, indent=1) + "\n")
    (RESULTS / f"videos-{tag}.json").write_text(
        json.dumps(sorted(rows, key=lambda r: r["id"]), indent=0) + "\n")
    p = rep["pooled"]
    print(f"{args.variant}/{args.split}: sens {p['detected']}/{p['fall_videos']}={p['sensitivity']} "
          f"ADL FA {p['adl_false_alarms']} in {p['adl_hours']:.3f} h = {p['adl_fp_per_hour']}/h; "
          f"pre-onset FA {p['pre_onset_false_alarms']}; latency p50 {p['latency_s']['p50']}")
    return 0


def cmd_verify(args) -> int:
    recs = [r for r in load_records() if r.get("video")]
    bad = 0
    with cf.ProcessPoolExecutor(max_workers=min(4, args.workers)) as pool:
        outs = list(pool.map(_cached_job, [(r, "baseline") for r in recs], chunksize=4))
    for o in outs:
        live = json.loads((work_dir() / "live" / f"{_safe_id(o['id'])}.json").read_text())
        a = [(e["t"], e["type"], e["confidence"]) for e in live["events"]]
        b = [(e["t"], e["type"], e["confidence"]) for e in o["events"]]
        if a != b or live["posture"] != o["posture"]:
            bad += 1
            print("MISMATCH", o["id"], a[:4], b[:4])
    print(f"cache verify: {len(outs) - bad}/{len(outs)} identical")
    return 1 if bad else 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="CAUCAFall/GMDCSA-24 fall evaluation")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("labels")
    sub.add_parser("split")
    lv = sub.add_parser("live")
    lv.add_argument("--workers", type=int, default=4)
    lv.add_argument("--only")
    lv.add_argument("--force", action="store_true")
    vf = sub.add_parser("verify-cache")
    vf.add_argument("--workers", type=int, default=4)
    sc = sub.add_parser("score")
    sc.add_argument("--variant", default="baseline")
    sc.add_argument("--split", choices=("tune", "holdout", "all"), default="all")
    sc.add_argument("--workers", type=int, default=4)
    sc.add_argument("--cauca-fps", type=float, help="re-time CAUCAFall clips (sensitivity check; header says 20)")
    args = p.parse_args(argv)
    return {"labels": cmd_labels, "split": cmd_split, "live": cmd_live, "verify-cache": cmd_verify,
            "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
