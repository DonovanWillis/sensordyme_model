"""Hard-negative mining: turn device mistakes into a human review queue, then a new dataset version.

Input schema (one JSON object per frame, JSONL) -- the fields the device already
records (core/dataset.py ``Sample``, core/detections.py ``Detection``,
core/events.py ``Event``, core/local_events.py journal rows):

    {"frame_id": "...", "session": "<12-hex capture session>", "timestamp": 1765400000.0,
     "device_id": "<raw hardware id: hashed on ingest, never stored>",
     "model_version": "damo-yolo-t@<sha>", "module": "fall_detection",
     "image": "<path relative to --image-root, optional>", "width": 640, "height": 480,
     "detections": [{"label": "person", "confidence": 0.81, "box": [x1, y1, x2, y2], "track_id": 3}],
     "events": [{"type": "fall", "event_id": "<32 hex>", "confidence": 0.7, "rule_id": ""}],
     "luma": {"mean": 31.0, "std": 12.0}}                       # optional; else computed from the image

Optional ground truth (JSONL, by frame_id): ``{"frame_id", "boxes": [{"label", "box", "track_id"}],
"events": [{"type"}]}``. Optional outcome labels (JSONL, by event_id, from the app's
review: ``core.dataset.REVIEW_LABELS``): ``{"event_id", "event_type", "review": "false_positive"|"missed"|...}``.
A "missed" review has no device event, so it carries ``frame_id`` (or ``timestamp`` + ``session``).

Categories: fp_person, fp_fall, missed_fall, wrong_class, duplicate_detection,
id_switch, false_security_alert, low_confidence, poor_lighting, occlusion
(+ missed_detection when ground truth is given).

Rules enforced here, not remembered:
  * Nothing is copied: candidates reference the frame by relative path and frame
    ids (plus a +-``window`` of neighbouring frame ids for temporal context).
  * The device id is replaced by an HMAC-SHA256 with a per-machine salt kept in
    ``hard-negatives/.salt`` (0600). Only allow-listed fields survive ingest.
  * Everything written under ``hard-negatives/`` is mode 0600 in 0700 directories.
  * The model's output is attached as ``model_said`` for the reviewer and is NEVER
    a label. ``apply_reviews`` accepts only decisions with ``source == "human"``
    and a reviewer, refuses a label copied from ``model_said`` without an explicit
    human confirmation, and writes a NEW immutable version (never edits one).

    python -m dataops.hardneg mine --predictions p.jsonl [--gt gt.jsonl] [--outcomes o.jsonl] \
        [--image-root DIR] --run RUN_NAME
    python -m dataops.hardneg apply --queue RUN_NAME --decisions d.jsonl --dataset hn-home --version v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import itertools
import json
import os
import secrets
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

from dataops import paths

SECURITY_EVENTS = {"zone_intrusion", "intrusion", "intruder", "restricted_area", "loitering", "occupancy_change",
                   "person_in_zone", "zone_dwell", "security"}
FALL_EVENTS = {"fall", "fall_detected", "fall_suspected"}
FRAME_FIELDS = ("frame_id", "session", "timestamp", "model_version", "module", "image", "width", "height",
                "detections", "events", "luma")
DET_FIELDS = ("label", "confidence", "box", "track_id")
CATEGORIES = ("fp_person", "fp_fall", "missed_fall", "wrong_class", "duplicate_detection", "id_switch",
              "false_security_alert", "low_confidence", "poor_lighting", "occlusion", "missed_detection")


# -- privacy -----------------------------------------------------------------------------------

def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def _write_private(path: Path, text: str) -> None:
    _private_dir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    path.chmod(0o600)


def _salt(root: Path) -> bytes:
    path = root / ".salt"
    if not path.exists():
        _write_private(path, secrets.token_hex(32))
    return bytes.fromhex(path.read_text().strip())


def hash_device(device_id: str, salt: bytes) -> str:
    return "dev_" + hmac.new(salt, str(device_id).encode(), hashlib.sha256).hexdigest()[:16]


def sanitize(frame: dict, salt: bytes) -> dict:
    """Allow-listed fields only; device id hashed; detections reduced to label/conf/box/track."""
    out = {k: frame[k] for k in FRAME_FIELDS if k in frame}
    out["device"] = hash_device(frame.get("device_id", "unknown"), salt)
    out["detections"] = [{k: d[k] for k in DET_FIELDS if k in d} for d in frame.get("detections", [])]
    out["events"] = [{k: e[k] for k in ("type", "event_id", "confidence", "rule_id") if k in e}
                     for e in frame.get("events", [])]
    image = out.get("image")
    if image and (Path(image).is_absolute() or ".." in Path(image).parts):
        raise ValueError(f"frame {out.get('frame_id')}: image path must be relative to the image root")
    return out


# -- geometry -----------------------------------------------------------------------------------

def iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def luma_stats(image_path: Path) -> Optional[dict]:
    try:
        import cv2
    except ImportError:
        return None
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return {"mean": float(img.mean()), "std": float(img.std())}


# -- mining -------------------------------------------------------------------------------------

def _ts(frame: dict) -> float:
    t = frame.get("timestamp", 0)
    if isinstance(t, str):
        return dt.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()
    return float(t)


def mine(frames: list[dict], *, gt: Optional[dict[str, dict]] = None, outcomes: Optional[list[dict]] = None,
         image_root: Optional[Path] = None, window: int = 8, iou_match: float = 0.5, dup_iou: float = 0.7,
         low_conf: tuple[float, float] = (0.25, 0.5), dark: float = 40.0, bright: float = 220.0,
         flat: float = 15.0, border_px: float = 2.0, overlap: float = 0.3, fall_window_s: float = 10.0) -> list[dict]:
    """Candidates for human review (no labels are produced here)."""
    gt = gt or {}
    by_session: dict[str, list[dict]] = defaultdict(list)
    for f in frames:
        by_session[str(f.get("session", ""))].append(f)
    for rows in by_session.values():
        rows.sort(key=_ts)
    position = {}
    for rows in by_session.values():
        for i, f in enumerate(rows):
            position[f["frame_id"]] = (rows, i)
    by_frame = {f["frame_id"]: f for f in frames}
    out: list[dict] = []

    def add(category: str, frame: dict, evidence: dict, event_id: Optional[str] = None) -> None:
        rows, i = position[frame["frame_id"]]
        context = [r["frame_id"] for r in rows[max(0, i - window): i + window + 1]]
        key = f"{category}|{frame['frame_id']}|{json.dumps(evidence, sort_keys=True)}"
        out.append({
            "candidate_id": hashlib.sha256(key.encode()).hexdigest()[:16], "category": category,
            "frame_id": frame["frame_id"], "event_id": event_id, "device": frame["device"],
            "model_version": frame.get("model_version", ""), "module": frame.get("module", ""),
            "width": frame.get("width"), "height": frame.get("height"),
            "timestamp": frame.get("timestamp"), "session": frame.get("session", ""),
            "image": frame.get("image"), "context_frames": context, "evidence": evidence,
            "model_said": {"detections": frame.get("detections", []), "events": frame.get("events", [])},
            "status": "pending_review", "label": None,
        })

    for f in frames:
        dets = [d for d in f.get("detections", []) if d.get("box")]
        w, h = f.get("width"), f.get("height")
        # duplicates (no GT needed)
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                if dets[i]["label"] == dets[j]["label"] and iou(dets[i]["box"], dets[j]["box"]) >= dup_iou:
                    add("duplicate_detection", f, {"boxes": [dets[i]["box"], dets[j]["box"]],
                                                   "label": dets[i]["label"]})
        # low confidence band
        for d in dets:
            if low_conf[0] <= d.get("confidence", 1.0) < low_conf[1]:
                add("low_confidence", f, {"label": d["label"], "confidence": d["confidence"], "box": d["box"]})
        # occlusion: truncated at the border, or person boxes overlapping each other
        persons = [d for d in dets if d["label"] == "person"]
        for d in persons:
            x1, y1, x2, y2 = d["box"]
            truncated = w and h and (x1 <= border_px or y1 <= border_px or x2 >= w - border_px
                                     or y2 >= h - border_px)
            overlapping = any(o is not d and iou(o["box"], d["box"]) >= overlap for o in persons)
            if truncated or overlapping:
                add("occlusion", f, {"box": d["box"], "truncated": bool(truncated), "overlapping": overlapping})
        # lighting
        luma = f.get("luma")
        if luma is None and image_root and f.get("image"):
            luma = luma_stats(image_root / f["image"])
        if luma and (luma["mean"] < dark or luma["mean"] > bright or luma["std"] < flat):
            add("poor_lighting", f, {"luma": {k: round(v, 1) for k, v in luma.items()}})
        # against ground truth
        truth = gt.get(f["frame_id"])
        if truth is not None:
            gboxes = truth.get("boxes", [])
            used = set()
            for d in dets:
                same = [(iou(d["box"], g["box"]), k) for k, g in enumerate(gboxes) if g["label"] == d["label"]]
                best = max(same, default=(0.0, -1))
                if best[0] >= iou_match:
                    used.add(best[1])
                    continue
                other = max(((iou(d["box"], g["box"]), g["label"]) for g in gboxes if g["label"] != d["label"]),
                            default=(0.0, None))
                if other[0] >= iou_match:
                    add("wrong_class", f, {"predicted": d["label"], "truth": other[1], "box": d["box"]})
                elif d["label"] == "person":
                    add("fp_person", f, {"box": d["box"], "confidence": d.get("confidence")})
            for k, g in enumerate(gboxes):
                if k not in used and not any(iou(d["box"], g["box"]) >= iou_match for d in dets):
                    add("missed_detection", f, {"truth": g["label"], "box": g["box"]})
            fell = any(e.get("type") in FALL_EVENTS for e in truth.get("events", []))
            said_fall = [e for e in f.get("events", []) if e.get("type") in FALL_EVENTS]
            if said_fall and not fell and not _fall_near(f, gt, by_frame, position, fall_window_s):
                add("fp_fall", f, {"event": said_fall[0]}, said_fall[0].get("event_id"))
            if fell and not _said_fall_near(f, position, fall_window_s):
                add("missed_fall", f, {"truth": "fall"})

    _id_switches(by_session, gt, add, iou_match)

    for o in outcomes or []:
        review, etype = o.get("review"), o.get("event_type", "")
        frame = _frame_for_outcome(o, frames)
        if frame is None:
            continue
        if review == "false_positive" and etype in FALL_EVENTS:
            add("fp_fall", frame, {"review": review, "event_type": etype}, o.get("event_id"))
        elif review == "false_positive" and etype in SECURITY_EVENTS:
            add("false_security_alert", frame, {"review": review, "event_type": etype}, o.get("event_id"))
        elif review == "missed" and etype in FALL_EVENTS:
            add("missed_fall", frame, {"review": review}, o.get("event_id"))
    seen, unique = set(), []
    for c in out:
        if c["candidate_id"] not in seen:
            seen.add(c["candidate_id"])
            unique.append(c)
    return unique


def _said_fall_near(frame: dict, position: dict, window_s: float) -> bool:
    rows, _ = position[frame["frame_id"]]
    t = _ts(frame)
    return any(abs(_ts(r) - t) <= window_s and any(e.get("type") in FALL_EVENTS for e in r.get("events", []))
               for r in rows)


def _fall_near(frame: dict, gt: dict, by_frame: dict, position: dict, window_s: float) -> bool:
    rows, _ = position[frame["frame_id"]]
    t = _ts(frame)
    return any(abs(_ts(r) - t) <= window_s and any(e.get("type") in FALL_EVENTS
                                                   for e in gt.get(r["frame_id"], {}).get("events", []))
               for r in rows)


def _frame_for_outcome(o: dict, frames: list[dict]) -> Optional[dict]:
    if o.get("frame_id"):
        return next((f for f in frames if f["frame_id"] == o["frame_id"]), None)
    if o.get("event_id"):
        hit = next((f for f in frames if any(e.get("event_id") == o["event_id"] for e in f.get("events", []))),
                   None)
        if hit:
            return hit
    if o.get("timestamp") is not None:
        pool = [f for f in frames if str(f.get("session", "")) == str(o.get("session", ""))] or frames
        return min(pool, key=lambda f: abs(_ts(f) - float(o["timestamp"])), default=None)
    return None


def _id_switches(by_session: dict, gt: dict, add, iou_match: float) -> None:
    """GT track mapped to a different predicted track id than before (or, without GT, a track
    that vanishes while a new id appears on its last box in the next frame)."""
    for rows in by_session.values():
        last_pred_for_gt: dict = {}
        for prev, cur in itertools.pairwise(rows):
            truth = gt.get(cur["frame_id"])
            dets = [d for d in cur.get("detections", []) if d.get("box") and d.get("track_id") is not None]
            if truth is not None:
                for g in truth.get("boxes", []):
                    if g.get("track_id") is None:
                        continue
                    best = max(((iou(d["box"], g["box"]), d["track_id"]) for d in dets), default=(0.0, None))
                    if best[0] < iou_match:
                        continue
                    before = last_pred_for_gt.get(g["track_id"])
                    if before is not None and before != best[1]:
                        add("id_switch", cur, {"gt_track": g["track_id"], "from": before, "to": best[1]})
                    last_pred_for_gt[g["track_id"]] = best[1]
                continue
            prev_ids = {d["track_id"]: d["box"] for d in prev.get("detections", [])
                        if d.get("box") and d.get("track_id") is not None}
            cur_ids = {d["track_id"] for d in dets}
            for tid, box in prev_ids.items():
                if tid in cur_ids:
                    continue
                for d in dets:
                    if d["track_id"] not in prev_ids and iou(d["box"], box) >= iou_match:
                        add("id_switch", cur, {"from": tid, "to": d["track_id"], "suspected": True})


# -- queue + reviews ------------------------------------------------------------------------------

def queue_dir(run: str) -> Path:
    return paths.sub("hard-negatives", "queues", run)


def ls_rectangle(label: str, box_xyxy, width: int, height: int, score: Optional[float] = None) -> dict:
    """A Label Studio RectangleLabels result (percent coordinates) from a pixel x1,y1,x2,y2 box."""
    x1, y1, x2, y2 = box_xyxy
    out = {"from_name": "label", "to_name": "image", "type": "rectanglelabels",
           "original_width": width, "original_height": height,
           "value": {"x": 100 * x1 / width, "y": 100 * y1 / height, "width": 100 * (x2 - x1) / width,
                     "height": 100 * (y2 - y1) / height, "rotation": 0, "rectanglelabels": [label]}}
    if score is not None:
        out["score"] = score
    return out


def export_queue(candidates: list[dict], run: str) -> dict:
    """Review queue (JSONL) + Label Studio tasks with model output as *predictions* (never annotations)."""
    qdir = _private_dir(queue_dir(run))
    _private_dir(qdir.parent)
    _private_dir(qdir.parent.parent)
    _write_private(qdir / "queue.jsonl", "".join(json.dumps(c, sort_keys=True) + "\n" for c in candidates))
    tasks = []
    for c in candidates:
        if not c.get("image"):
            continue
        results = []
        w, h = c.get("width"), c.get("height")
        for d in c["model_said"]["detections"]:
            if not d.get("box") or not (w and h):
                continue
            results.append(ls_rectangle(d["label"], d["box"], w, h, score=d.get("confidence")))
        tasks.append({"data": {"image": f"/data/local-files/?d={c['image']}", "candidate_id": c["candidate_id"],
                               "category": c["category"], "context_frames": c["context_frames"]},
                      "predictions": [{"model_version": c["model_version"] or "unknown", "result": results}]})
    _write_private(qdir / "labelstudio_tasks.json", json.dumps(tasks))
    summary = {"run": run, "candidates": len(candidates), "by_category": dict(Counter(c["category"]
                                                                                     for c in candidates)),
               "labelstudio_tasks": len(tasks)}
    _write_private(qdir / "summary.json", json.dumps(summary, indent=1))
    return summary


class ReviewRefusedError(ValueError):
    pass


def apply_reviews(run: str, decisions: list[dict], *, dataset: str, version: str) -> dict:
    """Approved human labels -> a new immutable dataset version under hard-negatives/datasets/."""
    queue = {c["candidate_id"]: c for c in
             (json.loads(x) for x in (queue_dir(run) / "queue.jsonl").read_text().splitlines() if x)}
    out_dir = paths.sub("hard-negatives", "datasets", dataset, version)
    if out_dir.exists():
        raise ReviewRefusedError(f"{dataset}/{version} already exists: versions are immutable, pick a new one")
    rows, refused = [], Counter()
    for d in decisions:
        cand = queue.get(d.get("candidate_id"))
        if cand is None:
            refused["unknown_candidate"] += 1
            continue
        if d.get("decision") != "approved":
            refused[f"decision:{d.get('decision')}"] += 1
            continue
        if d.get("source") != "human" or not d.get("reviewer"):
            raise ReviewRefusedError(f"{cand['candidate_id']}: labels must come from a named human reviewer "
                                f"(source='human'); model output is never ground truth")
        label = d.get("label")
        if not label:
            raise ReviewRefusedError(f"{cand['candidate_id']}: approved without a label")
        if _same_as_model(label, cand["model_said"]) and not d.get("confirmed_model_output"):
            raise ReviewRefusedError(f"{cand['candidate_id']}: label is identical to the model's output; a reviewer "
                                f"must set confirmed_model_output=true after checking it by eye")
        rows.append({"candidate_id": cand["candidate_id"], "category": cand["category"],
                     "frame_id": cand["frame_id"], "image": cand["image"], "device": cand["device"],
                     "model_version": cand["model_version"], "event_id": cand["event_id"],
                     "context_frames": cand["context_frames"], "label": label,
                     "reviewer": d["reviewer"], "reviewed_at": d.get("reviewed_at")})
    _private_dir(out_dir)
    for parent in (out_dir.parent, out_dir.parent.parent):
        parent.chmod(0o700)
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    _write_private(out_dir / "labels.jsonl", body)
    card = {"schema": "sensordyme.hardneg-dataset/1", "dataset": dataset, "version": version, "from_queue": run,
            "count": len(rows), "labels_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "refused": dict(refused), "licence": {"class": "own_collection",
                                                  "note": "device footage: consented households only, local only"},
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    _write_private(out_dir / "dataset.json", json.dumps(card, indent=1))
    return card


def _same_as_model(label: dict, model_said: dict) -> bool:
    boxes = label.get("boxes")
    if boxes is None:
        return False
    model = sorted((d["label"], [round(v, 1) for v in d["box"]]) for d in model_said.get("detections", [])
                   if d.get("box"))
    human = sorted((b["label"], [round(v, 1) for v in b["box"]]) for b in boxes)
    return bool(human) and human == model


def _read(path: Optional[str]) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if path else []


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Hard-negative mining and review")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--predictions", required=True)
    m.add_argument("--gt")
    m.add_argument("--outcomes")
    m.add_argument("--image-root")
    m.add_argument("--run", required=True)
    m.add_argument("--window", type=int, default=8)
    a = sub.add_parser("apply")
    a.add_argument("--queue", required=True)
    a.add_argument("--decisions", required=True)
    a.add_argument("--dataset", required=True)
    a.add_argument("--version", required=True)
    args = p.parse_args(argv)
    paths.ensure_layout()
    root = _private_dir(paths.sub("hard-negatives"))
    if args.cmd == "mine":
        salt = _salt(root)
        frames = [sanitize(f, salt) for f in _read(args.predictions)]
        gt = {g["frame_id"]: g for g in _read(args.gt)}
        cands = mine(frames, gt=gt, outcomes=_read(args.outcomes),
                     image_root=Path(args.image_root) if args.image_root else None, window=args.window)
        print(json.dumps(export_queue(cands, args.run), indent=1))
    else:
        print(json.dumps(apply_reviews(args.queue, _read(args.decisions), dataset=args.dataset,
                                       version=args.version), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
