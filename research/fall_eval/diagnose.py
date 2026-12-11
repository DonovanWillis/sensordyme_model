"""Why a video was missed / alarmed: signals around the labelled onset, from the cached landmarks.

    python -m research.fall_eval.diagnose --split tune

Only for the TUNE split when designing a change (held-out subjects are scored, never inspected).
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Optional

import numpy as np

from research.fall_eval import run as fe_run
from research.fall_eval.replay_fall import unpack

TORSO = [11, 12, 23, 24]


def torso_series(poses: list[Optional[np.ndarray]], aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """(torso centre y [N] normalised, torso length [N] in frame heights), NaN where unmeasurable."""
    ys, lens = [], []
    for p in poses:
        if p is None:
            ys.append(np.nan)
            lens.append(np.nan)
            continue
        vis = [i for i in TORSO if p[i, 3] >= 0.5]
        ys.append(float(np.mean([p[i, 1] for i in vis])) if len(vis) >= 2 else np.nan)
        sh = [i for i in (11, 12) if p[i, 3] >= 0.5]
        hp = [i for i in (23, 24) if p[i, 3] >= 0.5]
        if sh and hp:
            sx, sy = np.mean([p[i, 0] for i in sh]), np.mean([p[i, 1] for i in sh])
            hx, hy = np.mean([p[i, 0] for i in hp]), np.mean([p[i, 1] for i in hp])
            lens.append(math.hypot((hx - sx) * aspect, hy - sy))
        else:
            lens.append(np.nan)
    return np.array(ys), np.array(lens)


def video_signals(rec: dict) -> dict:
    from research.fall_eval.run import _safe_id, work_dir

    z = np.load(work_dir() / "pose" / f"{_safe_id(rec['id'])}.npz")
    live = json.loads((work_dir() / "live" / f"{_safe_id(rec['id'])}.json").read_text())
    fps = float(z["fps"])
    w, h = (int(v) for v in z["size"])
    ys, lens = torso_series(unpack(z["present"], z["landmarks"]), w / h)
    v = np.diff(ys) * fps  # frame heights / s, + = downward
    onset = rec.get("onset_s")
    i0 = round(onset * fps) if onset is not None else None
    lo, hi = (max(0, i0 - int(1.5 * fps)), min(len(v), i0 + int(2.0 * fps))) if i0 is not None else (0, len(v))
    win = v[lo:hi]
    post = live["posture"][i0:] if i0 is not None else live["posture"]
    pre_len = np.nanmedian(lens[:i0]) if i0 else np.nanmedian(lens)
    drop = float(np.nanmax(win)) if np.isfinite(win).any() else None
    return {
        "id": rec["id"], "kind": rec["kind"], "type": rec.get("fall_type") or rec.get("adl_type"),
        "falls": [e["t"] for e in live["events"] if e["type"] == "fall"],
        "onset": onset, "max_drop_fh_s": round(drop, 2) if drop is not None else None,
        "torso_len_fh": round(float(pre_len), 3) if np.isfinite(pre_len) else None,
        "max_drop_torso_s": round(drop / pre_len, 2) if drop is not None and np.isfinite(pre_len) and pre_len else None,
        "y_drop_total": round(float(np.nanmax(ys[i0:]) - np.nanmin(ys[max(0, i0 - int(fps)):i0 + 1])), 3)
        if i0 is not None and np.isfinite(ys[i0:]).any() and np.isfinite(ys[max(0, i0 - int(fps)):i0 + 1]).any() else None,
        "lying_frac_after": round(sum(p == "lying_down" for p in post) / len(post), 2) if post else None,
        "pose_frac_after": round(sum(live["person"][i0:] if i0 is not None else live["person"])
                                 / max(1, len(post)), 2),
        "post_onset_s": round(live["duration_s"] - onset, 2) if onset is not None else None,
        "posture_run": "".join(p[0] for p in live["posture"][::2]),
    }


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("tune",), default="tune")
    p.add_argument("--kind", choices=("fall", "adl", "all"), default="all")
    args = p.parse_args(argv)
    recs = [r for r in fe_run.load_records() if r.get("video")]
    split = fe_run.split_of(recs)
    for r in recs:
        if split[r["id"]] != args.split or (args.kind != "all" and r["kind"] != args.kind):
            continue
        print(json.dumps(video_signals(r)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
