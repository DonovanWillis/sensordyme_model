"""Compare two landmark dumps (dump_landmarks.py) from different mediapipe versions.

Reports, over the images both versions saw:
  * detection agreement per model (both found / only A / only B / neither);
  * landmark error in pixels (x, y scaled to the image size given), mean / p95 / max;
  * eye aspect ratio (EAR, the drowsiness signal) delta, mean / p95 / max;
  * hand count agreement.
Exits non-zero when the gate fails (thresholds below), so it can be a check.

    python research/mediapipe_parity/compare_landmarks.py a.json b.json [--width 640 --height 480]
"""

from __future__ import annotations

import argparse
import json
import math
import sys

# Gate. Detection must agree almost always; when both detect, landmarks must
# sit within a few pixels; EAR (thresholded around ~0.2 by the driver module)
# must move by well under the margin between open and closed eyes.
MIN_DETECTION_AGREEMENT = 0.97
MAX_FACE_P95_PX = 3.0
MAX_POSE_P95_PX = 6.0
MAX_EAR_P95 = 0.02

# MediaPipe FaceMesh eye contour indices (p1..p6) per eye.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


def _ear(face, eye, w, h) -> float:
    p = [(face[i][0] * w, face[i][1] * h) for i in eye]
    d = math.dist
    horizontal = d(p[0], p[3])
    return (d(p[1], p[5]) + d(p[2], p[4])) / (2 * horizontal) if horizontal else 0.0


def _pct(values, q) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--width", type=float, default=640)
    ap.add_argument("--height", type=float, default=480)
    args = ap.parse_args()
    from pathlib import Path

    run_a = json.loads(Path(args.a).read_text())
    run_b = json.loads(Path(args.b).read_text())
    w, h = args.width, args.height
    common = sorted(set(run_a["results"]) & set(run_b["results"]))
    print(f"A = mediapipe {run_a['mediapipe']}, B = mediapipe {run_b['mediapipe']}, {len(common)} images")

    ok = True
    for model, limit in (("face", MAX_FACE_P95_PX), ("pose", MAX_POSE_P95_PX)):
        both = only_a = only_b = neither = 0
        errors: list[float] = []
        for k in common:
            a, b = run_a["results"][k][model], run_b["results"][k][model]
            if a and b:
                both += 1
                errors += [math.hypot((pa[0] - pb[0]) * w, (pa[1] - pb[1]) * h) for pa, pb in zip(a, b, strict=True)]
            elif a:
                only_a += 1
            elif b:
                only_b += 1
            else:
                neither += 1
        agreement = (both + neither) / len(common) if common else 0.0
        p95 = _pct(errors, 0.95)
        mean = sum(errors) / len(errors) if errors else 0.0
        print(f"{model:5s} both={both} onlyA={only_a} onlyB={only_b} neither={neither} "
              f"agreement={agreement:.3f}  px mean={mean:.2f} p95={p95:.2f} max={max(errors, default=0):.2f}")
        ok &= agreement >= MIN_DETECTION_AGREEMENT and p95 <= limit

    ear_deltas = []
    for k in common:
        a, b = run_a["results"][k]["face"], run_b["results"][k]["face"]
        if a and b:
            for eye in (LEFT_EYE, RIGHT_EYE):
                ear_deltas.append(abs(_ear(a, eye, w, h) - _ear(b, eye, w, h)))
    ear_p95 = _pct(ear_deltas, 0.95)
    print(f"EAR   delta mean={sum(ear_deltas) / max(1, len(ear_deltas)):.4f} p95={ear_p95:.4f} "
          f"max={max(ear_deltas, default=0):.4f}  (n={len(ear_deltas)})")
    ok &= ear_p95 <= MAX_EAR_P95

    hands_agree = sum(run_a["results"][k]["hands"] == run_b["results"][k]["hands"] for k in common) / max(1, len(common))
    print(f"hands count agreement={hands_agree:.3f}")
    ok &= hands_agree >= MIN_DETECTION_AGREEMENT

    print("PARITY GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
