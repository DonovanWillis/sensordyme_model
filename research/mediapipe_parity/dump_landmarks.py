"""Dump FaceMesh / Pose / Hands landmarks for a fixed image sample, for one mediapipe version.

Run once per mediapipe install, then compare the two JSON files with
compare_landmarks.py. This is the parity gate for moving the device off the
removed mediapipe==0.10.14 pin: a version bump is accepted only if the
landmarks the modules actually consume agree.

Each image is processed independently with static_image_mode=True, so the
comparison measures the models, not frame-to-frame tracking state.
Same settings as the device modules (modules/driver_attention.py,
fall_detection.py): refine_landmarks=True, confidence 0.5.

    python research/mediapipe_parity/dump_landmarks.py --images DIR --n 300 --out out.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import mediapipe as mp


def _points(landmarks) -> list[list[float]]:
    return [[p.x, p.y, p.z] for p in landmarks.landmark]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    files = sorted(p for p in args.images.rglob("*.jpg"))
    random.Random(args.seed).shuffle(files)  # noqa: S311 - a reproducible sample, not security
    files = files[: args.n]

    face = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                                           min_detection_confidence=0.5)
    pose = mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)

    results = {}
    for path in files:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        f = face.process(rgb)
        p = pose.process(rgb)
        h = hands.process(rgb)
        results[str(path.relative_to(args.images))] = {
            "face": _points(f.multi_face_landmarks[0]) if f.multi_face_landmarks else None,
            "pose": _points(p.pose_landmarks) if p.pose_landmarks else None,
            "pose_visibility": [lm.visibility for lm in p.pose_landmarks.landmark] if p.pose_landmarks else None,
            "hands": len(h.multi_hand_landmarks) if h.multi_hand_landmarks else 0,
        }
    args.out.write_text(json.dumps({"mediapipe": mp.__version__, "seed": args.seed, "results": results}))
    print(f"mediapipe {mp.__version__}: {len(results)} images -> {args.out}")


if __name__ == "__main__":
    main()
