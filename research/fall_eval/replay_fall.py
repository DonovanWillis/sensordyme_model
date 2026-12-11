"""Recorded video through the PRODUCTION fall module, with MediaPipe Pose as on the device.

Two passes share one loop:

  * LIVE: every frame goes through ``FallDetectionModule.process`` unchanged
    (its own ``mp.solutions.pose.Pose(0.5, 0.5)``), on the clip's clock
    (``evaluation.replay.ReplayClock``: ``time.monotonic`` = frame index / fps).
    The landmarks MediaPipe returned for every frame are recorded on the way
    (``RecordingPose`` wraps the module's own graph; it changes nothing).
  * CACHED: the recorded landmarks are fed back through a fresh module whose
    ``_pose`` is a ``CachedPose`` (the same fake-pose seam tests/test_fall_detection.py
    uses). The module code, config, frame size and clock are identical, so a
    cached replay of the baseline must reproduce the live events exactly --
    ``python -m research.fall_eval.run verify-cache`` checks that -- and candidate
    variants can then be swept without re-running MediaPipe.

Frames are resized to height 480 keeping the source aspect ratio (the device
captures 640x480; squeezing a 9:8 or 16:9 source into 4:3 would distort the torso
angle posture.classify measures).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from evaluation.replay import ReplayClock, read_frames

LANDMARK_FIELDS = ("x", "y", "z", "visibility", "presence")
TARGET_HEIGHT = 480


class _LM:
    __slots__ = LANDMARK_FIELDS

    def __init__(self, row) -> None:
        self.x, self.y, self.z, self.visibility, self.presence = (float(v) for v in row)


class _LMList:
    def __init__(self, rows: np.ndarray) -> None:
        self.landmark = [_LM(r) for r in rows]


class _Result:
    def __init__(self, rows: Optional[np.ndarray]) -> None:
        self.pose_landmarks = None if rows is None else _LMList(rows)


def landmarks_to_array(result) -> Optional[np.ndarray]:
    if not getattr(result, "pose_landmarks", None):
        return None
    return np.array([[getattr(lm, f, 0.0) for f in LANDMARK_FIELDS] for lm in result.pose_landmarks.landmark],
                    dtype=np.float32)


class RecordingPose:
    """Wraps the module's real MediaPipe graph; records what it returned per frame."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.frames: list[Optional[np.ndarray]] = []

    def process(self, rgb):
        result = self.inner.process(rgb)
        self.frames.append(landmarks_to_array(result))
        return result

    def close(self) -> None:
        self.inner.close()


class CachedPose:
    """Returns recorded landmarks in order (ignores the image)."""

    def __init__(self, frames: list[Optional[np.ndarray]]) -> None:
        self.frames = frames
        self.i = 0

    def process(self, _rgb):
        rows = self.frames[self.i] if self.i < len(self.frames) else None
        self.i += 1
        return _Result(rows)

    def close(self) -> None:
        pass


def pack(frames: list[Optional[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """(present mask [N], landmarks [N,33,5] with zeros where absent) for npz storage."""
    present = np.array([f is not None for f in frames], dtype=bool)
    arr = np.zeros((len(frames), 33, len(LANDMARK_FIELDS)), dtype=np.float32)
    for i, f in enumerate(frames):
        if f is not None:
            arr[i] = f
    return present, arr


def unpack(present: np.ndarray, arr: np.ndarray) -> list[Optional[np.ndarray]]:
    return [arr[i] if present[i] else None for i in range(len(present))]


@dataclass
class FallReplay:
    events: list[dict]  # {"t", "type", "confidence", "detail"}
    times: list[float]
    person: list[bool]
    posture: list[str]
    pending: list[bool]
    active: list[bool]
    fps: float
    frame_size: tuple[int, int]
    duration_s: float
    poses: list[Optional[np.ndarray]] = field(default_factory=list)
    process_ms: list[float] = field(default_factory=list)


def target_size(width: int, height: int, target_h: int = TARGET_HEIGHT) -> tuple[int, int]:
    w = round(width * target_h / height)
    return (w + (w % 2), target_h)


def _run(module, frames_iter, clock: ReplayClock, fps: float, size: tuple[int, int]) -> FallReplay:
    events, times, person, post, pend, act, cost = [], [], [], [], [], [], []
    for t, frame in frames_iter:
        stamp = clock.at(t)
        module.set_frame_time(stamp)
        started = time.perf_counter()
        emitted = module.process(frame)
        cost.append((time.perf_counter() - started) * 1000.0)
        times.append(t)
        for e in emitted:
            events.append({"t": round(t, 4), "type": e.type, "confidence": e.confidence,
                           "detail": getattr(e, "contributing_signals", "") or ""})
        snap = module.get_telemetry_snapshot() or {}
        person.append(bool(snap.get("person_detected")))
        post.append(str(snap.get("posture", "unknown")))
        pend.append(bool(snap.get("fall_pending")))
        act.append(bool(snap.get("fall_active")))
    duration = (times[-1] + 1.0 / fps) if times else 0.0
    return FallReplay(events, times, person, post, pend, act, fps, size, duration, process_ms=cost)


def replay_live(module_factory: Callable[[], object], path: str) -> FallReplay:
    """Decode ``path`` and run every frame through the real module + real MediaPipe."""
    import cv2

    cap = cv2.VideoCapture(path)
    size = target_size(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    fps, frames = read_frames(path, resize=size)
    clock = ReplayClock()
    with clock.installed():
        module = module_factory()
        recorder = RecordingPose(module._pose)  # type: ignore[attr-defined]
        module._pose = recorder  # type: ignore[attr-defined]
        try:
            out = _run(module, frames, clock, fps, size)
        finally:
            module.close()  # type: ignore[attr-defined]
    out.poses = recorder.frames
    return out


def replay_cached(module_factory: Callable[[], object], poses: list[Optional[np.ndarray]], fps: float,
                  size: tuple[int, int]) -> FallReplay:
    """The same module code on recorded landmarks (no MediaPipe, no decoding)."""
    blank = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    frames = ((i / fps, blank) for i in range(len(poses)))
    from unittest import mock

    import mediapipe as mp

    clock = ReplayClock()
    # No MediaPipe graph is built: the module's Pose(...) call returns the cache.
    with clock.installed(), mock.patch.object(mp.solutions.pose, "Pose", mock.Mock(return_value=CachedPose(poses))):
        module = module_factory()
        try:
            return _run(module, frames, clock, fps, size)
        finally:
            module.close()  # type: ignore[attr-defined]
