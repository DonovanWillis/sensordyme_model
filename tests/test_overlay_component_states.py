"""WP4: every null in sd-overlay/1 has one meaning.

`det: null` used to mean both "the detector failed" and "this mode does not use
a detector" (fall detection is pose-only), and the app could not tell them
apart. The overlay now carries `components` (each perception component's own
state on the frame) and, when the pose model ran, `pose.person_visible`.
Additive only: `det`, `face` and `unavailable` keep their old meaning.
"""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from core import overlay as ov
from core import perception as pc


class _PoseGraph:
    """A MediaPipe Pose stand-in: `process()` returns an object with `pose_landmarks`."""

    def __init__(self, person: bool) -> None:
        self.person = person

    def process(self, image):
        return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=[object()] * 33) if self.person else None)


class _BrokenDetector:
    names: ClassVar[dict] = {0: "person"}

    def predict(self, frame, **kwargs):
        raise RuntimeError("hailo device lost: /dev/hailo0 secret-path")


def _engine_frame(engine: pc.PerceptionEngine, frame_id: int = 1):
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    engine.begin_frame(frame, frame_id=frame_id, captured_at=10.0)
    return frame


def _fall_detection_observation(person: bool = True) -> pc.Observation:
    """What the engine reports for a pose-only mode (elderly_monitoring)."""
    clock = [10.0]
    engine = pc.PerceptionEngine(clock=lambda: clock[0])
    pose = engine.wrap_graph(pc.POSE, _PoseGraph(person))
    frame = _engine_frame(engine)
    with engine.consuming("fall_detection"):
        pose.process(frame.copy())  # the module passes an RGB copy of the full frame
    return engine.end_frame()


def test_fall_detection_det_null_means_idle_detector_not_a_broken_one():
    obs = _fall_detection_observation()
    doc = ov.OverlayBuilder(clock=lambda: 10.0).build(obs, module="fall_detection")
    assert doc["det"] is None  # backward compatible: still null
    assert doc["face"] is None
    assert doc["unavailable"] == []
    assert doc["components"]["object_detector"] == "idle"
    assert doc["components"]["face_landmarks"] == "idle"
    assert doc["components"]["hand_landmarks"] == "idle"
    assert doc["components"]["pose"] == "ok"
    assert doc["pose"] == {"person_visible": True}


def test_pose_reports_no_person_when_the_model_found_no_body():
    doc = ov.OverlayBuilder().build(_fall_detection_observation(person=False), module="fall_detection")
    assert doc["pose"] == {"person_visible": False}
    assert doc["components"]["pose"] == "ok"


def test_pose_field_absent_when_the_pose_model_did_not_run():
    engine = pc.PerceptionEngine(clock=lambda: 10.0)
    _engine_frame(engine)
    obs = engine.end_frame()
    assert obs.pose_visible is None
    doc = ov.OverlayBuilder().build(obs, module="driver_attention")
    assert "pose" not in doc
    assert set(doc["components"]) == set(pc.COMPONENTS)
    assert set(doc["components"].values()) == {"idle"}


def test_a_failed_detector_is_failed_and_listed_unavailable():
    engine = pc.PerceptionEngine(clock=lambda: 10.0)
    detector = engine.wrap_detector(_BrokenDetector())
    frame = _engine_frame(engine)
    with engine.consuming("occupancy"), pytest.raises(RuntimeError):
        detector.predict(frame)
    doc = ov.OverlayBuilder().build(engine.end_frame(), module="occupancy")
    assert doc["det"] is None
    assert doc["components"]["object_detector"] == "failed"
    assert "object_detector" in doc["unavailable"]
    # The state word only: the exception text never reaches the stream.
    assert "secret-path" not in json.dumps(doc)


@pytest.mark.parametrize("state", ["stale", "unavailable"])
def test_stale_and_unavailable_components_are_named_and_listed(state):
    obs = _fall_detection_observation()
    components = dict(obs.components)
    components[pc.OBJECT_DETECTOR] = pc.ComponentStatus(name=pc.OBJECT_DETECTOR, state=state, reason="x")
    doc = ov.OverlayBuilder().build(_replace(obs, components=components), module="occupancy")
    assert doc["components"]["object_detector"] == state
    assert doc["unavailable"] == ["object_detector"]


def test_unknown_state_never_passes_through_as_free_text():
    obs = _fall_detection_observation()
    components = {pc.OBJECT_DETECTOR: SimpleNamespace(state="weird: /secret", run_ms=None)}
    doc = ov.OverlayBuilder().build(_replace(obs, components=components))
    assert doc["components"] == {"object_detector": "failed"}
    assert doc["unavailable"] == ["object_detector"]


def test_no_observation_keeps_the_old_shape():
    doc = ov.OverlayBuilder().build(None, module="fall_detection")
    assert doc["det"] is None and doc["unavailable"] == ["perception"]
    assert "components" not in doc and "pose" not in doc


def test_header_round_trips_with_the_new_fields():
    doc = ov.OverlayBuilder(clock=lambda: 10.0).build(_fall_detection_observation(), module="fall_detection")
    assert ov.decode_header(ov.encode_header(doc)) == doc


def test_observation_constructors_without_pose_visible_still_work():
    """Additive: older constructors (replay, sim, tests) do not pass pose_visible."""
    params = inspect.signature(pc.Observation).parameters
    assert params["pose_visible"].default is None


def test_overlay_adds_no_red_or_alert_drawing():
    """The no-red-alert-overlay rule: the overlay is data, never drawn colour."""
    source = inspect.getsource(ov)
    assert "(0, 0, 255)" not in source and "cv2" not in source


def _replace(obs: pc.Observation, **changes) -> pc.Observation:
    import dataclasses

    return dataclasses.replace(obs, **changes)
