"""research/fall_eval: label parsing, event/image metrics, licence gate, cached-pose replay."""

from __future__ import annotations

import numpy as np
import pytest

from research.fall_eval import acquire, labels, metrics
from research.fall_eval import replay_fall as rf

# ---------------------------------------------------------------- labels


def test_cauca_frame_index_strips_the_subject_prefix():
    assert labels.cauca_frame_index("ars100001.txt", 1) == 1
    assert labels.cauca_frame_index("ars1000063.txt", 10) == 63
    assert labels.cauca_frame_index("ars200131.txt", 2) == 131
    assert labels.cauca_frame_index("ars200131.txt", 3) is None
    assert labels.cauca_frame_index("classes.txt", 1) is None
    assert labels.cauca_frame_index("cfs600203.txt", 6) == 203
    assert labels.cauca_frame_index("sals1000249.txt", 10) == 249
    assert labels.cauca_frame_index("cfs1-00190.txt", 1) == 190
    assert labels.cauca_frame_index("cds5-00001.txt", 1) is None


def test_cauca_frame_label_uses_the_folder_classes_file():
    classes = labels.cauca_class_names("Fall\nNofall\n")
    assert labels.cauca_frame_label("0 0.5 0.5 0.2 0.2\n", classes) is True
    assert labels.cauca_frame_label("1 0.5 0.5 0.2 0.2\n", classes) is False
    assert labels.cauca_frame_label("", classes) is None
    swapped = labels.cauca_class_names("No fall\nFall\n")
    assert labels.cauca_frame_label("0 0.5 0.5 0.2 0.2", swapped) is False


def test_is_fall_class_does_not_read_no_fall_as_fall():
    for name in ("No fall", "no-fall", "Nofall", "no_fall"):
        assert not labels.is_fall_class(name)
    assert labels.is_fall_class("Fall") and labels.is_fall_class("fall")


def test_cauca_lighting_reads_side_by_side_subject_blocks():
    rows = [(None, None, "Subject 5:", None, None, None, None, None, "Subject 6:"),
            (None, None, "Data was acquired in artificial light, approximately 127 lux.", None, None, None, None,
             None, "Data was acquired without light, 0 lux."),
            (None, None, "Activity", "Frames"),
            (None, None, "Subject 1:"),
            (None, None, "Data was acquired in natural light, approximately 210 lux.")]
    assert labels.cauca_lighting(rows) == {5: "artificial", 6: "dark_ir", 1: "natural"}


def test_onset_index_is_the_first_fall_frame():
    assert labels.onset_index([None, False, False, True, True]) == 3
    assert labels.onset_index([False, None]) is None


def test_parse_gmdcsa_classes_reads_ranges_and_direction_codes():
    got = labels.parse_gmdcsa_classes("Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]")
    assert got == [("Falling", "SW", 3.4, 6.0), ("Sitting", None, 0.0, 3.4)]
    got = labels.parse_gmdcsa_classes("Falling (BW) [0.3 to 5]; Standing [0 to 0.2]")
    assert got[0] == ("Falling", "BW", 0.3, 5.0)


def test_parse_gmdcsa_classes_tolerates_the_source_typos_and_multi_segments():
    assert labels.parse_gmdcsa_classes("Falling (BW[5.9 to 10]; Walking[0 to 1.3]")[0] == ("Falling", "BW", 5.9, 10.0)
    assert labels.parse_gmdcsa_classes("Falling (BW)[2.3 6]; Sitting[0 to 2]")[0] == ("Falling", "BW", 2.3, 6.0)
    got = labels.parse_gmdcsa_classes("Standing[0 to 0.5; 4.2 to 6.5]; Walking[0.5 to 1.8]")
    assert got == [("Standing", None, 0.0, 0.5), ("Standing", None, 4.2, 6.5), ("Walking", None, 0.5, 1.8)]
    assert labels.parse_gmdcsa_classes("Falling (FW); Sitting[0 to 1.7]") == [("Sitting", None, 0.0, 1.7)]


def test_gmdcsa_rows_keep_commas_inside_the_description():
    text = ("File Name,Length (seconds),Time of Recording,Attire,Description, Classes\n"
            "01.mp4,06, Day (Light On),Shirt, Falling from a chair, left side, Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]\n")
    rows = labels.gmdcsa_rows(text)
    assert rows[0]["file"] == "01.mp4"
    assert rows[0]["classes"].startswith("Falling (SW)")
    assert "left side" in rows[0]["description"]
    no_classes = labels.gmdcsa_rows("File Name,Length,Time of Recording,Attire,Description\n01.mp4,3,Day,X,walking\n")
    assert no_classes[0]["classes"] == "" and no_classes[0]["description"] == "walking"


def test_gmdcsa_adl_type_prefers_the_fall_like_activity():
    assert labels.gmdcsa_adl_type([("Sleeping", None, 8, 11), ("Walking", None, 0, 4)], "") == "lying_down"
    assert labels.gmdcsa_adl_type([], "Picking up a pen from the ground") == "pick_up_object"
    assert labels.gmdcsa_adl_type([("Sitting", None, 0, 3)], "reading") == "sit_down"
    assert labels.gmdcsa_lighting("Day (Lights Off)") == "day_lights_off"
    assert labels.gmdcsa_lighting("Night") == "night"


# ---------------------------------------------------------------- licence gate


def test_licence_gate_refuses_non_permissive_and_wrong_version():
    ok = {"version": 5, "data_licence": {"short_name": "CC BY 4.0"}}
    assert acquire.cauca_licence_ok(ok) == "CC BY 4.0"
    with pytest.raises(acquire.LicenceGateError):
        acquire.cauca_licence_ok({"version": 5, "data_licence": {"short_name": "CC BY-NC 3.0"}})
    with pytest.raises(acquire.LicenceGateError):
        acquire.cauca_licence_ok({"version": 4, "data_licence": {"short_name": "CC BY 4.0"}})
    with pytest.raises(acquire.LicenceGateError):
        acquire.gmdcsa_licence_ok({"metadata": {"license": {"id": "cc-by-nc-4.0"}}})
    assert acquire.gmdcsa_licence_ok({"metadata": {"license": {"id": "cc-by-4.0"}}}) == "cc-by-4.0"


def test_zip_member_selection_skips_png_frames():
    assert acquire._zip_member_selected("CAUCAFall/Subject.1/Walk/WalkS1.avi")
    assert acquire._zip_member_selected("CAUCAFall/Subject.1/Walk/ars100001.txt")
    assert not acquire._zip_member_selected("CAUCAFall/Subject.1/Walk/ars100001.png")


# ---------------------------------------------------------------- metrics


def _fall(onset=3.0, **kw):
    return {"id": "d/S1/f", "kind": "fall", "fall_type": "forward", "subject": "d-S1", "dataset": "d",
            "onset_s": onset, **kw}


def _adl(**kw):
    return {"id": "d/S1/a", "kind": "adl", "adl_type": "sit_down", "subject": "d-S1", "dataset": "d", **kw}


def test_score_video_detection_latency_and_early_alarm():
    row = metrics.score_video(_fall(), [1.0, 4.5], 8.0)
    assert row["detected"] is True and row["latency_s"] == 1.5 and row["false_alarms"] == 1
    assert row["pre_onset_s"] == 2.0
    row = metrics.score_video(_fall(), [2.5], 8.0)  # within early tolerance: counts as the detection
    assert row["detected"] and row["latency_s"] == -0.5 and row["false_alarms"] == 0


def test_score_video_marks_censored_misses():
    row = metrics.score_video(_fall(onset=7.5), [], 8.0, stillness_s=1.5)
    assert row["detected"] is False and row["censored"] is True
    row = metrics.score_video(_fall(onset=3.0), [], 8.0, stillness_s=1.5)
    assert row["censored"] is False


def test_summarise_rates_and_hours():
    rows = [metrics.score_video(_fall(), [4.0], 8.0), metrics.score_video(_fall(), [], 8.0),
            metrics.score_video(_adl(), [2.0], 3600.0), metrics.score_video(_adl(), [], 3600.0)]
    s = metrics.summarise(rows)
    assert s["sensitivity"] == 0.5 and s["missed_rate"] == 0.5
    assert s["adl_hours"] == 2.0 and s["adl_fp_per_hour"] == 0.5
    assert s["per_adl_type"]["sit_down"] == {"n": 2, "videos_with_alarm": 1, "false_alarms": 1}
    lo, hi = s["sensitivity_ci95"]
    assert lo < 0.5 < hi
    assert metrics.confusion(rows)["adl:sit_down"] == {"alerted": 1, "not_alerted": 1}


def test_poisson_ci_contains_the_point_rate():
    lo, hi = metrics.poisson_rate_ci(4, 2.0)
    assert lo < 2.0 < hi
    assert metrics.poisson_rate_ci(0, 1.0)[0] == 0.0


def test_image_level_skips_unlabelled_frames():
    c = metrics.image_level([None, False, True, True], ["unknown", "lying_down", "lying_down", "standing"],
                            [False, False, True, False], [False, True, True, True])
    assert c["frames"] == 3 and c["pos"] == 2 and c["lying_tp"] == 1 and c["lying_fp"] == 1
    s = metrics.image_summary([c])
    assert s["posture_lying_vs_fall_label"]["recall"] == 0.5
    assert s["pose_detection_rate"] == 1.0


def test_patch_variants_refuse_to_run_on_the_unpatched_module():
    from modules.fall_detection import FallDetectionModule
    from research.fall_eval import candidates

    if hasattr(FallDetectionModule, "_transition_entry"):
        pytest.skip("experimental patch is applied in this checkout")
    with pytest.raises(candidates.PatchNotAppliedError):
        candidates.factory("torso_2.0", {})
    with pytest.raises(KeyError):
        candidates.factory("no_such_variant", {})


# ---------------------------------------------------------------- replay seam


def test_pack_unpack_round_trip():
    a = np.random.default_rng(0).random((33, 5)).astype(np.float32)
    present, arr = rf.pack([None, a])
    back = rf.unpack(present, arr)
    assert back[0] is None and np.allclose(back[1], a)


def test_target_size_keeps_aspect():
    assert rf.target_size(1080, 960) == (540, 480)
    assert rf.target_size(640, 480) == (640, 480)


def _pose(y_sh: float, y_hip: float, x_off: float = 0.0) -> np.ndarray:
    rows = np.zeros((33, 5), dtype=np.float32)
    rows[:, 3] = 1.0
    rows[:, 4] = 1.0
    rows[:, 0] = 0.5
    rows[[11, 12], 1] = y_sh
    rows[[23, 24], 1] = y_hip
    rows[[25, 26], 1] = y_hip + 0.15
    rows[[27, 28], 1] = y_hip + 0.3
    if x_off:  # lying: torso horizontal
        rows[[11, 12], 0] = 0.3
        rows[[23, 24], 0] = 0.3 + x_off
        rows[[25, 26, 27, 28], 0] = 0.3 + 2 * x_off
        rows[[25, 26, 27, 28], 1] = y_hip
    return rows


def test_cached_replay_runs_the_production_module_on_the_clip_clock():
    from modules.fall_detection import FallDetectionModule
    from research.fall_eval.run import module_config

    cfg = module_config()
    fps = 20.0
    standing = [_pose(0.3, 0.5)] * 20
    drop = [_pose(0.3 + 0.1 * i, 0.5 + 0.08 * i) for i in range(1, 5)]
    lying = [_pose(0.85, 0.86, x_off=0.25)] * 60
    poses = standing + drop + lying
    out = rf.replay_cached(lambda: FallDetectionModule(dict(cfg)), poses, fps, (640, 480))
    falls = [e for e in out.events if e["type"] == "fall"]
    assert len(falls) == 1
    assert falls[0]["confidence"] >= 0.55
    assert 1.0 < falls[0]["t"] < 3.5  # timed by frame index / fps, not wall clock
    assert len(out.times) == len(poses)
