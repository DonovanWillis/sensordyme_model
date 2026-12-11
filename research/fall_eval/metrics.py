"""Event-level and image-level fall metrics on labelled videos (pure functions).

EVENT level (what a user experiences): a ``fall`` event emitted by the module.

  * Fall video: DETECTED if a ``fall`` event is emitted at or after
    ``onset - early_tol_s`` (the label marks the first fallen frame; a detector
    confirming during the descent is not early). Latency = that event's time -
    onset. A ``fall`` event before ``onset - early_tol_s`` is a FALSE ALARM (the
    person was still doing the pre-fall activity).
  * ADL video: every ``fall`` event is a false alarm. FP/hour divides by the
    ADL footage duration actually replayed.
  * ``post_onset_s`` (footage left after the onset) is reported per video: the
    module needs ``stillness_duration_s`` of stillness to confirm, so a clip that
    ends sooner can never be detected; such misses are counted as misses but also
    reported as ``censored``.

IMAGE level (per frame, separate): the dataset's per-frame fall/no-fall label
(CAUCAFall only) vs the module's per-frame ``posture == lying_down`` and
``fall_active``; and pose-detection rate (frames where MediaPipe returned a pose).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Optional

EARLY_TOL_S = 1.0


def wilson(k: int, n: int, z: float = 1.96) -> Optional[tuple[float, float]]:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def poisson_rate_ci(k: int, hours: float) -> Optional[tuple[float, float]]:
    """Exact-ish 95% interval for a Poisson rate (chi-square via Wilson-Hilferty)."""
    if hours <= 0:
        return None

    def chi2_ppf(p: float, df: float) -> float:
        from statistics import NormalDist

        if df <= 0:
            return 0.0
        z = NormalDist().inv_cdf(p)
        return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3

    lo = 0.0 if k == 0 else chi2_ppf(0.025, 2 * k) / 2
    hi = chi2_ppf(0.975, 2 * (k + 1)) / 2
    return (round(lo / hours, 2), round(hi / hours, 2))


def score_video(rec: dict, fall_times: list[float], duration_s: float, *, stillness_s: float = 1.5,
                early_tol_s: float = EARLY_TOL_S) -> dict:
    """One video's event-level outcome."""
    out = {"id": rec["id"], "kind": rec["kind"], "type": rec.get("fall_type") or rec.get("adl_type"),
           "subject": rec["subject"], "dataset": rec["dataset"], "duration_s": round(duration_s, 3),
           "alerts": [round(t, 3) for t in fall_times]}
    if rec["kind"] == "fall":
        onset = rec.get("onset_s")
        out["onset_s"] = onset
        if onset is None:
            # Video-level label only: any alert counts as the detection; no latency, no early-alarm split.
            out.update(detected=bool(fall_times), false_alarms=0, latency_s=None, pre_onset_s=0.0,
                       post_onset_s=None, censored=False, note="no onset label: video-level only")
            return out
        hits = [t for t in fall_times if t >= onset - early_tol_s]
        early = [t for t in fall_times if t < onset - early_tol_s]
        out["detected"] = bool(hits)
        out["latency_s"] = round(hits[0] - onset, 3) if hits else None
        out["false_alarms"] = len(early)
        out["pre_onset_s"] = round(max(0.0, onset - early_tol_s), 3)
        out["post_onset_s"] = round(duration_s - onset, 3)
        out["censored"] = (not hits) and (duration_s - onset) < stillness_s
    else:
        out["detected"] = None
        out["latency_s"] = None
        out["false_alarms"] = len(fall_times)
    return out


def _q(xs: list[float], q: float) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo), 3)


def summarise(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    falls = [r for r in rows if r["kind"] == "fall" and r.get("detected") is not None]
    adls = [r for r in rows if r["kind"] == "adl"]
    det = [r for r in falls if r["detected"]]
    lat = [r["latency_s"] for r in det if r["latency_s"] is not None]
    adl_hours = sum(r["duration_s"] for r in adls) / 3600.0
    adl_fp = sum(r["false_alarms"] for r in adls)
    pre_hours = sum(r.get("pre_onset_s", 0.0) for r in falls) / 3600.0
    pre_fp = sum(r["false_alarms"] for r in falls)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in falls:
        by_type[r["type"]].append(r)
    adl_by_type: dict[str, list[dict]] = defaultdict(list)
    for r in adls:
        adl_by_type[r["type"]].append(r)
    return {
        "fall_videos": len(falls), "detected": len(det),
        "sensitivity": round(len(det) / len(falls), 3) if falls else None,
        "sensitivity_ci95": wilson(len(det), len(falls)),
        "missed_rate": round(1 - len(det) / len(falls), 3) if falls else None,
        "censored_misses": sum(1 for r in falls if r.get("censored")),
        "latency_s": {"n": len(lat), "p50": _q(lat, 0.5), "p90": _q(lat, 0.9),
                      "min": min(lat) if lat else None, "max": max(lat) if lat else None},
        "per_fall_type": {t: {"n": len(v), "detected": sum(1 for r in v if r["detected"]),
                              "sensitivity": round(sum(1 for r in v if r["detected"]) / len(v), 3)}
                          for t, v in sorted(by_type.items())},
        "adl_videos": len(adls), "adl_hours": round(adl_hours, 4), "adl_false_alarms": adl_fp,
        "adl_fp_per_hour": round(adl_fp / adl_hours, 2) if adl_hours else None,
        "adl_fp_per_hour_ci95": poisson_rate_ci(adl_fp, adl_hours),
        "adl_videos_with_alarm": sum(1 for r in adls if r["false_alarms"]),
        "per_adl_type": {t: {"n": len(v), "videos_with_alarm": sum(1 for r in v if r["false_alarms"]),
                             "false_alarms": sum(r["false_alarms"] for r in v)}
                         for t, v in sorted(adl_by_type.items())},
        "pre_onset_hours": round(pre_hours, 4), "pre_onset_false_alarms": pre_fp,
    }


def confusion(rows: Iterable[dict]) -> dict:
    """activity -> {alerted, not_alerted}: falls vs lying/sitting/kneeling/... ADLs."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"alerted": 0, "not_alerted": 0})
    for r in rows:
        key = f"{r['kind']}:{r['type']}"
        alerted = r["detected"] if r["kind"] == "fall" else bool(r["false_alarms"])
        out[key]["alerted" if alerted else "not_alerted"] += 1
    return dict(sorted(out.items()))


def image_level(labels: list[Optional[bool]], posture: list[str], active: list[bool],
                person: list[bool]) -> dict:
    """Per-frame counts against the dataset's fall/no-fall frame labels (frames without a box skipped)."""
    n = min(len(labels), len(posture))
    c = defaultdict(int)
    for i in range(n):
        y = labels[i]
        if y is None:
            continue
        lying = posture[i] == "lying_down"
        c["frames"] += 1
        c["pos"] += int(y)
        c["pose_found"] += int(person[i])
        c["lying_tp"] += int(y and lying)
        c["lying_fp"] += int((not y) and lying)
        c["active_tp"] += int(y and active[i])
        c["active_fp"] += int((not y) and active[i])
    return dict(c)


def image_summary(counts: Iterable[dict]) -> dict:
    tot = defaultdict(int)
    for c in counts:
        for k, v in c.items():
            tot[k] += v
    pos, neg = tot["pos"], tot["frames"] - tot["pos"]

    def pr(tp: int, fp: int) -> dict:
        return {"recall": round(tp / pos, 3) if pos else None,
                "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                "false_positive_rate": round(fp / neg, 4) if neg else None}

    return {"labelled_frames": tot["frames"], "fall_frames": pos,
            "pose_detection_rate": round(tot["pose_found"] / tot["frames"], 3) if tot["frames"] else None,
            "posture_lying_vs_fall_label": pr(tot["lying_tp"], tot["lying_fp"]),
            "fall_active_vs_fall_label": pr(tot["active_tp"], tot["active_fp"])}
