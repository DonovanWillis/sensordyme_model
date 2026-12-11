"""Per-video ground truth from each dataset's OWN annotations (no relabelling).

CAUCAFall v5: one folder per subject/activity; per frame a YOLO txt whose class id
indexes that folder's ``classes.txt`` (fall / no-fall); a frame with no box has an
empty txt. Frame k's label belongs to the k-th frame of the folder's .avi (the
PNGs are the video's frames; ``frame_alignment`` in the record says whether the
label count equals the decoded frame count). Fall onset = the first frame
labelled as fall.

GMDCSA-24: videos from the Zenodo v2.0 zip; annotations from the repository's
later CSV-only commit (see ``acquire.GMDCSA_LABEL_COMMIT``): per subject
``ADL.csv`` / ``Fall.csv`` with a ``Classes`` column like
``Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]`` (seconds). Fall onset = the start
of the earliest ``Fall``/``Falling`` range; FW/BW/SW = forward/backward/sideways.
A fall row without a range keeps a video-level label only (onset None).

Records carry no absolute path: ``video`` is relative to the data root.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Optional

CAUCA_ACTIVITIES = {
    "Fall backwards": ("fall", "backward"),
    "Fall forward": ("fall", "forward"),
    "Fall left": ("fall", "left"),
    "Fall right": ("fall", "right"),
    "Fall sitting": ("fall", "from_sitting"),
    "Walk": ("adl", "walk"),
    "Hop": ("adl", "hop"),
    "Pick up object": ("adl", "pick_up_object"),
    "Sit down": ("adl", "sit_down"),
    "Kneel": ("adl", "kneel"),
}
#: '<letters><subject><5-digit frame>.txt' -- the letter prefix varies by folder (ars, cfs, cams, sals...).
#: Two folders use '<letters><subject>-<5-digit frame>.txt' (cfs1-00001.txt).
_FRAME_RE = re.compile(r"^[A-Za-z]+(\d+)(?:-(\d+))?\.txt$")
#: Labels vs decoded frames: CAUCAFall folders hold one label more than OpenCV decodes
#: (onset known to +-1 frame = 43 ms). A larger gap makes the alignment unknowable.
MAX_ALIGNMENT_GAP = 2
#: 'Name (CODE)[a to b; c to d]' -- tolerant of the source's typos ('(BW[', '[2.3 6]').
_RANGE_RE = re.compile(r"([A-Za-z][A-Za-z ]*?)\s*(?:\(\s*([A-Za-z]+)\s*\)?)?\s*\[([^\]]*)\]")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
GMDCSA_FALL_CODES = {"FW": "forward", "BW": "backward", "SW": "sideways"}


def cauca_frame_index(name: str, subject: int) -> Optional[int]:
    """1-based frame number from 'ars<subject><5-digit frame>.txt' (e.g. ars1000063 -> S10 frame 63)."""
    m = _FRAME_RE.match(name)
    if not m:
        return None
    if m.group(2) is not None:
        return int(m.group(2)) if int(m.group(1)) == subject else None
    digits = m.group(1)
    prefix = str(subject)
    if not digits.startswith(prefix) or len(digits) <= len(prefix):
        return None
    return int(digits[len(prefix):])


def cauca_class_names(text: str) -> list[str]:
    return [x.strip() for x in text.splitlines() if x.strip()]


def is_fall_class(name: str) -> bool:
    n = re.sub(r"[\s_-]+", "", name.strip().lower())
    return n.startswith("fall") or n in ("caida", "fallen")


def cauca_frame_label(text: str, classes: list[str]) -> Optional[bool]:
    """True = fall, False = no-fall, None = no box in this frame."""
    ids = [int(float(line.split()[0])) for line in text.splitlines() if line.strip()]
    if not ids:
        return None
    return any(is_fall_class(classes[i]) for i in ids if 0 <= i < len(classes))


def onset_index(frame_labels: list[Optional[bool]]) -> Optional[int]:
    """0-based index of the first frame labelled fall, or None."""
    for i, v in enumerate(frame_labels):
        if v:
            return i
    return None


def cauca_records(raw_root: Path, data_root: Path, frame_count=None,
                  lighting: Optional[dict[int, str]] = None) -> list[dict]:
    """One record per CAUCAFall video. ``frame_count(path) -> (n_frames, fps)`` decodes the avi."""
    out = []
    lighting = lighting or {}
    for subj_dir in sorted(raw_root.glob("Subject.*")):
        subject = int(subj_dir.name.split(".")[1])
        for act_dir in sorted(p for p in subj_dir.iterdir() if p.is_dir()):
            kind, typ = CAUCA_ACTIVITIES[act_dir.name]
            avis = sorted(act_dir.glob("*.avi"))
            classes = cauca_class_names((act_dir / "classes.txt").read_text()) \
                if (act_dir / "classes.txt").exists() else []
            labels: dict[int, Optional[bool]] = {}
            for txt in act_dir.glob("*.txt"):
                k = cauca_frame_index(txt.name, subject)
                if k is not None:
                    labels[k] = cauca_frame_label(txt.read_text(), classes)
            n_labels = max(labels) if labels else 0
            seq = [labels.get(k) for k in range(1, n_labels + 1)]
            rec = {
                "dataset": "caucafall", "id": f"caucafall/S{subject:02d}/{typ}",
                "subject": f"caucafall-S{subject:02d}", "kind": kind,
                "fall_type": typ if kind == "fall" else None, "adl_type": typ if kind == "adl" else None,
                "video": avis[0].relative_to(data_root).as_posix() if avis else None,
                "classes": classes, "label_frames": n_labels,
                "missing_label_frames": sum(1 for k in range(1, n_labels + 1) if k not in labels),
                "fall_frames": sum(1 for v in seq if v), "frame_labels": seq,
                "lighting": lighting.get(subject),
            }
            if avis and frame_count is not None:
                n, fps = frame_count(avis[0])
                rec["video_frames"], rec["fps"] = n, fps
                rec["frame_alignment"] = "exact" if n == n_labels else f"labels={n_labels} video={n}"
                i = onset_index(seq)
                rec["onset_s"] = None if i is None else round(i / fps, 3)
                if i is not None and abs(n_labels - n) > MAX_ALIGNMENT_GAP:
                    rec["onset_s"] = None
                    rec["label_problem"] = (f"{n_labels} labels for {n} decoded frames: onset not alignable, "
                                            "video-level label only")
                if kind == "fall" and i is None:
                    rec["label_problem"] = "fall video with no frame labelled fall: video-level label only"
                rec["duration_s"] = round(n / fps, 3)
            out.append(rec)
    return out


def lighting_from_text(text: str) -> Optional[str]:
    """'Data was acquired in natural light, approximately 210 lux.' -> 'natural' (or artificial / dark_ir)."""
    t = text.lower()
    if "without light" in t or re.search(r"\b0 lux", t):
        return "dark_ir"
    if "artificial" in t:
        return "artificial"
    if "natural" in t:
        return "natural"
    return None


def cauca_lighting(rows: list[tuple]) -> dict[int, str]:
    """subject -> lighting, from the 'Dataset details.xlsx' rows (two subjects side by side per block)."""
    out: dict[int, str] = {}
    pending: dict[int, int] = {}  # column -> subject announced above it
    for row in rows:
        for col, cell in enumerate(row):
            if not isinstance(cell, str):
                continue
            m = re.match(r"\s*Subject\s+(\d+)\s*:", cell)
            if m:
                pending[col] = int(m.group(1))
            elif col in pending and (light := lighting_from_text(cell)):
                out[pending.pop(col)] = light
    return out


def read_cauca_details(path: Path) -> dict[int, str]:
    """Lighting per subject from the dataset's own sheet; {} when openpyxl is unavailable."""
    try:
        import openpyxl
    except ImportError:
        return {}
    wb = openpyxl.load_workbook(path, read_only=True)
    try:
        return cauca_lighting([tuple(r) for r in wb.worksheets[0].iter_rows(values_only=True)])
    finally:
        wb.close()


def parse_gmdcsa_classes(text: str) -> list[tuple[str, Optional[str], float, float]]:
    """'Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]' -> [('Falling','SW',3.4,6.0), ('Sitting',None,0,3.4)].

    A bracket may hold several segments ('Standing[0 to 0.5; 4.2 to 6.5]'): one tuple each.
    """
    out = []
    for m in _RANGE_RE.finditer(text or ""):
        name, code = m.group(1).strip(), m.group(2)
        for seg in m.group(3).split(";"):
            nums = [float(x) for x in _NUM_RE.findall(seg)]
            if len(nums) >= 2:
                out.append((name, code, nums[0], nums[1]))
    return out


def gmdcsa_rows(csv_text: str) -> list[dict]:
    """Rows of a GMDCSA ADL.csv/Fall.csv. The Classes column (when present) is the LAST field."""
    rows = list(csv.reader(io.StringIO(csv_text)))
    if not rows:
        return []
    has_classes = "classes" in rows[0][-1].strip().lower()
    out = []
    for r in rows[1:]:
        if not r or not r[0].strip().endswith(".mp4"):
            continue
        out.append({"file": r[0].strip(), "length_s": r[1].strip() if len(r) > 1 else "",
                    "time_of_recording": r[2].strip().split("\t")[0] if len(r) > 2 else "",
                    "description": (",".join(r[4:-1]) if has_classes else ",".join(r[4:])).strip(),
                    "classes": r[-1].strip() if has_classes and len(r) > 4 else ""})
    return out


def gmdcsa_adl_type(ranges: list, description: str) -> str:
    """One tag per ADL video, most fall-like first (the confusion that matters)."""
    names = {r[0].strip().lower() for r in ranges}
    if "sleeping" in names or re.search(r"sleep|lying", description, re.I):
        return "lying_down"
    if "exercising" in names or re.search(r"exercis|yoga|push-up", description, re.I):
        return "exercise"
    if re.search(r"pick", description, re.I):
        return "pick_up_object"
    if "sitting" in names or re.search(r"\bsit", description, re.I):
        return "sit_down"
    return "walk_stand"


def gmdcsa_lighting(time_of_recording: str) -> Optional[str]:
    t = time_of_recording.lower()
    if "night" in t:
        return "night"
    if "off" in t:
        return "day_lights_off"
    return "day" if t else None


def gmdcsa_records(video_root: Path, label_root: Path, data_root: Path, frame_count=None) -> list[dict]:
    out = []
    for subj_dir in sorted(label_root.glob("Subject *")):
        subject = int(subj_dir.name.split()[1])
        for kind_name, kind in (("Fall", "fall"), ("ADL", "adl")):
            csv_path = subj_dir / f"{kind_name}.csv"
            if not csv_path.exists():
                continue
            for row in gmdcsa_rows(csv_path.read_text(encoding="utf-8", errors="replace")):
                video = video_root / subj_dir.name / kind_name / row["file"]
                ranges = parse_gmdcsa_classes(row["classes"])
                falls = [r for r in ranges if r[0].lower().startswith("fall")]
                rec = {
                    "dataset": "gmdcsa24", "id": f"gmdcsa24/S{subject:02d}/{kind}/{Path(row['file']).stem}",
                    "subject": f"gmdcsa24-S{subject:02d}", "kind": kind,
                    "fall_type": (GMDCSA_FALL_CODES.get((falls[0][1] or "").upper(), "unspecified")
                                  if falls else "unspecified") if kind == "fall" else None,
                    "adl_type": gmdcsa_adl_type(ranges, row["description"]) if kind == "adl" else None,
                    "video": video.relative_to(data_root).as_posix() if video.exists() else None,
                    "lighting": gmdcsa_lighting(row["time_of_recording"]),
                    "description": row["description"],
                    "onto_bed": bool(kind == "fall" and re.search(r"on(to)? the bed", row["description"], re.I)
                                     and not re.search(r"(to|on) the (floor|ground)", row["description"], re.I)),
                    "ranges": [list(r) for r in ranges],
                    "onset_s": min(r[2] for r in falls) if falls else None,
                }
                if kind == "fall" and not falls:
                    rec["label_problem"] = "fall row without a time range: video-level label only"
                if video.exists() and frame_count is not None:
                    n, fps = frame_count(video)
                    rec["video_frames"], rec["fps"] = n, fps
                    rec["duration_s"] = round(n / fps, 3) if fps else None
                out.append(rec)
    return out


def video_frame_count(path: Path) -> tuple[int, float]:
    """Decoded frame count (not the container's estimate) and the container fps."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n, float(fps)
