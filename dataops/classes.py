"""SensorDyme's detection vocabulary and how external label sets map onto it.

The shipped detector (DAMO-YOLO on Hailo-8L) emits the COCO-80 names, and the
modules read those names directly ("person", "cell phone", "bed", ...). So the
SensorDyme class of a COCO label IS its COCO name; external datasets are mapped
INTO that vocabulary. A few classes the product wants but COCO lacks (door,
window, stairs) are kept as ``extra:<name>``: they need a fine-tuned head before
any module can use them and are never silently merged into a COCO class.
"""

from __future__ import annotations

COCO80 = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)

#: COCO classes a SensorDyme module reads today (grep of core/, modules/, presets.yaml), by purpose.
PRODUCT_CLASSES = {
    "person": "presence, falls, occupancy, zones, baby/elderly, driver",
    "cell phone": "driver phone use, baby monitoring hazard",
    "bed": "baby/elderly context (in-bed vs floor)", "couch": "elderly context", "chair": "elderly context",
    "dining table": "household context", "bottle": "driver drinking, hazards", "cup": "driver drinking",
    "wine glass": "driver drinking", "knife": "baby hazard", "scissors": "baby hazard",
    "dog": "pet vs intruder in security zones", "cat": "pet vs intruder in security zones",
    "backpack": "security (left object)", "handbag": "security (left object)", "suitcase": "security",
    "teddy bear": "baby crib context", "toilet": "elderly bathroom context", "tv": "household context",
    "remote": "household", "clock": "household", "bowl": "household", "car": "outdoor zones",
    "bicycle": "outdoor zones", "motorcycle": "outdoor zones", "truck": "outdoor zones", "bus": "outdoor zones",
}

EXTRA = ("extra:door", "extra:window", "extra:stairs")

#: Open Images V7 boxable display name -> SensorDyme class. Only names listed here are selected.
OPENIMAGES_TO_SD = {
    "Person": "person", "Man": "person", "Woman": "person", "Boy": "person", "Girl": "person",
    "Human body": None,  # body-part-like boxes; not a person box in COCO's sense: excluded
    "Chair": "chair", "Bed": "bed", "Couch": "couch", "Sofa bed": "couch", "Studio couch": "couch",
    "Table": "dining table", "Kitchen & dining room table": "dining table", "Coffee table": None,
    "Bottle": "bottle", "Handbag": "handbag", "Backpack": "backpack", "Suitcase": "suitcase",
    "Mobile phone": "cell phone", "Cup": "cup", "Coffee cup": "cup", "Mug": "cup", "Wine glass": "wine glass",
    "Knife": "knife", "Kitchen knife": "knife", "Scissors": "scissors", "Dog": "dog", "Cat": "cat",
    "Teddy bear": "teddy bear", "Toilet": "toilet", "Television": "tv", "Remote control": "remote",
    "Door": "extra:door", "Window": "extra:window", "Stairs": "extra:stairs",
    "Baby": None,  # not a boxable V7 class (image-level only); listed so the audit reports it
}
#: Open Images classes we take as hard negatives for person (look-alikes), not mapped to any class.
OPENIMAGES_CONTEXT = ("Mannequin", "Doll", "Poster", "Picture frame")


def sd_class(name: str) -> str | None:
    """SensorDyme class for a COCO name (identity) or an OI display name; None = not used."""
    if name in COCO80:
        return name
    return OPENIMAGES_TO_SD.get(name)
