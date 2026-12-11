"""dataops: licence classification, COCO/YOLO conversion, Label Studio export -> COCO (human labels only)."""

from __future__ import annotations

import pytest

from dataops import classes, convert, labelstudio
from dataops.coco import classify_licence

COCO_LICENCES = {
    "Attribution-NonCommercial-ShareAlike License": "non_commercial",
    "Attribution-NonCommercial License": "non_commercial",
    "Attribution-NonCommercial-NoDerivs License": "non_commercial",
    "Attribution License": "commercial",
    "Attribution-ShareAlike License": "commercial",
    "Attribution-NoDerivs License": "commercial_eval_only",
    "No known copyright restrictions": "commercial",
    "United States Government Work": "commercial",
    "Some new licence nobody has read": "non_commercial",
}


@pytest.mark.parametrize(("name", "expected"), COCO_LICENCES.items())
def test_coco_licence_names_classify_conservatively(name, expected):
    assert classify_licence(name) == expected


def _coco():
    return {"images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100},
                       {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [50, 25, 100, 50], "iscrowd": 0},
                            {"id": 2, "image_id": 1, "category_id": 77, "bbox": [0, 0, 10, 10], "iscrowd": 1},
                            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0}],
            "categories": [{"id": 1, "name": "person"}, {"id": 77, "name": "cell phone"}]}


def test_filter_and_yolo_conversion(tmp_path):
    sub = convert.filter_coco(_coco(), [1])
    assert [i["id"] for i in sub["images"]] == [1] and len(sub["annotations"]) == 2
    stats = convert.coco_to_yolo(sub, tmp_path, class_names=list(classes.COCO80))
    line = (tmp_path / "a.txt").read_text().split()
    assert line[0] == "0" and [float(x) for x in line[1:]] == [0.5, 0.5, 0.5, 0.5]
    assert stats["dropped_crowd"] == 1
    assert (tmp_path / "classes.txt").read_text().splitlines()[67] == "cell phone"


def test_openimages_mapping_only_targets_the_detector_vocabulary_or_explicit_extras():
    for sd in classes.OPENIMAGES_TO_SD.values():
        assert sd is None or sd in classes.COCO80 or sd in classes.EXTRA


def _rect(label, x=10.0):
    return {"type": "rectanglelabels", "original_width": 200, "original_height": 100,
            "value": {"x": x, "y": 20.0, "width": 50.0, "height": 50.0, "rectanglelabels": [label]}}


def test_labelstudio_export_uses_human_annotations_never_predictions():
    export = [
        {"id": 1, "data": {"image": "/data/local-files/?d=raw/x/1.jpg"},
         "predictions": [{"result": [_rect("person", 0)]}],
         "annotations": [{"completed_by": 7, "result": [_rect("person")]}]},
        {"id": 2, "data": {"image": "/data/local-files/?d=raw/x/2.jpg"},
         "predictions": [{"result": [_rect("person")]}], "annotations": []},
        {"id": 3, "data": {"image": "/data/local-files/?d=raw/x/3.jpg"},
         "annotations": [{"completed_by": 7, "was_cancelled": True, "result": [_rect("dog")]}]},
    ]
    coco = labelstudio.to_coco(export, ["person", "dog"])
    assert [i["file_name"] for i in coco["images"]] == ["raw/x/1.jpg"]
    assert coco["annotations"][0]["bbox"] == [20.0, 20.0, 100.0, 50.0]  # human box, not the prediction at x=0
    assert coco["images"][0]["label_source"] == "human"
    assert coco["info"]["tasks_without_human_annotation"] == 2


def test_committed_cards_locks_and_run_records_are_consistent():
    """The small artifacts in the repo: valid, no private paths, locks untampered, runs resolvable."""
    import json
    from pathlib import Path

    from dataops import manifest, run_record, splits

    pkg = Path(manifest.__file__).parent
    for card_path in sorted((pkg / "manifests").glob("*.json")):
        text = card_path.read_text()
        assert manifest.validate(json.loads(text)) == [], card_path.name
        assert "/Users/" not in text and "/home/" not in text
    for lock_path in sorted((pkg / "holdouts").glob("*.json")):
        assert splits.load_lock(lock_path)["count"] > 0
    for rec_path in sorted((pkg / "runs").glob("*.json")):
        assert run_record.validate(json.loads(rec_path.read_text())) == [], rec_path.name
