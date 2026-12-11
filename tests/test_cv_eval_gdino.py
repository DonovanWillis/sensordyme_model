"""research/cv_eval: Grounding DINO post-processing and the verifier rule (no torch needed)."""

from __future__ import annotations

import numpy as np
import pytest

from research.cv_eval import gdino, verifier


def test_prompt_spans_cover_each_name():
    text, spans = gdino.prompt_and_spans(["person", "cell phone", "tv"])
    assert text == "person . cell phone . tv ."
    assert [text[s:e] for s, e in spans] == ["person", "cell phone", "tv"]


def test_positive_map_averages_over_a_names_tokens():
    # tokens: [CLS] person . cell phone . [SEP]  (offsets as a BERT tokenizer gives them)
    offsets = [(0, 0), (0, 6), (7, 8), (9, 13), (14, 19), (20, 21), (0, 0)]
    _text, spans = gdino.prompt_and_spans(["person", "cell phone"])
    pm = gdino.positive_map(offsets, spans, width=8)
    assert pm[0].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]
    assert pm[1].tolist() == [0, 0, 0, 0.5, 0.5, 0, 0, 0]


def test_positive_map_refuses_a_name_without_tokens():
    with pytest.raises(ValueError, match="no tokens"):
        gdino.positive_map([(0, 0)], [(0, 6)], width=4)


def test_topk_scores_boxes_and_floor():
    pm = np.array([[0, 1, 0, 0], [0, 0, 0.5, 0.5]], dtype=np.float32)
    prob = np.array([[0.0, 0.9, 0.0, 0.0],    # query 0: person 0.9
                     [0.0, 0.1, 0.6, 0.4],    # query 1: phone 0.5, person 0.1
                     [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.25, 0.25, 0.1, 0.1], [0.5, 0.5, 1.0, 1.0]], dtype=np.float32)
    dets = gdino.topk_detections(prob, boxes, pm, w=200, h=100, k=10, floor=0.05)
    assert [(c, round(s, 3)) for c, s, _b in dets] == [(0, 0.9), (1, 0.5), (0, 0.1)]
    assert dets[0][2] == [80.0, 30.0, 40.0, 40.0]  # xywh pixels


def _r(box, score, cat=1, img=1):
    return {"image_id": img, "category_id": cat, "bbox": list(box), "score": score}


def test_support_is_best_same_class_overlapping_verifier_score():
    det = [_r((0, 0, 10, 10), 0.3), _r((50, 50, 10, 10), 0.3), _r((0, 0, 10, 10), 0.3, cat=2)]
    ver = [_r((0, 0, 10, 10), 0.6), _r((1, 0, 10, 10), 0.8), _r((50, 50, 10, 10), 0.4, cat=3)]
    assert verifier.support_scores(det, ver) == [0.8, 0.0, 0.0]


def test_apply_keeps_confident_drops_unsupported_in_band_and_below():
    det = [_r((0, 0, 1, 1), 0.9), _r((0, 0, 1, 1), 0.3), _r((0, 0, 1, 1), 0.3), _r((0, 0, 1, 1), 0.1)]
    kept = verifier.apply(det, [0.0, 0.5, 0.05, 0.9], band=(0.25, 0.5), tau=0.2)
    assert [d["score"] for d in kept] == [0.9, 0.3]
