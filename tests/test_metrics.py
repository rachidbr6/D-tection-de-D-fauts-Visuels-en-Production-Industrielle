import numpy as np
import pytest

from inspection import metrics as M


def test_decision_metrics_count_each_outcome():
    labels = np.array([0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.95, 0.3, 0.7])
    out = M.decision_metrics(labels, scores, threshold=0.5)
    assert out["confusion"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 3}
    assert out["accuracy"] == pytest.approx(5 / 7, abs=1e-4)
    assert out["precision"] == pytest.approx(0.75)
    assert out["recall"] == pytest.approx(0.75)
    assert out["specificity"] == pytest.approx(2 / 3, abs=1e-4)


def test_score_equal_to_the_threshold_is_accepted():
    out = M.decision_metrics(np.array([0, 1]), np.array([0.5, 0.5]), threshold=0.5)
    assert out["confusion"]["tn"] == 1 and out["confusion"]["fn"] == 1


def test_per_type_counts_accepted_good_parts_and_caught_defects():
    types = ["good", "good", "scratch", "scratch", "hole"]
    scores = np.array([0.1, 0.9, 0.8, 0.2, 0.7])
    out = M.per_type_recall(types, scores, threshold=0.5)
    assert out["good"] == {"n": 2, "correct": 1, "rate": 0.5}
    assert out["scratch"] == {"n": 2, "correct": 1, "rate": 0.5}
    assert out["hole"] == {"n": 1, "correct": 1, "rate": 1.0}


def test_auroc_and_roc_curve():
    labels = np.array([0, 0, 1, 1])
    assert M.image_auroc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert M.image_auroc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    roc = M.roc_points(labels, np.array([0.1, 0.6, 0.4, 0.9]), n=11)
    assert roc["fpr"][0] == 0 and roc["fpr"][-1] == 1 and roc["tpr"][-1] == 1
    assert all(a <= b for a, b in zip(roc["tpr"], roc["tpr"][1:]))


def test_pixel_auroc_subsamples_large_maps():
    rng = np.random.default_rng(0)
    masks = rng.random((4, 64, 64)) > 0.9
    maps = masks + rng.normal(0, 0.3, masks.shape)
    full = M.pixel_auroc(masks, maps)
    sampled = M.pixel_auroc(masks, maps, max_pixels=5000)
    assert full > 0.9 and sampled == pytest.approx(full, abs=0.03)
