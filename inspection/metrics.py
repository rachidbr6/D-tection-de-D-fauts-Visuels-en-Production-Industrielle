"""Evaluation metrics (image- and pixel-level) for the MVTec AD protocol."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray, max_pixels: int = 4_000_000, seed: int = 0) -> float:
    """Pixel-level AUROC over every test pixel (uniformly subsampled above ``max_pixels``)."""
    y = masks.reshape(-1).astype(np.uint8)
    s = maps.reshape(-1).astype(np.float32)
    if y.size > max_pixels:
        idx = np.random.default_rng(seed).choice(y.size, max_pixels, replace=False)
        y, s = y[idx], s[idx]
    return float(roc_auc_score(y, s))


def roc_points(labels: np.ndarray, scores: np.ndarray, n: int = 60) -> dict:
    fpr, tpr, _ = roc_curve(labels, scores)
    grid = np.linspace(0, 1, n)
    return {"fpr": [round(float(v), 4) for v in grid],
            "tpr": [round(float(v), 4) for v in np.interp(grid, fpr, tpr)]}


def decision_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores > threshold
    tp = int(np.sum(pred & (labels == 1)))
    tn = int(np.sum(~pred & (labels == 0)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum(~pred & (labels == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": round((tp + tn) / len(labels), 4), "precision": round(precision, 4),
        "recall": round(recall, 4), "f1": round(f1, 4),
        "specificity": round(tn / (tn + fp), 4) if tn + fp else 0.0,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def per_type_recall(defect_types: list[str], scores: np.ndarray, threshold: float) -> dict:
    hits, totals = defaultdict(int), defaultdict(int)
    for kind, score in zip(defect_types, scores):
        totals[kind] += 1
        # For conforming parts, "hit" means correctly accepted.
        ok = score <= threshold if kind == "good" else score > threshold
        hits[kind] += int(ok)
    return {k: {"n": totals[k], "correct": hits[k], "rate": round(hits[k] / totals[k], 4)} for k in sorted(totals)}
