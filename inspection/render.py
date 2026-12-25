"""Heatmap overlays: anomaly map → transparent-to-hot colour layer + defect contour."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

# Colour ramp for the anomaly layer (value 0 → 1): deep violet, magenta, amber, near-white.
_RAMP = np.array([
    [0.00, 40, 10, 90],
    [0.35, 160, 30, 140],
    [0.65, 245, 110, 40],
    [0.85, 255, 200, 60],
    [1.00, 255, 250, 225],
], dtype=np.float32)

CONTOUR_RGB = (0, 229, 255)        # predicted defect outline (cyan reads on every ramp colour)
TRUTH_RGB = (255, 255, 255)        # ground-truth outline (evaluation views only)


def normalise(anomaly_map: np.ndarray, low: float, high: float) -> np.ndarray:
    """0 at the conforming level, 1 at the decision threshold (values above 1 are kept)."""
    return np.clip((anomaly_map - low) / max(high - low, 1e-6), 0.0, None)


def colorize(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """value (H, W) in [0, ∞) → RGB (H, W, 3) uint8 and alpha (H, W) float in [0, 1]."""
    v = np.clip(value / 1.4, 0.0, 1.0)              # full ramp reached at 1.4 × threshold
    rgb = np.stack([np.interp(v, _RAMP[:, 0], _RAMP[:, c]) for c in (1, 2, 3)], axis=-1)
    alpha = np.clip((value - 0.35) / 0.55, 0.0, 1.0) ** 1.2 * 0.82   # transparent where normal
    return rgb.astype(np.uint8), alpha


def overlay(image: Image.Image, anomaly_map: np.ndarray, low: float, threshold: float,
            contour: bool = True, truth: np.ndarray | None = None) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    value = normalise(anomaly_map, low, threshold)
    rgb, alpha = colorize(value)
    out = base * (1 - alpha[..., None]) + rgb.astype(np.float32) * alpha[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    if truth is not None and truth.any():
        cnts, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, TRUTH_RGB, 1, lineType=cv2.LINE_AA)
    if contour:
        region = (value >= 1.0).astype(np.uint8)
        if region.any():
            cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cnts, -1, CONTOUR_RGB, 2, lineType=cv2.LINE_AA)
    return Image.fromarray(out)


def heat_layer(anomaly_map: np.ndarray, low: float, threshold: float) -> Image.Image:
    """Standalone RGBA heat layer (for toggling the overlay in the browser)."""
    rgb, alpha = colorize(normalise(anomaly_map, low, threshold))
    return Image.fromarray(np.dstack([rgb, (alpha * 255).astype(np.uint8)]), "RGBA")


def to_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def to_jpeg(image: Image.Image, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()
