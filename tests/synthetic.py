"""Synthetic parts in the MVTec AD folder layout: smooth grey textures, defects are bright blobs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CATEGORY = "screw"            # any project category: the Inspector looks for models/<category>.pt
SIZE = 256
DEFECT = "scratch_head"


def texture(rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, (SIZE, SIZE)).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3.0)
    gray = 128 + smooth / smooth.std() * 14
    rgb = np.dstack([gray, gray * 0.98 + 3, gray * 0.95 + 6])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def blob(image: np.ndarray, rng: np.random.Generator, radius: int = 16) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = (int(v) for v in rng.integers(64, SIZE - 64, 2))
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)
    out = image.copy()
    out[mask > 0] = (250, 246, 240)
    return out, mask


def defective_image(seed: int) -> tuple[Image.Image, np.ndarray]:
    rng = np.random.default_rng(seed)
    image, mask = blob(texture(rng), rng)
    return Image.fromarray(image), mask


def make_dataset(root: Path, n_train: int = 28, n_good: int = 8, n_bad: int = 8, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    base = root / CATEGORY
    for folder in ("train/good", "test/good", f"test/{DEFECT}", f"ground_truth/{DEFECT}"):
        (base / folder).mkdir(parents=True, exist_ok=True)
    for i in range(n_train):
        Image.fromarray(texture(rng)).save(base / "train" / "good" / f"{i:03d}.png")
    for i in range(n_good):
        Image.fromarray(texture(rng)).save(base / "test" / "good" / f"{i:03d}.png")
    for i in range(n_bad):
        image, mask = blob(texture(rng), rng)
        Image.fromarray(image).save(base / "test" / DEFECT / f"{i:03d}.png")
        Image.fromarray(mask).save(base / "ground_truth" / DEFECT / f"{i:03d}_mask.png")
    return root
