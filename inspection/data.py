"""MVTec AD loading: file lists, image/mask preprocessing and the fit/calibration split.

Layout expected under the dataset root (as extracted from the official archives):

    <root>/<category>/train/good/*.png
    <root>/<category>/test/<defect_type>/*.png          (``good`` = conforming parts)
    <root>/<category>/ground_truth/<defect_type>/*_mask.png
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

#: Categories used by the project, with their French display names.
CATEGORIES: dict[str, str] = {
    "screw": "Vis",
    "metal_nut": "Écrou",
    "cable": "Câble",
    "wood": "Bois",
}

#: French names of the MVTec AD defect types of these categories.
DEFECT_LABELS: dict[str, str] = {
    "good": "Conforme",
    # screw
    "manipulated_front": "Pointe déformée",
    "scratch_head": "Rayure tête",
    "scratch_neck": "Rayure col",
    "thread_side": "Filet abîmé (côté)",
    "thread_top": "Filet abîmé (dessus)",
    # metal_nut
    "bent": "Déformé",
    "color": "Tache / couleur",
    "flip": "Pièce retournée",
    "scratch": "Rayure",
    # cable
    "bent_wire": "Fil tordu",
    "cable_swap": "Conducteurs inversés",
    "combined": "Défauts combinés",
    "cut_inner_insulation": "Isolant interne coupé",
    "cut_outer_insulation": "Isolant externe coupé",
    "missing_cable": "Conducteur manquant",
    "missing_wire": "Fil manquant",
    "poke_insulation": "Isolant percé",
    # wood
    "hole": "Trou",
    "liquid": "Tache de liquide",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RESIZE = 256          # images are resized to 256 px…
DEFAULT_SIZE = 256    # …and inspected full frame (a 224 px centre crop was evaluated too: see README)


def dataset_root(path: str | os.PathLike | None = None) -> Path:
    """Dataset root: explicit path, else $MVTEC_ROOT, else ./data/mvtec."""
    return Path(path or os.environ.get("MVTEC_ROOT") or "data/mvtec")


@dataclass(frozen=True)
class Sample:
    path: Path
    category: str
    defect_type: str          # "good" or an MVTec defect type
    mask_path: Path | None    # None for conforming parts

    @property
    def label(self) -> int:
        """1 = defective (NOK), 0 = conforming (OK)."""
        return 0 if self.defect_type == "good" else 1


def train_images(root: Path, category: str) -> list[Path]:
    files = sorted((root / category / "train" / "good").glob("*.png"))
    if not files:
        raise FileNotFoundError(
            f"No training images in {root / category / 'train' / 'good'}: "
            "run `python scripts/download_mvtec.py --accept-license` first."
        )
    return files


def test_samples(root: Path, category: str) -> list[Sample]:
    samples: list[Sample] = []
    for folder in sorted((root / category / "test").iterdir()):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.png")):
            mask = None
            if folder.name != "good":
                mask = root / category / "ground_truth" / folder.name / f"{path.stem}_mask.png"
            samples.append(Sample(path, category, folder.name, mask))
    if not samples:
        raise FileNotFoundError(f"No test images in {root / category / 'test'}")
    return samples


def fit_calibration_split(files: list[Path], calibration_ratio: float = 0.15, seed: int = 0):
    """Deterministic split of the conforming training images.

    The memory bank is built from the first part; the second part (never seen by the model)
    sets the decision threshold, so no defective image is used for tuning.
    """
    shuffled = list(files)
    random.Random(seed).shuffle(shuffled)
    n_cal = max(8, round(len(shuffled) * calibration_ratio))
    return sorted(shuffled[n_cal:]), sorted(shuffled[:n_cal])


def roi_fraction(size: int = DEFAULT_SIZE, resize: int = RESIZE) -> tuple[float, float, float, float]:
    """Inspected region as fractions (left, top, right, bottom) of the full frame."""
    margin = (resize - size) / 2 / resize
    return margin, margin, 1 - margin, 1 - margin


def _resize_crop(image: Image.Image, size: int, resize: int, resample) -> Image.Image:
    if image.size != (resize, resize):
        image = image.resize((resize, resize), resample)
    left = (resize - size) // 2
    return image.crop((left, left, left + size, left + size))


def load_rgb(path: str | os.PathLike, size: int = DEFAULT_SIZE, resize: int = RESIZE) -> Image.Image:
    """RGB image resized to ``resize`` px and centre-cropped to ``size`` px (MVTec images are square)."""
    return _resize_crop(Image.open(path).convert("RGB"), size, resize, Image.BICUBIC)


def prepare(image: Image.Image, size: int = DEFAULT_SIZE, resize: int = RESIZE) -> Image.Image:
    """Same preprocessing for an image already in memory (uploads)."""
    image = image.convert("RGB")
    w, h = image.size
    if w != h:                                   # centre-square first, like a fixed camera framing
        side = min(w, h)
        image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    return _resize_crop(image, size, resize, Image.BICUBIC)


def to_tensor(image: Image.Image) -> torch.Tensor:
    """PIL RGB → normalised float tensor (3, H, W)."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def load_mask(path: Path | None, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Ground-truth defect mask as a bool array (all False for conforming parts)."""
    if path is None:
        return np.zeros((size, size), bool)
    mask = _resize_crop(Image.open(path).convert("L"), size, RESIZE, Image.NEAREST)
    return np.asarray(mask) > 127


def batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]
