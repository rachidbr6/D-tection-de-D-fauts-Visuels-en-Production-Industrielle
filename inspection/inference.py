"""Inspection service: loads the trained models and inspects one part at a time.

The verdict follows the calibrated threshold of the category; every pixel above that threshold
belongs to a *defect region*, returned with its bounding box, its share of the frame, its peak
intensity and its outline (SVG path in frame fractions, so a browser can draw it at any size).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .data import CATEGORIES, prepare, to_tensor
from .patchcore import Calibration, FeatureExtractor, PatchCore
from .render import heat_layer

#: Regions smaller than this share of the frame are merged into the verdict but not listed.
MIN_REGION_AREA = 0.0005


@dataclass
class Region:
    x: float          # bounding box, fractions of the frame
    y: float
    w: float
    h: float
    area: float       # share of the frame above the threshold
    peak: float       # highest anomaly value in the region, relative to the threshold
    path: str         # outline as an SVG path, coordinates in [0, 1]

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class Inspection:
    category: str
    score: float
    threshold: float
    regions: list[Region]
    latency_ms: float
    image: Image.Image = field(repr=False)
    heat: Image.Image = field(repr=False)

    @property
    def nok(self) -> bool:
        return self.score > self.threshold

    @property
    def ratio(self) -> float:
        return self.score / self.threshold


def outline_path(mask: np.ndarray) -> str:
    """Outer contours of a boolean mask → compact SVG path in frame fractions."""
    size = mask.shape[0]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = []
    for c in contours:
        c = cv2.approxPolyDP(c, 0.8, True).reshape(-1, 2)
        if len(c) < 3:
            continue
        pts = " ".join(f"{x / size:.4f} {y / size:.4f}" for x, y in c)
        parts.append(f"M{pts}Z")
    return "".join(parts)


def find_regions(anomaly_map: np.ndarray, threshold: float) -> list[Region]:
    """Connected areas of the anomaly map above the threshold, strongest first."""
    above = (anomaly_map > threshold).astype(np.uint8)
    if not above.any():
        return []
    size = anomaly_map.shape[0]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(above, connectivity=8)
    regions = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        component = labels == i
        regions.append(Region(x / size, y / size, w / size, h / size, float(area / anomaly_map.size),
                              float(anomaly_map[component].max() / threshold), outline_path(component)))
    regions.sort(key=lambda r: -r.peak)
    # Specks are not listed, but the strongest region always is: it carries the verdict.
    return regions[:1] + [r for r in regions[1:] if r.area >= MIN_REGION_AREA]


@dataclass
class LoadedModel:
    category: str
    image_size: int
    calibration: Calibration
    info: dict
    backend: str                                                    # "onnx" or "torch"
    predict: Callable[[torch.Tensor], tuple[np.ndarray, np.ndarray]] = field(repr=False)


def onnx_runtime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


class Inspector:
    """All available category models.

    PyTorch by default, with one frozen backbone shared by all categories. ``backend="onnx"`` runs
    the self-contained graphs written by ``scripts/export_onnx.py`` on ONNX Runtime instead (same
    scores); ``"auto"`` uses them when they are present and up to date.
    """

    def __init__(self, models_dir: str | Path = "models", device: str = "cpu", pretrained: bool = True,
                 extractor: FeatureExtractor | None = None, backend: str = "torch"):
        if backend not in ("auto", "onnx", "torch"):
            raise ValueError(f"backend must be auto, onnx or torch, not {backend!r}")
        self.models: dict[str, LoadedModel] = {}
        self._extractor = extractor
        for category in CATEGORIES:
            path = Path(models_dir) / f"{category}.pt"
            if path.exists():
                self.models[category] = self._load(category, path, device, pretrained, backend)
        self._lock = threading.Lock()   # one inspection at a time: stable latency, bounded memory

    def _load(self, category: str, path: Path, device: str, pretrained: bool, backend: str) -> LoadedModel:
        onnx_path = path.with_suffix(".onnx")
        fresh = onnx_path.exists() and onnx_path.stat().st_mtime >= path.stat().st_mtime
        if backend == "onnx" and not (fresh and onnx_runtime_available()):
            raise FileNotFoundError(f"{onnx_path} is missing, older than {path.name}, or onnxruntime is not installed")
        if backend != "torch" and fresh and onnx_runtime_available():
            import onnxruntime as ort

            state = torch.load(path, map_location="cpu", weights_only=True)
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])

            def predict(x: torch.Tensor, session=session):
                scores, maps = session.run(None, {"image": x.numpy()})
                return scores, maps

            return LoadedModel(category, state["image_size"], Calibration(**state["calibration"]), state["info"],
                               "onnx", predict)
        model = PatchCore.load(path, device, pretrained=pretrained, extractor=self._extractor)
        self._extractor = model.extractor
        return LoadedModel(category, model.image_size, model.calibration, model.info, "torch", model.predict)

    @property
    def categories(self) -> list[str]:
        return list(self.models)

    def inspect(self, category: str, image: Image.Image) -> Inspection:
        model = self.models[category]
        cal = model.calibration
        with self._lock:
            t0 = time.perf_counter()
            frame = prepare(image, model.image_size)
            scores, maps = model.predict(to_tensor(frame).unsqueeze(0))
            anomaly_map = maps[0]
            regions = find_regions(anomaly_map, cal.threshold)
            latency = (time.perf_counter() - t0) * 1000
        return Inspection(category, float(scores[0]), cal.threshold, regions, latency, frame,
                          heat_layer(anomaly_map, cal.display_low, cal.threshold))
