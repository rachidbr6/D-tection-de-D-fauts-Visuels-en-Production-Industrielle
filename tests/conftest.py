"""Shared fixtures: a synthetic dataset in the MVTec AD layout and a small fitted model.

Nothing is downloaded: the backbone is a randomly initialised ResNet-18, and the "parts" are smooth
grey textures; defective parts carry a bright blob whose ground-truth mask is saved like MVTec's.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from inspection.data import fit_calibration_split, train_images
from inspection.patchcore import FeatureExtractor, PatchCore
from tests.synthetic import CATEGORY, SIZE, make_dataset


@pytest.fixture(scope="session")
def dataset(tmp_path_factory) -> Path:
    return make_dataset(tmp_path_factory.mktemp("mvtec"))


@pytest.fixture(scope="session")
def extractor() -> FeatureExtractor:
    torch.manual_seed(0)
    return FeatureExtractor("resnet18", pretrained=False)


@pytest.fixture(scope="session")
def model(dataset, extractor) -> PatchCore:
    fit, cal = fit_calibration_split(train_images(dataset, CATEGORY))
    m = PatchCore("resnet18", SIZE, coreset_ratio=0.02, extractor=extractor)
    m.fit(fit, log=lambda *_: None)
    m.calibrate(cal)
    return m


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory, model) -> Path:
    folder = tmp_path_factory.mktemp("models")
    model.save(folder / f"{CATEGORY}.pt", CATEGORY)
    return folder


@pytest.fixture(scope="session")
def reports_dir(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("reports")
    metrics = {"method": "PatchCore", "mean": {"image_auroc": 1.0, "pixel_auroc": 0.9},
               "categories": {CATEGORY: {"category": CATEGORY, "label": "Vis", "image_auroc": 1.0}}}
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (folder / "scores").mkdir()
    (folder / "scores" / f"{CATEGORY}.json").write_text(json.dumps(
        [{"file": "screw/test/good/000.png", "defect_type": "good", "label": 0, "score": 1.0, "nok": False}]),
        encoding="utf-8")
    return folder
