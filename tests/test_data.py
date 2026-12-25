from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from inspection import data
from tests.synthetic import CATEGORY, DEFECT


def test_split_is_deterministic_disjoint_and_complete(dataset):
    files = data.train_images(dataset, CATEGORY)
    fit, cal = data.fit_calibration_split(files)
    assert (fit, cal) == data.fit_calibration_split(files)
    assert not set(fit) & set(cal)
    assert sorted(fit + cal) == sorted(files)
    assert len(cal) >= 8                       # enough parts to estimate a standard deviation


def test_split_changes_with_the_seed(dataset):
    files = data.train_images(dataset, CATEGORY)
    assert data.fit_calibration_split(files, seed=0)[1] != data.fit_calibration_split(files, seed=1)[1]


def test_test_samples_carry_labels_and_masks(dataset):
    samples = data.test_samples(dataset, CATEGORY)
    good = [s for s in samples if s.defect_type == "good"]
    bad = [s for s in samples if s.defect_type == DEFECT]
    assert len(good) + len(bad) == len(samples)
    assert all(s.label == 0 and s.mask_path is None for s in good)
    assert all(s.label == 1 and s.mask_path.exists() for s in bad)


def test_missing_training_images_point_to_the_download_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_mvtec"):
        data.train_images(tmp_path, CATEGORY)


def test_dataset_root_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MVTEC_ROOT", str(tmp_path))
    assert data.dataset_root() == tmp_path
    assert data.dataset_root("elsewhere") == Path("elsewhere")
    monkeypatch.delenv("MVTEC_ROOT")
    assert data.dataset_root() == Path("data/mvtec")


def test_prepare_centre_crops_like_a_fixed_camera():
    wide = Image.new("RGB", (400, 200), (0, 0, 0))
    wide.paste((255, 255, 255), (100, 0, 300, 200))           # the white square is the centre of the frame
    out = data.prepare(wide)
    assert out.size == (data.DEFAULT_SIZE, data.DEFAULT_SIZE)
    assert np.asarray(out).min() > 200


def test_crop_variant_keeps_the_centre():
    image = Image.new("RGB", (256, 256), (10, 20, 30))
    assert data.prepare(image, size=224).size == (224, 224)
    left, top, right, bottom = data.roi_fraction(224)
    assert left == pytest.approx(16 / 256) and right == pytest.approx(240 / 256) and top == left and bottom == right


def test_to_tensor_normalises_with_imagenet_statistics():
    image = Image.new("RGB", (8, 8), (124, 116, 104))         # ≈ ImageNet mean colour
    x = data.to_tensor(image)
    assert x.shape == (3, 8, 8) and x.dtype == torch.float32
    assert x.abs().max() < 0.02


def test_masks(dataset):
    sample = next(s for s in data.test_samples(dataset, CATEGORY) if s.label == 1)
    mask = data.load_mask(sample.mask_path)
    assert mask.dtype == bool and mask.shape == (256, 256) and 0 < mask.mean() < 0.1
    assert not data.load_mask(None).any()


def test_every_category_has_french_labels_for_its_defects():
    assert set(data.CATEGORIES) == {"screw", "metal_nut", "cable", "wood"}
    assert all(label and label[0].isupper() for label in data.DEFECT_LABELS.values())
