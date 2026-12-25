import re

import numpy as np
import pytest
from PIL import Image

from inspection.inference import MIN_REGION_AREA, Inspector, find_regions, outline_path
from inspection.render import heat_layer, overlay
from tests.synthetic import CATEGORY, defective_image, texture


def disk(size, cx, cy, r, value):
    yy, xx = np.mgrid[:size, :size]
    return np.where((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r, value, 0.0)


def test_regions_are_listed_strongest_first():
    amap = np.full((100, 100), 0.5) + disk(100, 25, 25, 8, 1.0) + disk(100, 70, 60, 12, 2.0)
    regions = find_regions(amap, threshold=1.0)
    assert len(regions) == 2
    assert regions[0].peak == pytest.approx(2.5) and regions[1].peak == pytest.approx(1.5)
    big = regions[0]
    assert big.x == pytest.approx(0.58) and big.y == pytest.approx(0.48) and big.w == pytest.approx(0.25)
    assert big.area == pytest.approx(np.pi * 12 ** 2 / 100 ** 2, rel=0.08)


def test_specks_are_dropped_but_the_strongest_region_is_always_kept():
    amap = np.zeros((200, 200))
    amap[10, 10] = 5.0                     # one hot pixel: the strongest, kept
    amap[100, 100] = 2.0                   # another speck, below the minimum area: dropped
    amap += disk(200, 150, 150, 10, 1.5)   # a real region
    regions = find_regions(amap, threshold=1.0)
    assert regions[0].area < MIN_REGION_AREA and regions[0].peak == pytest.approx(5.0)
    assert len(regions) == 2 and regions[1].area > MIN_REGION_AREA


def test_nothing_above_the_threshold_means_no_region():
    assert find_regions(np.full((50, 50), 0.9), threshold=1.0) == []


def test_outline_is_an_svg_path_in_frame_fractions():
    mask = disk(64, 32, 32, 10, 1.0) > 0
    path = outline_path(mask)
    assert path.startswith("M") and path.endswith("Z")
    values = [float(v) for v in re.findall(r"[\d.]+", path)]
    assert values and all(0.0 <= v <= 1.0 for v in values)


def test_heat_layer_is_transparent_on_normal_texture_and_opaque_on_defects():
    amap = np.full((64, 64), 1.0) + disk(64, 32, 32, 8, 2.0)
    layer = np.asarray(heat_layer(amap, low=1.0, threshold=2.0))
    assert layer.shape == (64, 64, 4)
    assert layer[0, 0, 3] == 0 and layer[32, 32, 3] > 150


def test_overlay_draws_the_defect_outline():
    image = Image.new("RGB", (64, 64), (128, 128, 128))
    amap = disk(64, 32, 32, 12, 2.0)
    out = np.asarray(overlay(image, amap, low=0.0, threshold=1.0))
    cyan = (out[..., 0] < 80) & (out[..., 1] > 180) & (out[..., 2] > 180)
    assert cyan.any()
    assert (out[0, 0] == 128).all()


def test_inspector_flags_a_defect_and_locates_it(models_dir, extractor):
    inspector = Inspector(models_dir, pretrained=False, extractor=extractor)
    assert inspector.categories == [CATEGORY]
    image, mask = defective_image(seed=123)
    result = inspector.inspect(CATEGORY, image)
    assert result.nok and result.ratio > 1
    assert result.regions, "a defect must produce at least one region"
    r = result.regions[0]
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean() / mask.shape[1], ys.mean() / mask.shape[0]
    assert r.x <= cx <= r.x + r.w and r.y <= cy <= r.y + r.h
    assert result.heat.mode == "RGBA" and result.image.size == (256, 256)
    assert result.latency_ms > 0


def test_inspector_accepts_a_conforming_part(models_dir, extractor):
    inspector = Inspector(models_dir, pretrained=False, extractor=extractor)
    image = Image.fromarray(texture(np.random.default_rng(321)))
    result = inspector.inspect(CATEGORY, image)
    assert result.score < result.threshold * 1.15        # a few borderline parts are expected at 3 sigma


def test_inspector_validates_the_backend(models_dir):
    with pytest.raises(ValueError, match="backend"):
        Inspector(models_dir, backend="gpu")
    with pytest.raises(FileNotFoundError):
        Inspector(models_dir, pretrained=False, backend="onnx")      # no exported graph in this folder
