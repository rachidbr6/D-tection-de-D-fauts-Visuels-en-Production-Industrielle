import numpy as np
import pytest
import torch

from inspection.data import load_mask
from inspection.data import test_samples as list_test_samples
from inspection.metrics import image_auroc, pixel_auroc
from inspection.patchcore import FORMAT_VERSION, PatchCore, blur, greedy_coreset
from tests.synthetic import CATEGORY, SIZE


def test_coreset_picks_distinct_rows_that_cover_the_set():
    gen = torch.Generator().manual_seed(1)
    # Two dense clusters and a few outliers: a good coreset must reach the outliers.
    feats = torch.cat([torch.randn(500, 16, generator=gen) * 0.1, torch.randn(500, 16, generator=gen) * 0.1 + 5,
                       torch.randn(5, 16, generator=gen) * 0.1 + 20])
    idx = greedy_coreset(feats, 12, proj_dim=16)
    assert len(set(idx.tolist())) == 12
    chosen = feats[idx]
    # Every point is close to the selection (k-center covering radius), outliers included.
    radius = torch.cdist(feats, chosen).min(dim=1).values.max()
    random_radius = torch.cdist(feats, feats[torch.randperm(len(feats), generator=gen)[:12]]).min(dim=1).values.max()
    assert radius < random_radius
    assert any(i >= 1000 for i in idx.tolist())


def test_coreset_keeps_everything_when_asked_for_more():
    feats = torch.randn(10, 4)
    assert greedy_coreset(feats, 50).tolist() == list(range(10))


def test_blur_preserves_constant_maps():
    maps = torch.full((2, 32, 32), 3.0)
    assert torch.allclose(blur(maps, 2.0), maps, atol=1e-5)


def test_scores_separate_defective_parts(dataset, model):
    samples = list_test_samples(dataset, CATEGORY)
    scores, maps = model.predict_paths([s.path for s in samples])
    labels = np.array([s.label for s in samples])
    assert maps.shape == (len(samples), SIZE, SIZE)
    assert image_auroc(labels, scores) == 1.0
    masks = np.stack([load_mask(s.mask_path) for s in samples])
    assert pixel_auroc(masks, maps) > 0.9
    # Conforming test parts stay under the calibrated threshold, blobs exceed it.
    assert (scores[labels == 0] <= model.calibration.threshold).mean() >= 0.75
    assert (scores[labels == 1] > model.calibration.threshold).all()


def test_calibration_is_a_three_sigma_control_limit(model):
    cal = model.calibration
    scores = np.array(cal.scores)
    assert len(scores) >= 8
    assert cal.mean == pytest.approx(scores.mean())
    assert cal.std == pytest.approx(scores.std(ddof=1))
    assert cal.threshold == pytest.approx(cal.mean + 3 * cal.std)
    assert cal.display_low < cal.threshold


def test_memory_bank_is_a_subsample(model):
    info = model.info
    assert info["bank_size"] <= info["patches"]
    assert info["feature_dim"] == 128 + 256          # resnet18 layer2 + layer3
    assert info["grid"] == [SIZE // 8, SIZE // 8]


def test_save_and_load_give_the_same_scores(tmp_path, dataset, model, extractor):
    path = tmp_path / "m.pt"
    model.save(path, CATEGORY)
    loaded = PatchCore.load(path, pretrained=False, extractor=extractor)
    assert loaded.category == CATEGORY
    assert loaded.calibration == model.calibration
    files = [s.path for s in list_test_samples(dataset, CATEGORY)[:4]]
    a, _ = model.predict_paths(files)
    b, _ = loaded.predict_paths(files)
    # The bank is already float16-rounded in memory, so saving it in float16 loses nothing.
    np.testing.assert_allclose(a, b, rtol=1e-5)


def test_load_rejects_another_format(tmp_path, model):
    path = tmp_path / "old.pt"
    model.save(path, CATEGORY)
    state = torch.load(path, weights_only=True)
    state["format"] = FORMAT_VERSION - 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="unsupported model format"):
        PatchCore.load(path, pretrained=False)


def test_predict_requires_a_fitted_model(extractor):
    with pytest.raises(RuntimeError):
        PatchCore("resnet18", SIZE, extractor=extractor).predict(torch.zeros(1, 3, SIZE, SIZE))
