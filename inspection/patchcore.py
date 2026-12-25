"""PatchCore (Roth et al., CVPR 2022) for visual defect detection.

Only conforming parts are needed to train: the model keeps a *memory bank* of local feature
patches of good parts; at inspection time every patch of the image is compared with its nearest
neighbour in the bank. Far from everything known → anomalous. This yields both an image-level
score (OK / NOK decision) and a heatmap that localises the defect.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import DEFAULT_SIZE, batches, load_rgb, to_tensor

FORMAT_VERSION = 2


# ----------------------------------------------------------------------------------------------
# Feature extractor
# ----------------------------------------------------------------------------------------------
class FeatureExtractor(nn.Module):
    """Pretrained ResNet trunk → locally aggregated mid-level patch features.

    Layer 2 (stride 8) and layer 3 (stride 16) are pooled over a 3×3 neighbourhood, layer 3 is
    upsampled to the layer-2 grid and both are concatenated: (B, C2 + C3, H/8, W/8).
    """

    def __init__(self, backbone: str = "wide_resnet50_2", pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        constructors = {
            "wide_resnet50_2": (models.wide_resnet50_2, "Wide_ResNet50_2_Weights"),
            "resnet18": (models.resnet18, "ResNet18_Weights"),
        }
        if backbone not in constructors:
            raise ValueError(f"Unknown backbone {backbone!r}; choose from {sorted(constructors)}")
        build, weights_name = constructors[backbone]
        weights = getattr(models, weights_name).IMAGENET1K_V1 if pretrained else None
        net = build(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.backbone = backbone
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def dim(self) -> int:
        return self.layer2[-1].conv1.in_channels + self.layer3[-1].conv1.in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2 = self.layer2(self.layer1(self.stem(x)))
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)


# ----------------------------------------------------------------------------------------------
# Coreset selection
# ----------------------------------------------------------------------------------------------
def greedy_coreset(features: torch.Tensor, n_select: int, proj_dim: int = 128, seed: int = 0,
                   chunk: int = 65536) -> torch.Tensor:
    """Greedy k-center selection on a random projection (Johnson–Lindenstrauss).

    Returns the indices of ``n_select`` rows that cover the feature set as evenly as possible.
    """
    n = features.shape[0]
    if n_select >= n:
        return torch.arange(n)
    gen = torch.Generator().manual_seed(seed)
    proj = torch.randn(features.shape[1], proj_dim, generator=gen) / math.sqrt(proj_dim)
    z = torch.empty(n, proj_dim)
    for start in range(0, n, chunk):
        z[start:start + chunk] = features[start:start + chunk].float() @ proj
    first = int(torch.randint(n, (1,), generator=gen))
    selected = [first]
    min_dist = ((z - z[first]) ** 2).sum(1)
    for _ in range(n_select - 1):
        i = int(torch.argmax(min_dist))
        selected.append(i)
        min_dist = torch.minimum(min_dist, ((z - z[i]) ** 2).sum(1))
    return torch.tensor(selected)


def gaussian_kernel1d(sigma: float) -> torch.Tensor:
    radius = int(4 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def blur(maps: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    """Separable Gaussian blur of (B, H, W) maps with reflect padding."""
    k = gaussian_kernel1d(sigma).to(maps)
    r = k.numel() // 2
    x = maps.unsqueeze(1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x.squeeze(1)


# ----------------------------------------------------------------------------------------------
# Scoring head (kept separate so it can be exported to ONNX with the bank as a constant)
# ----------------------------------------------------------------------------------------------
class Scorer(nn.Module):
    def __init__(self, extractor: FeatureExtractor, bank: torch.Tensor, image_size: int, sigma: float = 4.0):
        super().__init__()
        self.extractor = extractor
        self.register_buffer("bank", bank.float())
        self.register_buffer("bank_sq", (bank.float() ** 2).sum(1))
        self.register_buffer("kernel", gaussian_kernel1d(sigma))
        self.image_size = image_size

    def forward(self, x: torch.Tensor):
        feats = self.extractor(x)                                   # (B, D, h, w)
        b, d, h, w = feats.shape
        patches = feats.permute(0, 2, 3, 1).reshape(b * h * w, d)
        # Squared Euclidean distance to every bank entry, written with matmuls (ONNX friendly).
        dist2 = (patches ** 2).sum(1, keepdim=True) - 2.0 * patches @ self.bank.T + self.bank_sq
        nearest = torch.sqrt(torch.clamp(dist2.min(dim=1).values, min=0.0))
        patch_scores = nearest.reshape(b, 1, h, w)
        maps = F.interpolate(patch_scores, size=(self.image_size, self.image_size), mode="bilinear",
                             align_corners=False)
        r = self.kernel.numel() // 2
        maps = F.conv2d(F.pad(maps, (r, r, 0, 0), mode="reflect"), self.kernel.view(1, 1, 1, -1))
        maps = F.conv2d(F.pad(maps, (0, 0, r, r), mode="reflect"), self.kernel.view(1, 1, -1, 1))
        maps = maps.squeeze(1)
        scores = maps.flatten(1).max(dim=1).values
        return scores, maps


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
@dataclass
class Calibration:
    """Decision threshold learned from conforming parts that the memory bank never saw."""

    scores: list[float] = field(default_factory=list)
    mean: float = 0.0
    std: float = 0.0
    threshold: float = 0.0          # UCL = mean + k·std (control-chart rule)
    k_sigma: float = 3.0
    display_low: float = 0.0        # heatmap colour scale: transparent below, hot at threshold

    @classmethod
    def from_scores(cls, scores: np.ndarray, pixel_values: np.ndarray, k_sigma: float = 3.0):
        mean, std = float(scores.mean()), float(scores.std(ddof=1))
        return cls(scores=[float(s) for s in scores], mean=mean, std=std,
                   threshold=mean + k_sigma * std, k_sigma=k_sigma,
                   display_low=float(np.percentile(pixel_values, 50)))


class PatchCore:
    def __init__(self, backbone: str = "wide_resnet50_2", image_size: int = DEFAULT_SIZE,
                 coreset_ratio: float = 0.01, sigma: float = 4.0, device: str = "cpu",
                 pretrained: bool = True, extractor: FeatureExtractor | None = None):
        self.backbone_name = backbone
        self.image_size = image_size
        self.coreset_ratio = coreset_ratio
        self.sigma = sigma
        self.device = torch.device(device)
        # Several categories can share one backbone (same pretrained weights, frozen).
        self.extractor = extractor or FeatureExtractor(backbone, pretrained=pretrained).to(self.device)
        self.scorer: Scorer | None = None
        self.calibration = Calibration()
        self.info: dict = {}

    # -- training ------------------------------------------------------------------------------
    @torch.inference_mode()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        return self.extractor(images.to(self.device))

    @torch.inference_mode()
    def fit(self, paths: list[Path], batch_size: int = 8, seed: int = 0, log=print) -> None:
        t0 = time.perf_counter()
        probe = self.extract(to_tensor(load_rgb(paths[0], self.image_size)).unsqueeze(0))
        _, d, h, w = probe.shape
        feats = torch.empty(len(paths) * h * w, d, dtype=torch.float16)
        row = 0
        for chunk in batches(paths, batch_size):
            x = torch.stack([to_tensor(load_rgb(p, self.image_size)) for p in chunk])
            f = self.extract(x).permute(0, 2, 3, 1).reshape(-1, d).cpu().half()
            feats[row:row + f.shape[0]] = f
            row += f.shape[0]
        t_feat = time.perf_counter() - t0
        n_select = max(256, int(len(feats) * self.coreset_ratio))
        idx = greedy_coreset(feats, n_select, seed=seed)
        bank = feats[idx].float()
        self.scorer = Scorer(self.extractor, bank, self.image_size, self.sigma).to(self.device).eval()
        self.info = {
            "fit_images": len(paths), "patches": int(len(feats)), "bank_size": int(len(bank)),
            "feature_dim": int(d), "grid": [int(h), int(w)],
            "feature_seconds": round(t_feat, 1), "total_seconds": round(time.perf_counter() - t0, 1),
        }
        log(f"  memory bank {len(bank)} / {len(feats)} patches, {self.info['total_seconds']} s")

    @torch.inference_mode()
    def calibrate(self, paths: list[Path], k_sigma: float = 3.0, batch_size: int = 8) -> Calibration:
        scores, maps = self.predict_paths(paths, batch_size)
        self.calibration = Calibration.from_scores(scores, maps.reshape(-1), k_sigma)
        return self.calibration

    # -- inference -----------------------------------------------------------------------------
    @torch.inference_mode()
    def predict(self, images: torch.Tensor):
        """images: (B, 3, S, S) normalised → (scores (B,), maps (B, S, S)) as numpy arrays."""
        if self.scorer is None:
            raise RuntimeError("Model is not fitted")
        scores, maps = self.scorer(images.to(self.device))
        return scores.cpu().numpy(), maps.cpu().numpy()

    def predict_paths(self, paths: list[Path], batch_size: int = 8):
        all_scores, all_maps = [], []
        for chunk in batches(paths, batch_size):
            x = torch.stack([to_tensor(load_rgb(p, self.image_size)) for p in chunk])
            s, m = self.predict(x)
            all_scores.append(s)
            all_maps.append(m)
        return np.concatenate(all_scores), np.concatenate(all_maps)

    # -- persistence ---------------------------------------------------------------------------
    def save(self, path: str | Path, category: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format": FORMAT_VERSION, "category": category, "backbone": self.backbone_name,
            "image_size": self.image_size, "coreset_ratio": self.coreset_ratio, "sigma": self.sigma,
            "bank": self.scorer.bank.half().cpu(), "calibration": asdict(self.calibration), "info": self.info,
        }, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu", pretrained: bool = True,
             extractor: FeatureExtractor | None = None) -> "PatchCore":
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported model format {state.get('format')}")
        if extractor is not None and extractor.backbone != state["backbone"]:
            extractor = None
        model = cls(state["backbone"], state["image_size"], state["coreset_ratio"], state["sigma"], device,
                    pretrained=pretrained, extractor=extractor)
        model.scorer = Scorer(model.extractor, state["bank"].float(), model.image_size, model.sigma).to(model.device).eval()
        model.calibration = Calibration(**state["calibration"])
        model.info = state["info"]
        model.category = state["category"]
        return model
