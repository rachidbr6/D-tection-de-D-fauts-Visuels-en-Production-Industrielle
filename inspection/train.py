"""Train, calibrate and evaluate one PatchCore model per category.

    python -m inspection.train                      # the four default categories
    python -m inspection.train --categories screw   # a single one

Writes models/<category>.pt, reports/metrics.json, reports/scores/<category>.json and a few
example overlays in reports/examples/.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import metrics as M
from .data import (CATEGORIES, DEFAULT_SIZE, DEFECT_LABELS, dataset_root, fit_calibration_split, load_mask, load_rgb,
                   test_samples, to_tensor, train_images)
from .patchcore import PatchCore
from .render import overlay


def measure_latency(model: PatchCore, paths: list[Path], n: int = 20) -> dict:
    """Median end-to-end latency (load + preprocess + score) for single images."""
    times = []
    for i, p in enumerate(paths[: n + 3]):
        t0 = time.perf_counter()
        model.predict(to_tensor(load_rgb(p, model.image_size)).unsqueeze(0))
        if i >= 3:                                   # skip warm-up iterations
            times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(statistics.median(times), 1), "p90_ms": round(float(np.percentile(times, 90)), 1),
            "threads": torch.get_num_threads(), "device": str(model.device)}


def save_examples(model: PatchCore, root: Path, category: str, samples, scores, maps, out: Path, k: int = 6) -> list[dict]:
    """Highest-scoring correct detection of each defect type + the most typical conforming part."""
    cal = model.calibration
    out.mkdir(parents=True, exist_ok=True)
    chosen = []
    by_type: dict[str, int] = {}
    for i in np.argsort(-scores):
        s = samples[i]
        if s.label == 1 and scores[i] > cal.threshold and s.defect_type not in by_type:
            by_type[s.defect_type] = i
    chosen.extend(list(by_type.values())[: k - 1])
    goods = [i for i, s in enumerate(samples) if s.label == 0]
    if goods:
        chosen.append(min(goods, key=lambda i: abs(scores[i] - cal.mean)))
    items = []
    for i in chosen:
        s = samples[i]
        image = load_rgb(s.path, model.image_size)
        name = f"{s.defect_type}_{s.path.stem}"
        image.save(out / f"{name}_image.png")
        overlay(image, maps[i], cal.display_low, cal.threshold).save(out / f"{name}_heat.png")
        items.append({"name": name, "defect_type": s.defect_type, "score": round(float(scores[i]), 4)})
    return items


def run_category(args, root: Path, category: str) -> dict:
    print(f"[{category}]")
    fit_files, cal_files = fit_calibration_split(train_images(root, category), args.calibration, args.seed)
    model = PatchCore(args.backbone, args.size, args.coreset, device=args.device)
    model.fit(fit_files, batch_size=args.batch, seed=args.seed)
    cal = model.calibrate(cal_files, k_sigma=args.k_sigma, batch_size=args.batch)
    print(f"  calibration: {len(cal_files)} parts, mean {cal.mean:.3f}, std {cal.std:.3f}, UCL {cal.threshold:.3f}")
    model.save(Path(args.models) / f"{category}.pt", category)

    samples = test_samples(root, category)
    t0 = time.perf_counter()
    scores, maps = model.predict_paths([s.path for s in samples], args.batch)
    eval_seconds = time.perf_counter() - t0
    labels = np.array([s.label for s in samples])
    masks = np.stack([load_mask(s.mask_path, args.size) for s in samples])

    result = {
        "category": category, "label": CATEGORIES.get(category, category),
        "train": {"fit_images": len(fit_files), "calibration_images": len(cal_files), **model.info},
        "test": {"images": len(samples), "good": int((labels == 0).sum()), "defective": int(labels.sum())},
        "image_auroc": round(M.image_auroc(labels, scores), 4),
        "pixel_auroc": round(M.pixel_auroc(masks, maps), 4),
        "threshold": {"rule": f"moyenne + {args.k_sigma:g}σ des pièces de calibration", "value": round(cal.threshold, 4),
                      "mean": round(cal.mean, 4), "std": round(cal.std, 4)},
        "at_threshold": M.decision_metrics(labels, scores, cal.threshold),
        "per_type": {k: {**v, "label": DEFECT_LABELS.get(k, k)} for k, v in
                     M.per_type_recall([s.defect_type for s in samples], scores, cal.threshold).items()},
        "roc": M.roc_points(labels, scores),
        "latency": measure_latency(model, [s.path for s in samples]),
        "eval_seconds": round(eval_seconds, 1),
    }
    print(f"  image AUROC {result['image_auroc']:.4f} | pixel AUROC {result['pixel_auroc']:.4f} | "
          f"acc {result['at_threshold']['accuracy']:.3f} | recall {result['at_threshold']['recall']:.3f} | "
          f"{result['latency']['median_ms']} ms/image")

    reports = Path(args.reports)
    (reports / "scores").mkdir(parents=True, exist_ok=True)
    per_image = [{"file": s.path.relative_to(root).as_posix(), "defect_type": s.defect_type, "label": s.label,
                  "score": round(float(sc), 4), "nok": bool(sc > cal.threshold)} for s, sc in zip(samples, scores)]
    (reports / "scores" / f"{category}.json").write_text(json.dumps(per_image, indent=1), encoding="utf-8")
    result["examples"] = save_examples(model, root, category, samples, scores, maps, reports / "examples" / category)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None, help="dataset root (default: $MVTEC_ROOT or data/mvtec)")
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument("--backbone", default="wide_resnet50_2", choices=["wide_resnet50_2", "resnet18"])
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help="inspected region in px (after resizing to 256)")
    p.add_argument("--coreset", type=float, default=0.01, help="fraction of patches kept in the memory bank")
    p.add_argument("--calibration", type=float, default=0.15, help="share of good training images kept for the threshold")
    p.add_argument("--k-sigma", type=float, default=3.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--models", default="models")
    p.add_argument("--reports", default="reports")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    root = dataset_root(args.data)
    results = [run_category(args, root, c) for c in args.categories]
    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": "PatchCore", "backbone": args.backbone, "image_size": args.size, "coreset_ratio": args.coreset,
        "dataset": "MVTec AD (CC BY-NC-SA 4.0)",
        "environment": {"torch": torch.__version__, "python": platform.python_version(), "cpu": platform.processor() or platform.machine()},
        "mean": {k: round(float(np.mean([r[k] for r in results])), 4) for k in ("image_auroc", "pixel_auroc")},
        "categories": {r["category"]: r for r in results},
    }
    summary["mean"].update({k: round(float(np.mean([r["at_threshold"][k] for r in results])), 4)
                            for k in ("accuracy", "precision", "recall", "f1")})
    out = Path(args.reports) / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("mean:", summary["mean"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
