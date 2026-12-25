"""Inspection latency on this machine, for each backend available (PyTorch, ONNX Runtime).

    python scripts/latency.py          # writes reports/latency.json

Measured end to end, as the web station does it: preprocessing, model, defect regions.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspection.data import dataset_root, test_samples  # noqa: E402
from inspection.inference import Inspector, onnx_runtime_available  # noqa: E402


def cpu_name() -> str:
    if platform.system() == "Windows":
        import subprocess

        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def measure(inspector: Inspector, category: str, paths: list[Path], warmup: int = 3) -> dict:
    times = []
    for i, path in enumerate(paths):
        image = Image.open(path)
        image.load()
        result = inspector.inspect(category, image)
        if i >= warmup:
            times.append(result.latency_ms)
    return {"median_ms": round(statistics.median(times), 1), "p90_ms": round(float(np.percentile(times, 90)), 1),
            "images": len(times)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None)
    p.add_argument("--models", default="models")
    p.add_argument("--images", type=int, default=30)
    p.add_argument("--out", default="reports/latency.json")
    args = p.parse_args(argv)
    root = dataset_root(args.data)
    backends = ["torch"] + (["onnx"] if onnx_runtime_available() and list(Path(args.models).glob("*.onnx")) else [])
    result = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "cpu": cpu_name(), "threads": torch.get_num_threads(), "backends": {}}
    for backend in backends:
        inspector = Inspector(args.models, backend=backend)
        per_cat = {}
        for category in inspector.categories:
            paths = [s.path for s in test_samples(root, category)][: args.images + 3]
            per_cat[category] = measure(inspector, category, paths)
            print(f"{backend:5s} {category:10s} {per_cat[category]}")
        result["backends"][backend] = {"categories": per_cat,
                                       "median_ms": round(statistics.median(c["median_ms"] for c in per_cat.values()), 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print({b: v["median_ms"] for b, v in result["backends"].items()}, "ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
