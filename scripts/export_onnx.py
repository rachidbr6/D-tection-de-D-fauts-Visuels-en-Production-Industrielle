"""Export the trained models to ONNX (backbone, nearest-neighbour search and smoothing in one graph).

    python scripts/export_onnx.py                  # every models/<category>.pt
    python scripts/export_onnx.py --categories screw

Each file is a self-contained inspection model for one product (backbone and memory bank, about
115 MB) that ONNX Runtime can run on another machine or language; the export is checked against
PyTorch. The web station uses them with INSPECTION_BACKEND=onnx.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspection.data import CATEGORIES  # noqa: E402
from inspection.patchcore import PatchCore  # noqa: E402


def export(pt: Path, check: bool = True) -> Path:
    model = PatchCore.load(pt)
    out = pt.with_suffix(".onnx")
    x = torch.randn(1, 3, model.image_size, model.image_size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model.scorer, (x,), str(out), input_names=["image"], output_names=["score", "map"],
                          opset_version=17, dynamo=False)
    if check:
        import onnxruntime as ort

        session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        score, anomaly_map = session.run(None, {"image": x.numpy()})
        ref_score, ref_map = model.predict(x)
        if not (np.allclose(score, ref_score, rtol=1e-4, atol=1e-4) and np.allclose(anomaly_map, ref_map, atol=1e-3)):
            out.unlink()
            raise RuntimeError(f"{out.name}: ONNX output differs from PyTorch")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="models")
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    args = p.parse_args(argv)
    done = 0
    for category in args.categories:
        pt = Path(args.models) / f"{category}.pt"
        if not pt.exists():
            print(f"{category}: no trained model ({pt}), skipped")
            continue
        t0 = time.perf_counter()
        out = export(pt)
        print(f"{category}: {out} ({out.stat().st_size / 1e6:.0f} MB, {time.perf_counter() - t0:.0f} s)")
        done += 1
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
