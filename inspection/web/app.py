"""Web inspection station: REST API and interface.

    uvicorn inspection.web.app:app --port 8000

Configuration: MVTEC_ROOT (dataset, feeds the simulated line), MODELS_DIR (default ./models),
REPORTS_DIR (default ./reports), INSPECTION_BACKEND (torch, onnx or auto).
"""

from __future__ import annotations

import asyncio
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .. import __version__
from ..data import CATEGORIES, DEFECT_LABELS, dataset_root
from ..inference import Inspector
from ..station import Station

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
ATTRIBUTION = ("Images : MVTec AD, MVTec Software GmbH, licence CC BY-NC-SA 4.0 "
               "(Bergmann et al., CVPR 2019 et IJCV 2021).")


def create_app(inspector: Inspector | None = None, data_root: Path | None = None, models_dir: Path | None = None,
               reports_dir: Path | None = None) -> FastAPI:
    state: dict = {}
    models_dir = Path(models_dir or os.getenv("MODELS_DIR") or ROOT / "models")
    reports_dir = Path(reports_dir or os.getenv("REPORTS_DIR") or ROOT / "reports")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ins = inspector or await asyncio.to_thread(
            Inspector, models_dir, backend=os.getenv("INSPECTION_BACKEND", "torch"))
        root = data_root if data_root is not None else dataset_root()
        state["inspector"] = ins
        state["station"] = Station(root if root.exists() else None, ins.categories)
        yield

    app = FastAPI(title="Contrôle visuel des pièces", version=__version__, lifespan=lifespan,
                  description="Détection de défauts visuels par PatchCore, entraîné sur pièces conformes uniquement.")

    def model_or_404(category: str):
        ins: Inspector = state["inspector"]
        if category not in ins.models:
            raise HTTPException(404, f"Aucun modèle entraîné pour « {category} »")
        return ins.models[category]

    # -- status ------------------------------------------------------------------------------
    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "models": state["inspector"].categories}

    @app.get("/api/status")
    def status():
        ins: Inspector = state["inspector"]
        station: Station = state["station"]
        cats = []
        for key, label in CATEGORIES.items():
            m = ins.models.get(key)
            item = {"key": key, "label": label, "available": m is not None, "line": station.has_line(key) if m else False}
            if m:
                cal = m.calibration
                item.update({"threshold": round(cal.threshold, 4), "mean": round(cal.mean, 4), "std": round(cal.std, 4),
                             "k_sigma": cal.k_sigma, "backend": m.backend, "image_size": m.image_size,
                             "fit_images": m.info.get("fit_images"), "bank_size": m.info.get("bank_size"),
                             "test_parts": len(station.lines[key].samples) if station.has_line(key) else None})
            cats.append(item)
        return {"version": __version__, "categories": cats, "defect_labels": DEFECT_LABELS, "attribution": ATTRIBUTION}

    # -- inspection ----------------------------------------------------------------------------
    @app.post("/api/line/{category}/next")
    async def line_next(category: str):
        model_or_404(category)
        station: Station = state["station"]
        if not station.has_line(category):
            raise HTTPException(409, "Jeu de test MVTec AD introuvable : définir MVTEC_ROOT pour alimenter la ligne")
        sample = station.next_sample(category)

        def run():
            with Image.open(sample.path) as image:
                rgb = image.convert("RGB")
            return state["inspector"].inspect(category, rgb), rgb

        inspection, original = await asyncio.to_thread(run)
        record = await asyncio.to_thread(station.add, category, inspection, "ligne", sample, original)
        return record.as_dict()

    @app.post("/api/inspect/{category}")
    async def inspect_upload(category: str, file: UploadFile = File(...)):
        model_or_404(category)
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image trop lourde (15 Mo au plus)")
        try:
            image = Image.open(io.BytesIO(data))
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Image trop grande (40 mégapixels au plus)")
            image = image.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(422, "Fichier illisible : envoyer une image PNG, JPEG, BMP, TIFF ou WebP") from None
        inspection = await asyncio.to_thread(state["inspector"].inspect, category, image)
        record = await asyncio.to_thread(state["station"].add, category, inspection, "import", None, image)
        return record.as_dict()

    # -- station state -----------------------------------------------------------------------
    @app.get("/api/station/{category}")
    def station_state(category: str):
        model_or_404(category)
        return state["station"].snapshot(category)

    @app.post("/api/station/{category}/reset")
    def station_reset(category: str):
        model_or_404(category)
        state["station"].reset(category)
        return state["station"].snapshot(category)

    @app.get("/api/records/{record_id}")
    def record(record_id: int):
        r = state["station"].records.get(record_id)
        if r is None:
            raise HTTPException(404, "Pièce sortie de l'historique")
        return r.as_dict()

    @app.get("/api/records/{record_id}/{name}")
    def record_image(record_id: int, name: str):
        r = state["station"].records.get(record_id)
        files = {"frame.jpg": ("frame", "image/jpeg"), "heat.png": ("heat", "image/png"), "thumb.jpg": ("thumb", "image/jpeg")}
        if r is None or name not in files:
            raise HTTPException(404, "Image introuvable")
        attr, media = files[name]
        return Response(getattr(r, attr), media_type=media, headers={"Cache-Control": "max-age=3600, immutable"})

    # -- evaluation report -----------------------------------------------------------------------
    @app.get("/api/report")
    def report():
        metrics_path = reports_dir / "metrics.json"
        if not metrics_path.exists():
            raise HTTPException(404, "Aucun rapport : lancer python -m inspection.train")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        scores = {}
        for category in metrics.get("categories", {}):
            path = reports_dir / "scores" / f"{category}.json"
            if path.exists():
                scores[category] = [{"score": s["score"], "label": s["label"], "type": s["defect_type"]}
                                    for s in json.loads(path.read_text(encoding="utf-8"))]
        latency_path = reports_dir / "latency.json"
        latency = json.loads(latency_path.read_text(encoding="utf-8")) if latency_path.exists() else None
        variants_path = reports_dir / "variants.json"
        variants = json.loads(variants_path.read_text(encoding="utf-8")) if variants_path.exists() else None
        return {"metrics": metrics, "scores": scores, "latency": latency, "variants": variants,
                "attribution": ATTRIBUTION}

    # -- interface -------------------------------------------------------------------------------
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    if (reports_dir / "examples").exists():
        app.mount("/examples", StaticFiles(directory=reports_dir / "examples"), name="examples")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
