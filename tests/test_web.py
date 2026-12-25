import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from inspection.inference import Inspector
from inspection.web.app import create_app
from tests.synthetic import CATEGORY, defective_image


@pytest.fixture(scope="module")
def inspector(models_dir, extractor):
    return Inspector(models_dir, pretrained=False, extractor=extractor)


@pytest.fixture()
def client(inspector, dataset, models_dir, reports_dir):
    app = create_app(inspector=inspector, data_root=dataset, models_dir=models_dir, reports_dir=reports_dir)
    with TestClient(app) as c:
        yield c


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def test_health_and_status(client):
    assert client.get("/health").json()["models"] == [CATEGORY]
    status = client.get("/api/status").json()
    cats = {c["key"]: c for c in status["categories"]}
    assert set(cats) == {"screw", "metal_nut", "cable", "wood"}
    screw = cats[CATEGORY]
    assert screw["available"] and screw["line"] and screw["backend"] == "torch"
    assert screw["threshold"] == pytest.approx(screw["mean"] + 3 * screw["std"], abs=1e-3)
    assert screw["test_parts"] == 16
    assert not cats["wood"]["available"]
    assert "CC BY-NC-SA 4.0" in status["attribution"]


def test_line_inspects_test_parts_and_checks_them(client):
    seen = [client.post(f"/api/line/{CATEGORY}/next").json() for _ in range(4)]
    for r in seen:
        assert r["truth"] is not None and r["source"] == "ligne"
        assert r["correct"] == (r["truth"]["nok"] == r["nok"])
        assert r["frame"].endswith("frame.jpg") and isinstance(r["regions"], list)
    assert [r["part"] for r in seen] == [1, 2, 3, 4]
    snap = client.get(f"/api/station/{CATEGORY}").json()
    assert snap["counters"]["inspected"] == 4 and len(snap["history"]) == 4
    assert snap["last"]["id"] == seen[-1]["id"]


def test_uploaded_defect_is_rejected_with_its_images(client):
    image, _ = defective_image(seed=7)
    r = client.post(f"/api/inspect/{CATEGORY}", files={"file": ("piece.png", png_bytes(image), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["nok"] and body["truth"] is None and body["correct"] is None and body["regions"]
    for name, media in (("frame.jpg", "image/jpeg"), ("heat.png", "image/png"), ("thumb.jpg", "image/jpeg")):
        res = client.get(f"/api/records/{body['id']}/{name}")
        assert res.status_code == 200 and res.headers["content-type"] == media
    assert Image.open(io.BytesIO(client.get(body["heat"]).content)).mode == "RGBA"
    assert client.get(f"/api/records/{body['id']}").json()["score"] == body["score"]


def test_unreadable_upload_is_refused(client):
    r = client.post(f"/api/inspect/{CATEGORY}", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422 and "illisible" in r.json()["detail"]


def test_unknown_product_and_record(client):
    assert client.post("/api/line/wood/next").status_code == 404           # no model trained
    assert client.get("/api/station/bottle").status_code == 404
    assert client.get("/api/records/999999").status_code == 404
    assert client.get("/api/records/1/other.png").status_code == 404


def test_reset_clears_the_shift(client):
    client.post(f"/api/line/{CATEGORY}/next")
    snap = client.post(f"/api/station/{CATEGORY}/reset").json()
    assert snap["counters"]["inspected"] == 0 and snap["history"] == []


def test_report_combines_metrics_and_scores(client):
    report = client.get("/api/report").json()
    assert report["metrics"]["method"] == "PatchCore"
    assert report["scores"][CATEGORY][0] == {"score": 1.0, "label": 0, "type": "good"}
    assert report["latency"] is None and report["variants"] is None


def test_without_dataset_the_line_is_unavailable(inspector, models_dir, tmp_path):
    app = create_app(inspector=inspector, data_root=tmp_path / "none", models_dir=models_dir, reports_dir=tmp_path)
    with TestClient(app) as c:
        assert c.post(f"/api/line/{CATEGORY}/next").status_code == 409
        assert c.get("/api/report").status_code == 404
        cats = {x["key"]: x for x in c.get("/api/status").json()["categories"]}
        assert cats[CATEGORY]["available"] and not cats[CATEGORY]["line"]


def test_interface_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Contrôle visuel" in page.text
    assert client.get("/static/js/app.js").status_code == 200
