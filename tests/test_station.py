from PIL import Image

from inspection import station as st
from inspection.data import test_samples as list_test_samples
from inspection.inference import Inspection
from tests.synthetic import CATEGORY


def fake_inspection(score: float, threshold: float = 1.0, latency: float = 100.0) -> Inspection:
    image = Image.new("RGB", (32, 32), (90, 90, 90))
    return Inspection(CATEGORY, score, threshold, [], latency, image, Image.new("RGBA", (32, 32)))


def test_line_feeds_every_part_once_per_pass_then_reshuffles(dataset):
    line = st.Line(dataset, CATEGORY, seed=3)
    n = len(line.samples)
    first = [line.next().path for _ in range(n)]
    second = [line.next().path for _ in range(n)]
    assert sorted(first) == sorted(second) == sorted(s.path for s in list_test_samples(dataset, CATEGORY))
    assert first != second


def test_display_frame_is_a_centred_square():
    frame = st.display_frame(Image.new("RGB", (1200, 900)))
    assert frame.size == (640, 640)
    assert st.display_frame(Image.new("RGB", (300, 200))).size == (200, 200)   # never upscaled


def test_station_checks_verdicts_against_labels(dataset):
    station = st.Station(dataset, [CATEGORY])
    good = next(s for s in station.lines[CATEGORY].samples if s.label == 0)
    bad = next(s for s in station.lines[CATEGORY].samples if s.label == 1)
    station.add(CATEGORY, fake_inspection(0.5), "ligne", good)        # accepted, right
    station.add(CATEGORY, fake_inspection(1.5), "ligne", bad)         # rejected, right
    r = station.add(CATEGORY, fake_inspection(0.8), "ligne", bad)     # missed defect
    station.add(CATEGORY, fake_inspection(1.2, latency=300.0), "import")  # no label to check
    assert r.correct is False and r.truth["nok"] is True and r.truth["file"].startswith(f"{CATEGORY}/test/")
    c = station.snapshot(CATEGORY)["counters"]
    assert c["inspected"] == 4 and c["rejected"] == 2 and c["checked"] == 3
    assert c["confusion"] == {"tp": 1, "fp": 0, "tn": 1, "fn": 1}
    assert c["agreement"] == round(2 / 3, 4)
    assert c["reject_rate"] == 0.5


def test_history_is_bounded_and_old_records_are_released(dataset):
    station = st.Station(dataset, [CATEGORY])
    for i in range(st.HISTORY + 5):
        station.add(CATEGORY, fake_inspection(0.1 * i), "import")
    snap = station.snapshot(CATEGORY)
    assert len(snap["history"]) == st.HISTORY
    assert len(station.records) == st.HISTORY
    assert snap["history"][0]["part"] == 6 and snap["last"]["part"] == st.HISTORY + 5
    assert set(snap["last"]) >= {"frame", "heat", "regions", "latency_ms"}
    assert "frame" not in snap["history"][0]              # the light form for the chart and the conveyor


def test_reset_starts_a_new_shift(dataset):
    station = st.Station(dataset, [CATEGORY])
    station.add(CATEGORY, fake_inspection(2.0), "import")
    station.reset(CATEGORY)
    snap = station.snapshot(CATEGORY)
    assert snap["history"] == [] and snap["last"] is None and snap["counters"]["inspected"] == 0
    assert station.records == {}
    assert station.add(CATEGORY, fake_inspection(0.2), "import").part == 1


def test_station_without_dataset_has_no_line(tmp_path):
    station = st.Station(tmp_path / "missing", [CATEGORY])
    assert not station.has_line(CATEGORY)
    assert not st.Station(None, [CATEGORY]).has_line(CATEGORY)
