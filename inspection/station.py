"""Inspection station state: the simulated production line, the recent parts and the counters.

The line feeds the parts of the MVTec AD test set in a shuffled order (these images were never
used for training or for the threshold), so every verdict can be checked against its label.
"""

from __future__ import annotations

import io
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import Image

from .data import DEFECT_LABELS, Sample, test_samples
from .inference import Inspection

HISTORY = 60        # parts kept per product (control chart, conveyor, images)


class Line:
    """Parts of one product, in a random order that is reshuffled at every pass."""

    def __init__(self, root: Path, category: str, seed: int = 0):
        self.root = root
        self.samples = test_samples(root, category)
        self.seed = seed
        self.order: list[int] = []
        self.position = 0
        self._shuffle()

    def _shuffle(self) -> None:
        self.order = list(range(len(self.samples)))
        random.Random(self.seed).shuffle(self.order)
        self.seed += 1
        self.position = 0

    def next(self) -> Sample:
        if self.position >= len(self.order):
            self._shuffle()
        sample = self.samples[self.order[self.position]]
        self.position += 1
        return sample


def _jpeg(image: Image.Image, quality: int = 90, size: int | None = None) -> bytes:
    if size:
        image = image.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def display_frame(image: Image.Image, size: int = 640) -> Image.Image:
    """The camera view: same centre-square framing as the model input, at a sharper resolution."""
    image = image.convert("RGB")
    w, h = image.size
    side = min(w, h)
    image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    return image.resize((size, size), Image.LANCZOS) if side > size else image


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG", optimize=True)
    return buf.getvalue()


@dataclass
class Record:
    id: int
    category: str
    part: int
    source: str                      # "ligne" or "import"
    at: datetime
    inspection: Inspection = field(repr=False)
    truth: dict | None
    frame: bytes = field(repr=False)
    heat: bytes = field(repr=False)
    thumb: bytes = field(repr=False)

    @property
    def correct(self) -> bool | None:
        return None if self.truth is None else self.truth["nok"] == self.inspection.nok

    def as_dict(self, full: bool = True) -> dict:
        ins = self.inspection
        out = {
            "id": self.id, "category": self.category, "part": self.part, "source": self.source,
            "at": self.at.isoformat(timespec="seconds"),
            "score": round(ins.score, 4), "threshold": round(ins.threshold, 4), "ratio": round(ins.ratio, 4),
            "nok": ins.nok, "truth": self.truth, "correct": self.correct,
            "thumb": f"/api/records/{self.id}/thumb.jpg",
        }
        if full:
            out.update({"regions": [r.as_dict() for r in ins.regions], "latency_ms": round(ins.latency_ms, 1),
                        "frame": f"/api/records/{self.id}/frame.jpg", "heat": f"/api/records/{self.id}/heat.png"})
        return out


class Counters:
    def __init__(self):
        self.inspected = 0
        self.rejected = 0
        self.checked = 0             # parts with a known label (from the line)
        self.confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        self.latencies: deque[float] = deque(maxlen=200)

    def add(self, record: Record) -> None:
        self.inspected += 1
        self.rejected += int(record.inspection.nok)
        self.latencies.append(record.inspection.latency_ms)
        if record.truth is not None:
            self.checked += 1
            key = ("t" if record.correct else "f") + ("p" if record.inspection.nok else "n")
            self.confusion[key] += 1

    def as_dict(self) -> dict:
        lat = sorted(self.latencies)
        c = self.confusion
        return {
            "inspected": self.inspected, "rejected": self.rejected,
            "reject_rate": round(self.rejected / self.inspected, 4) if self.inspected else None,
            "checked": self.checked, "confusion": dict(c),
            "agreement": round((c["tp"] + c["tn"]) / self.checked, 4) if self.checked else None,
            "latency_median_ms": round(lat[len(lat) // 2], 1) if lat else None,
        }


class Station:
    def __init__(self, data_root: Path | None, categories: list[str], seed: int = 0):
        self.lock = threading.Lock()
        self.lines: dict[str, Line] = {}
        for category in categories:
            try:
                self.lines[category] = Line(data_root, category, seed) if data_root else None
            except (FileNotFoundError, OSError):
                self.lines[category] = None
        self.history: dict[str, deque[Record]] = {c: deque(maxlen=HISTORY) for c in categories}
        self.counters: dict[str, Counters] = {c: Counters() for c in categories}
        self.records: dict[int, Record] = {}
        self.parts: dict[str, int] = {c: 0 for c in categories}
        self.next_id = 1

    def has_line(self, category: str) -> bool:
        return self.lines.get(category) is not None

    def next_sample(self, category: str) -> Sample:
        with self.lock:
            return self.lines[category].next()

    def add(self, category: str, inspection: Inspection, source: str, sample: Sample | None = None,
            original: Image.Image | None = None) -> Record:
        truth = None
        if sample is not None:
            truth = {"defect_type": sample.defect_type, "label": DEFECT_LABELS.get(sample.defect_type, sample.defect_type),
                     "nok": sample.label == 1, "file": sample.path.relative_to(self.lines[category].root).as_posix()}
        view = display_frame(original) if original is not None else inspection.image
        frame, heat, thumb = _jpeg(view, 88), _png(inspection.heat), _jpeg(view, 85, 112)
        with self.lock:
            self.parts[category] += 1
            record = Record(self.next_id, category, self.parts[category], source, datetime.now(), inspection, truth,
                            frame, heat, thumb)
            self.next_id += 1
            history = self.history[category]
            if len(history) == history.maxlen:
                self.records.pop(history[0].id, None)
            history.append(record)
            self.records[record.id] = record
            self.counters[category].add(record)
            return record

    def snapshot(self, category: str) -> dict:
        with self.lock:
            history = list(self.history[category])
            return {"category": category, "counters": self.counters[category].as_dict(),
                    "history": [r.as_dict(full=False) for r in history],
                    "last": history[-1].as_dict() if history else None,
                    "line": self.has_line(category)}

    def reset(self, category: str) -> None:
        with self.lock:
            for record in self.history[category]:
                self.records.pop(record.id, None)
            self.history[category].clear()
            self.counters[category] = Counters()
            self.parts[category] = 0
