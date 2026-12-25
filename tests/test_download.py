import importlib.util
import io
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_mvtec.py"
spec = importlib.util.spec_from_file_location("download_mvtec", SCRIPT)
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def make_archive(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:xz") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return path


def test_license_must_be_accepted(capsys, tmp_path):
    assert dl.main(["--root", str(tmp_path)]) == 2
    assert "CC BY-NC-SA 4.0" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def test_extracts_a_category_archive(tmp_path):
    archive = make_archive(tmp_path / "screw.tar.xz", {"screw/train/good/000.png": b"png", "screw/test/good/000.png": b"png",
                                                        "screw/license.txt": b"CC BY-NC-SA 4.0"})
    root = tmp_path / "mvtec"
    dl.extract(archive, root, "screw")
    assert dl.present(root, "screw")
    assert not dl.present(root, "wood")


@pytest.mark.parametrize("name", ["../evil.txt", "wood/train/good/000.png", "/tmp/evil.txt"])
def test_refuses_entries_outside_the_category(tmp_path, name):
    archive = make_archive(tmp_path / "screw.tar.xz", {"screw/train/good/000.png": b"png", name: b"x"})
    with pytest.raises(RuntimeError, match="outside screw/"):
        dl.extract(archive, tmp_path / "mvtec", "screw")
    assert not (tmp_path / "evil.txt").exists()


def test_categories_already_present_are_skipped(tmp_path, monkeypatch, capsys):
    (tmp_path / "screw" / "train" / "good").mkdir(parents=True)
    (tmp_path / "screw" / "train" / "good" / "000.png").write_bytes(b"png")
    (tmp_path / "screw" / "test").mkdir()
    monkeypatch.setattr(dl, "download", lambda *a: pytest.fail("nothing should be downloaded"))
    assert dl.main(["--accept-license", "--root", str(tmp_path), "--categories", "screw"]) == 0
    assert "already present" in capsys.readouterr().out
