"""Download the MVTec AD categories inspected by the project (screw, metal_nut, cable, wood).

    python scripts/download_mvtec.py --accept-license                    # into ./data/mvtec
    python scripts/download_mvtec.py --accept-license --categories screw --root D:/mvtec

MVTec AD is published by MVTec Software GmbH under the Creative Commons BY-NC-SA 4.0 licence:
non-commercial use only, with attribution, derivatives shared under the same licence.
https://www.mvtec.com/company/research/datasets/mvtec-ad

Each category is a separate archive (165 to 505 MB) from the official download server. Archives are
extracted with tarfile's "data" filter, which rejects absolute paths, links leaving the target folder
and special files. Categories already present are skipped.
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

BASE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection"
CATEGORIES = ("screw", "metal_nut", "cable", "wood")
LICENSE = "CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)"


def present(root: Path, category: str) -> bool:
    return any((root / category / "train" / "good").glob("*.png")) and (root / category / "test").is_dir()


def download(url: str, target: Path) -> None:
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "defect-inspection-downloader/2.0"})
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, last, t0 = 0, -1, time.perf_counter()
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            step = int(done * 20 / total) if total else -1
            if step != last:
                last = step
                rate = done / max(time.perf_counter() - t0, 1e-6) / 1e6
                share = f"{done * 100 / total:5.1f} %" if total else f"{done / 1e6:7.1f} MB"
                print(f"\r  {target.name}: {share} ({rate:.1f} MB/s)", end="", flush=True)
    print()
    if total and done != total:
        partial.unlink(missing_ok=True)
        raise OSError(f"{url}: incomplete download ({done} of {total} bytes)")
    partial.replace(target)


def extract(archive: Path, root: Path, category: str) -> None:
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("This Python has no tarfile extraction filters: use Python 3.12, or 3.8.17+ / 3.11.4+")
    with tarfile.open(archive, "r:xz") as tar:
        outside = [m.name for m in tar.getmembers() if PurePosixPath(m.name).parts[:1] != (category,)]
        if outside:
            raise RuntimeError(f"{archive.name}: unexpected entries outside {category}/, e.g. {outside[0]}")
        tar.extractall(root, filter="data")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--accept-license", action="store_true",
                        help=f"confirm the non-commercial use of MVTec AD under {LICENSE}")
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("MVTEC_ROOT") or "data/mvtec"),
                        help="dataset folder (default: $MVTEC_ROOT, else data/mvtec)")
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    parser.add_argument("--keep-archives", action="store_true", help="keep the .tar.xz files after extraction")
    args = parser.parse_args(argv)

    if not args.accept_license:
        print(f"MVTec AD is licensed under {LICENSE}: non-commercial use only, with attribution.\n"
              "Run again with --accept-license to download it.", file=sys.stderr)
        return 2

    root: Path = args.root
    archives = root / "_archives"
    archives.mkdir(parents=True, exist_ok=True)
    for category in args.categories:
        if present(root, category):
            print(f"{category}: already present in {root / category}")
            continue
        archive = archives / f"{category}.tar.xz"
        if not archive.exists():
            print(f"{category}: downloading {BASE_URL}/{category}.tar.xz")
            download(f"{BASE_URL}/{category}.tar.xz", archive)
        print(f"{category}: extracting")
        extract(archive, root, category)
        n = sum(1 for _ in (root / category).rglob("*.png"))
        print(f"{category}: {n} images in {root / category}")
        if not args.keep_archives:
            archive.unlink()
    if not args.keep_archives and archives.exists() and not any(archives.iterdir()):
        archives.rmdir()
    print(f"\nDone. Images: MVTec AD, MVTec Software GmbH, {LICENSE}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
