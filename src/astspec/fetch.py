"""Download the four datasets into data/raw. Standard library only, so it runs before the venv exists.

Archives are checked against their published size, written as .part and renamed only when complete,
and skipped if already present. MIMII zips (~100 GB in total) are never extracted: `prepare` reads
the wav members straight out of the zip and keeps channel 0 only.
"""
from __future__ import annotations

import http.client
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

from . import config

UA = {"User-Agent": "ast-specialists/0.1 (research; github.com/godot107)"}


def download(url: str, dest: Path, size: int | None = None, retries: int = 500) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        print(f"have {dest.name}")
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"get  {dest.name} ({size / 1e9:.2f} GB)" if size else f"get  {dest.name}", flush=True)
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            break
        headers = {**UA, "Range": f"bytes={have}-"} if have else UA
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and r.status != 206:          # server ignored the range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 22)
            if size is None:
                break
        except (OSError, http.client.HTTPException) as e:   # Zenodo drops long connections; resume
            print(f"     {dest.name}: {e}; resuming at {part.stat().st_size / 1e9:.2f} GB", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    if size is not None and part.stat().st_size != size:
        raise IOError(f"{dest.name}: got {part.stat().st_size} bytes, expected {size}")
    part.rename(dest)
    return dest


def _safe_unzip(path: Path, out: Path):
    with zipfile.ZipFile(path) as z:
        for m in z.namelist():
            if m.startswith("/") or ".." in Path(m).parts:
                raise ValueError(f"unsafe path in {path.name}: {m}")
        z.extractall(out)


def esc50():
    d = config.RAW / "esc50"
    z = download(config.ESC50_URL, d / "esc50.zip")
    if not (d / "ESC-50-master").exists():
        _safe_unzip(z, d)


def mimii(snrs=config.MIMII_SNRS, machines=config.MIMII_MACHINES):
    with urllib.request.urlopen(urllib.request.Request(config.MIMII_RECORD, headers=UA), timeout=60) as r:
        files = {f["key"]: f for f in json.load(r)["files"]}
    for snr in snrs:
        for m in machines:
            f = files[f"{snr}_{m}.zip"]
            download(f["links"]["self"], config.RAW / "mimii" / f["key"], f["size"])


def icbhi():
    d = config.RAW / "icbhi"
    if any(d.rglob("*.wav")):
        print("have icbhi")
        return
    kaggle = shutil.which("kaggle") or str(Path(sys.executable).with_name("kaggle"))
    subprocess.run([kaggle, "datasets", "download", config.ICBHI_KAGGLE, "-p", str(d), "--unzip"], check=True)


def birds():
    d = config.RAW / "birds"
    for name in config.BIRDSET_FILES:
        p = download(f"{config.BIRDSET_BASE}/{name}", d / name)
        if name.endswith(".tar.gz") and not (d / (name + ".done")).exists():
            with tarfile.open(p) as t:
                t.extractall(d / "audio", filter="data")
            (d / (name + ".done")).touch()


FETCH = {"esc50": esc50, "mimii": mimii, "icbhi": icbhi, "birds": birds}

if __name__ == "__main__":
    for name in sys.argv[1:] or FETCH:
        FETCH[name]()
