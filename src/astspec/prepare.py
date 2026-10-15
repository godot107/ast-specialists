"""Turn each raw dataset into one array of fixed-length 16 kHz mono clips plus an index.

Output per domain, in data/clips/<domain>/:
  audio.npy   (N, clip_s * 16000) float16, read back with mmap and allow_pickle=False
  index.csv   one row per clip: split, label (or labels), group (recording / machine / patient / site)

The split is decided here, from the group column, before anything is learned. Nothing downstream
re-splits.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF

from . import config


def to_16k_mono(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.ndim == 2:
        x = x[:, 0]                       # first channel; MIMII is an 8-mic array
    if sr != config.SR:
        x = AF.resample(torch.from_numpy(x), sr, config.SR).numpy()
    return x


def fit(x: np.ndarray, n: int, mode="pad") -> np.ndarray:
    """Cut or extend to n samples. 'pad' adds zeros at the end; 'repeat' tiles short sounds (lung cycles)."""
    if len(x) >= n:
        return x[:n]
    if mode == "repeat" and len(x) > 0:
        return np.tile(x, int(np.ceil(n / len(x))))[:n]
    return np.pad(x, (0, n - len(x)))


def save(domain: str, audio: list[np.ndarray], index: pd.DataFrame):
    d = config.CLIPS / domain
    d.mkdir(parents=True, exist_ok=True)
    out = np.empty((len(audio), len(audio[0])), np.float16)    # fill in place: np.stack would copy everything
    for i, x in enumerate(audio):
        out[i] = x
    np.save(d / "audio.npy", out, allow_pickle=False)
    index.to_csv(d / "index.csv", index=False)
    print(f"{domain}: {len(index)} clips")
    print(index.groupby("split").size().to_string())


def load(domain: str):
    d = config.CLIPS / domain
    return np.load(d / "audio.npy", mmap_mode="r", allow_pickle=False), pd.read_csv(d / "index.csv")


# ---------------------------------------------------------------- ESC-50
def esc50():
    root = config.RAW / "esc50" / "ESC-50-master"
    meta = pd.read_csv(root / "meta" / "esc50.csv")
    n = int(config.DOMAINS["esc50"]["clip_s"] * config.SR)
    audio = []
    for f in meta.filename:
        x, sr = sf.read(root / "audio" / f)
        audio.append(fit(to_16k_mono(x, sr), n))
    split = meta.fold.map({1: "train", 2: "train", 3: "train", 4: "val", 5: "test"})
    index = pd.DataFrame({"file": meta.filename, "split": split, "label": meta.target,
                          "label_name": meta.category, "group": meta.src_file, "fold": meta.fold})
    save("esc50", audio, index)


# ---------------------------------------------------------------- MIMII
def mimii(snrs=config.MIMII_SNRS):
    """Train/val machines at 6 dB only; the test machine (id_06) at every SNR for the noise sweep."""
    n = int(config.DOMAINS["mimii"]["clip_s"] * config.SR)
    split_of = {i: s for s, ids in config.MIMII_IDS.items() for i in ids}
    audio, rows = [], []
    for snr in snrs:
        for machine in config.MIMII_MACHINES:
            path = config.RAW / "mimii" / f"{snr}_{machine}.zip"
            if not path.exists():
                print(f"skip {path.name} (not downloaded)")
                continue
            with zipfile.ZipFile(path) as z:
                for m in sorted(z.namelist()):
                    if not m.endswith(".wav"):
                        continue
                    _, mid, cond, fname = m.split("/")[-4:]
                    split = split_of[mid]
                    if snr != "6_dB" and split != "test":
                        continue
                    x, sr = sf.read(io.BytesIO(z.read(m)))
                    audio.append(fit(to_16k_mono(x, sr), n).astype(np.float16))   # ~10k 10 s clips: 13 GB as float64
                    rows.append({"file": m, "snr": snr, "machine": machine, "group": f"{machine}/{mid}",
                                 "split": split, "label": int(cond == "abnormal")})
    save("mimii", audio, pd.DataFrame(rows))


# ---------------------------------------------------------------- Birds (BirdSet HSN)
def _bird_windows(events, length_s, clip_s, k=3):
    """Up to k clip_s windows centred on the recording's detected call events (BirdSet's event
    detection); recordings without events give their opening window."""
    starts = []
    for a, b in (events if events is not None else [])[: 4 * k]:
        s = max(0.0, min((a + b) / 2 - clip_s / 2, max(0.0, length_s - clip_s)))
        if all(abs(s - t) >= clip_s / 2 for t in starts):
            starts.append(s)
        if len(starts) == k:
            break
    return starts or [0.0]


def birds(val_share=0.15):
    """Train/val: Xeno-canto focal recordings, val drawn by recordist. Test: 5 s windows of the HSN
    field soundscapes, a recording setup the model never trains on."""
    root = config.RAW / "birds"
    tr = pd.read_parquet(root / "HSN_metadata_train.parquet")
    te = pd.read_parquet(root / "HSN_metadata_test_5s.parquet").reset_index()     # filepath is the index here
    classes = sorted(tr.ebird_code.unique())
    cid = {c: i for i, c in enumerate(classes)}
    clip_s = config.DOMAINS["birds"]["clip_s"]
    n = int(clip_s * config.SR)
    rng = np.random.default_rng(config.SEED)
    recordists = tr.recordist.unique()
    val_rec = set(rng.choice(recordists, int(len(recordists) * val_share), replace=False))
    audio, rows = [], []
    for r in tr.itertuples():
        path = root / "audio" / Path(r.filepath).name          # 263 rows carry a directory; the tars are flat
        info = sf.info(path)
        for s in _bird_windows(r.detected_events, info.duration, clip_s):
            x, sr = sf.read(path, start=int(s * info.samplerate), frames=int(clip_s * info.samplerate))
            audio.append(fit(to_16k_mono(x, sr), n))
            rows.append({"file": r.filepath, "start_s": s, "split": "val" if r.recordist in val_rec else "train",
                         "labels": str(cid[r.ebird_code]), "group": r.recordist})
    for r in te.itertuples():
        x, sr = sf.read(root / "audio" / r.filepath)
        audio.append(fit(to_16k_mono(x, sr), n))
        rows.append({"file": r.filepath, "start_s": r.start_time, "split": "test",
                     "labels": ";".join(str(cid[c]) for c in r.ebird_code_multilabel),
                     "group": "_".join(r.filepath.split("_")[:4])})      # one soundscape recording
    index = pd.DataFrame(rows)
    save("birds", audio, index)
    (config.CLIPS / "birds" / "classes.txt").write_text("\n".join(classes))


def multihot(labels: pd.Series, k: int) -> np.ndarray:
    y = np.zeros((len(labels), k), np.float32)
    for i, s in enumerate(labels.fillna("").astype(str)):
        for c in filter(None, s.split(";")):
            y[i, int(c)] = 1
    return y


# ---------------------------------------------------------------- ICBHI lung sounds
ICBHI_CLASSES = ["normal", "crackle", "wheeze", "both"]


def icbhi(shares=(0.6, 0.2, 0.2)):
    """One clip per annotated respiratory cycle, repeated to 8 s as in the AST-on-ICBHI literature.
    The split is by patient (60/20/20 of patients), drawn here. The challenge's official 60/40 file list
    is not in the Kaggle mirror, so scores are comparable in kind, not digit for digit, to papers."""
    root = config.RAW / "icbhi" / "Respiratory_Sound_Database" / "Respiratory_Sound_Database" / "audio_and_txt_files"
    n = int(config.DOMAINS["icbhi"]["clip_s"] * config.SR)
    wavs = sorted(root.glob("*.wav"))
    patients = sorted({w.name.split("_")[0] for w in wavs})
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(patients)
    cut = np.cumsum([int(round(s * len(order))) for s in shares[:-1]])
    split_of = {p: s for s, ps in zip(["train", "val", "test"], np.split(order, cut)) for p in ps}
    audio, rows = [], []
    for w in wavs:
        x, sr = sf.read(w)
        x = to_16k_mono(x, sr)
        ann = np.loadtxt(w.with_suffix(".txt"), ndmin=2)
        patient, _, location, mode, device = w.stem.split("_")
        for start, end, crackle, wheeze in ann:
            seg = x[int(start * config.SR): int(end * config.SR)]
            if len(seg) < config.SR // 10:                    # a handful of empty or sub-100 ms cycles
                continue
            audio.append(fit(seg, n, mode="repeat"))
            rows.append({"file": w.name, "start_s": start, "end_s": end, "split": split_of[patient],
                         "label": int(crackle) + 2 * int(wheeze), "group": patient,
                         "location": location, "device": device})
    save("icbhi", audio, pd.DataFrame(rows))
