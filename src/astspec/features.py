"""Fixed features for the two cheap methods: MFCC statistics and frozen-AST embeddings.

Both are computed once per domain and cached in data/embeddings as plain .npy (allow_pickle=False).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torchaudio

from . import config, models, prepare

_MFCC = torchaudio.transforms.MFCC(sample_rate=config.SR, n_mfcc=20,
                                   melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 64})


def mfcc_stats(audio: np.ndarray, batch=256) -> np.ndarray:
    """Mean and std over time of 20 MFCCs and their deltas: 80 numbers per clip."""
    out = []
    for i in range(0, len(audio), batch):
        x = torch.from_numpy(np.asarray(audio[i:i + batch], np.float32))
        m = _MFCC(x)                                            # (B, 20, T)
        d = torchaudio.functional.compute_deltas(m)
        out.append(torch.cat([m.mean(-1), m.std(-1), d.mean(-1), d.std(-1)], 1).numpy())
    return np.concatenate(out)


@torch.no_grad()
def ast_embeddings(audio: np.ndarray, clip_s: float, batch=16) -> np.ndarray:
    """Pooled [CLS]/[DIST] output of the AudioSet AST, frozen: the 'general model' representation."""
    model = models.build(clip_s, num_labels=1).audio_spectrogram_transformer.eval()
    out, t0 = [], time.time()
    for i in range(0, len(audio), batch):
        out.append(model(models.fbank(audio[i:i + batch], clip_s)).pooler_output.numpy())
        if (i // batch) % 50 == 0:
            print(f"  {i + batch:>6}/{len(audio)}  {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(out).astype(np.float32)


def cached(domain: str, kind: str) -> np.ndarray:
    path = config.EMB / f"{domain}_{kind}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    audio, _ = prepare.load(domain)
    clip_s = config.DOMAINS[domain]["clip_s"]
    feats = mfcc_stats(audio) if kind == "mfcc" else ast_embeddings(audio, clip_s)
    config.EMB.mkdir(parents=True, exist_ok=True)
    np.save(path, feats, allow_pickle=False)
    return feats
