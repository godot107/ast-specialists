"""The AST front end and model builder shared by every domain.

The AudioSet checkpoint expects 1024 frames (10.24 s). Shorter domains (ESC-50 and birds at 5 s,
lung cycles at 8 s) would waste most of the compute on padding, so, as in the AST paper, we cut the
time axis of the learned position embeddings to the domain's frame count instead of padding.
Patches are laid out frequency-major (12 frequency rows x T time columns), so the cut keeps the first
T columns of each row.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification

from . import config

WIN, HOP = 400, 160    # kaldi fbank: 25 ms window, 10 ms hop at 16 kHz


def n_frames(clip_s: float) -> int:
    """Frames the fbank yields for a clip, so nothing is padded or dropped."""
    return 1 + (int(round(clip_s * config.SR)) - WIN) // HOP


@lru_cache(maxsize=None)
def extractor(clip_s: float) -> ASTFeatureExtractor:
    return ASTFeatureExtractor.from_pretrained(config.BASE_MODEL, max_length=n_frames(clip_s))


def fbank(batch: np.ndarray, clip_s: float) -> torch.Tensor:
    """(B, samples) float audio -> (B, frames, 128) normalised log-mel, as the checkpoint was trained."""
    return extractor(clip_s)([np.asarray(x, np.float32) for x in batch], sampling_rate=config.SR,
                             return_tensors="pt").input_values


def _grid(cfg: ASTConfig):
    f = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    t = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
    return f, t


def crop_position_embeddings(pe: torch.Tensor, src: ASTConfig, dst: ASTConfig) -> torch.Tensor:
    f, t_src = _grid(src)
    f2, t_dst = _grid(dst)
    assert f == f2 and t_dst <= t_src, "only the time axis can be cut"
    head, grid = pe[:, :2], pe[:, 2:].reshape(1, f, t_src, -1)     # [CLS], [DIST] tokens, then patches
    return torch.cat([head, grid[:, :, :t_dst].reshape(1, f * t_dst, -1)], dim=1)


def _config(clip_s: float, num_labels: int) -> ASTConfig:
    return ASTConfig.from_pretrained(config.BASE_MODEL, max_length=n_frames(clip_s),
                                     id2label={i: str(i) for i in range(num_labels)},
                                     label2id={str(i): i for i in range(num_labels)})


def build(clip_s: float, num_labels: int) -> ASTForAudioClassification:
    """AudioSet-pretrained AST for clips of clip_s seconds, with a fresh num_labels head."""
    src = ASTConfig.from_pretrained(config.BASE_MODEL)
    dst = _config(clip_s, num_labels)
    pretrained = ASTForAudioClassification.from_pretrained(config.BASE_MODEL).state_dict()
    model = ASTForAudioClassification(dst)
    key = "audio_spectrogram_transformer.embeddings.position_embeddings"
    pretrained[key] = crop_position_embeddings(pretrained[key], src, dst)
    head = {k for k in pretrained if k.startswith("classifier.")}
    missing, unexpected = model.load_state_dict({k: v for k, v in pretrained.items() if k not in head}, strict=False)
    assert all(k.startswith("classifier.") for k in missing) and not unexpected, (missing, unexpected)
    return model


def save(model: ASTForAudioClassification, run: str, meta: dict):
    d = config.MODELS / run
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, d / "model.safetensors")
    (d / "config.json").write_text(json.dumps(meta, indent=1))


def load(run: str) -> tuple[ASTForAudioClassification, dict]:
    """Rebuild from config.json and load tensors strictly (safetensors, no pickle)."""
    d = config.MODELS / run
    meta = json.loads((d / "config.json").read_text())
    model = ASTForAudioClassification(_config(meta["clip_s"], meta["num_labels"]))
    model.load_state_dict(load_file(d / "model.safetensors"), strict=True)
    return model.eval(), meta
