"""Full fine-tuning of the AudioSet AST on one domain (one model per machine type for MIMII).

Recipe follows the AST paper's small-dataset setting: AdamW, a lower learning rate for the pretrained
body than for the new head, linear warm-up then cosine decay, SpecAugment-style time and frequency
masking, mixup off. Early stopping on the validation metric; the best epoch's weights are restored
and saved as safetensors. GPU if available, else CPU (slow: ~1-2 s per clip per step).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config, evaluate, metrics, models, prepare


HP = {"epochs": 15, "batch_size": 16, "lr_body": 1e-5, "lr_head": 1e-3, "weight_decay": 0.01,
      "warmup_frac": 0.1, "patience": 4, "freq_mask": 24, "time_mask": 96}


def _mask(x, hp, gen):
    """SpecAugment on (B, T, F) normalised fbanks: one frequency band and one time span set to 0 (the mean)."""
    b, t, f = x.shape
    for i in range(b):
        w = int(torch.randint(0, hp["freq_mask"] + 1, (1,), generator=gen))
        s = int(torch.randint(0, max(1, f - w), (1,), generator=gen))
        x[i, :, s:s + w] = 0
        w = int(torch.randint(0, min(hp["time_mask"], t // 4) + 1, (1,), generator=gen))
        s = int(torch.randint(0, max(1, t - w), (1,), generator=gen))
        x[i, s:s + w, :] = 0
    return x


def _loss(task, logits, y):
    if task == "multilabel":
        return F.binary_cross_entropy_with_logits(logits, y)
    return F.cross_entropy(logits, y)


def _probs(task, logits):
    return torch.sigmoid(logits) if task == "multilabel" else torch.softmax(logits, -1)


@torch.no_grad()
def predict(model, audio, rows, clip_s, task, device, batch=32):
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        x = models.fbank(audio[rows[i:i + batch]], clip_s).to(device)
        out.append(_probs(task, model(x).logits).float().cpu().numpy())
    return np.concatenate(out)


def train_slice(domain, audio, index, y, mask, run, hp, device):
    cfg = config.DOMAINS[domain]
    task, clip_s = cfg["task"], cfg["clip_s"]
    k = y.shape[1] if task == "multilabel" else len(evaluate.class_names(domain))
    tr = np.flatnonzero(mask & (index.split == "train").to_numpy())
    va = np.flatnonzero(mask & (index.split == "val").to_numpy())
    torch.manual_seed(config.SEED)
    gen = torch.Generator().manual_seed(config.SEED)
    model = models.build(clip_s, k).to(device)
    head = [p for n, p in model.named_parameters() if n.startswith("classifier.")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier.")]
    opt = torch.optim.AdamW([{"params": body, "lr": hp["lr_body"]}, {"params": head, "lr": hp["lr_head"]}],
                            weight_decay=hp["weight_decay"])
    steps = hp["epochs"] * math.ceil(len(tr) / hp["batch_size"])
    warm = int(hp["warmup_frac"] * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    yt = torch.tensor(y, dtype=torch.float32 if task == "multilabel" else torch.long)
    best, bad, history, t0 = -np.inf, 0, [], time.time()
    rng = np.random.default_rng(config.SEED)
    for epoch in range(hp["epochs"]):
        model.train()
        order = rng.permutation(tr)
        total = 0.0
        for i in range(0, len(order), hp["batch_size"]):
            rows = np.sort(order[i:i + hp["batch_size"]])          # sorted rows read the memmap faster
            x = _mask(models.fbank(audio[rows], clip_s), hp, gen).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = _loss(task, model(x).logits.float(), yt[rows].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(rows)
        val = metrics.score(domain, y[va], predict(model, audio, va, clip_s, task, device))
        history.append({"epoch": epoch + 1, "train_loss": total / len(tr), "val": val, "seconds": time.time() - t0})
        print(f"[{run}] epoch {epoch + 1}  loss {total / len(tr):.4f}  val {cfg['metric']} {val:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if val > best:
            best, bad = val, 0
            models.save(model, run, {"domain": domain, "clip_s": clip_s, "num_labels": k, "hp": hp,
                                     "best_epoch": epoch + 1, "val": val, "seed": config.SEED})
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model, meta = models.load(run)
    meta["history"] = history
    models.save(model, run, meta)
    return model.to(device)


def run(domain, **overrides):
    hp = {**HP, **overrides}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audio, index = prepare.load(domain)
    y = evaluate.targets(domain, index)
    task = config.DOMAINS[domain]["task"]
    k = y.shape[1] if task == "multilabel" else len(evaluate.class_names(domain))
    scores = np.full((len(index), k), np.nan, np.float32)
    for name, mask in evaluate.slices(domain, index):
        run_name = f"{domain}-ft" + ("" if name == "all" else f"-{name}")
        model = train_slice(domain, audio, index, y, mask, run_name, hp, device)
        rows = np.flatnonzero(mask & (index.split != "train").to_numpy())
        scores[rows] = predict(model, audio, rows, config.DOMAINS[domain]["clip_s"], task, device)
    return evaluate.summarize(domain, "finetune", index, scores)
