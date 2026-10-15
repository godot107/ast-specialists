"""Build notebooks/walkthrough.ipynb (run, then execute with nbconvert):

    python notebooks/build_walkthrough.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb

The notebook imports astspec rather than repeating its logic. Sections that need data not yet on disk
(MIMII before `prepare mimii`, fine-tunes before the GPU runs) print a note instead of failing.
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# One general audio model, four specialist jobs

This notebook walks through the data and the results of `ast-specialists`. The question: **an AI model trained on
two million everyday YouTube sounds (the AudioSet AST) is used, unchanged, on four jobs it was never trained
for. How far does it get, and where does it need retraining?**

| Domain | What is heard | What is decided |
|---|---|---|
| ESC-50 | everyday sounds (dogs, rain, sirens) | which of 50 sounds; the *control*, since AudioSet already knows these |
| Lungs (ICBHI) | stethoscope recordings of breathing | normal, crackle, wheeze or both |
| Birds (BirdSet HSN) | bird calls | which of 21 species, trained on clean calls, tested in the field |
| Machines (MIMII) | pumps and valves in a factory | normal or faulty, on a machine never seen in training |

Three ways of using the model are compared: a classic baseline (MFCC sound statistics + logistic regression),
the **frozen** AST with one linear layer on top, and a full **fine-tune** (GPU, pending)."""),
    code("""import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from astspec import config, models
from astspec.prepare import ICBHI_CLASSES

pd.set_option("display.width", 120)
def index(d):
    p = config.CLIPS / d / "index.csv"
    return pd.read_csv(p) if p.exists() else None
idx = {d: index(d) for d in config.DOMAINS}
{d: (None if v is None else len(v)) for d, v in idx.items()}"""),
    md("""## 1. Honest splits

Every domain is split by **group**, never by clip: ESC-50 by its official folds, lungs by patient, birds by
recordist (and tested on separate field soundscapes), machines by machine ID. A random split would let the model
recognise the same patient or the same microphone in training and test, and the score would be inflated. The
table counts clips and groups per split; the test in `tests/` checks no group appears in two splits."""),
    code("""rows = []
for d, df in idx.items():
    if df is None:
        continue
    for s, g in df.groupby("split"):
        rows.append({"domain": d, "split": s, "clips": len(g), "groups": g["group"].nunique()})
pd.DataFrame(rows).pivot(index="domain", columns="split", values=["clips", "groups"]).fillna(0).astype(int)"""),
    md("""## 2. Class balance

ESC-50 is perfectly balanced (40 clips per sound). The others are not, which is why each field uses its own
metric: lungs report the ICBHI score (the mean of sensitivity on abnormal cycles and specificity on normal ones),
birds report cmAP (average precision per species, averaged), and machines report ROC AUC. Plain accuracy would
reward always guessing the common class."""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
lung = idx["icbhi"]
(pd.crosstab(lung["label"].map(dict(enumerate(ICBHI_CLASSES))), lung["split"])
   .loc[ICBHI_CLASSES, ["train", "val", "test"]].plot.bar(ax=axes[0], rot=0))
axes[0].set_title("Lung cycles per class"); axes[0].set_xlabel(""); axes[0].set_ylabel("cycles")

birds = idx["birds"]
names = (config.CLIPS / "birds" / "classes.txt").read_text().split()
def species_counts(df):
    labs = df["labels"].fillna("").astype(str)
    c = pd.Series([int(x) for s in labs for x in s.split(";") if x.strip()], dtype=int).value_counts()
    return c.reindex(range(len(names)), fill_value=0)
bc = pd.DataFrame({s: species_counts(birds[birds.split == s]) for s in ["train", "test"]})
bc.index = names
(bc / bc.sum()).sort_values("train", ascending=False).plot.bar(ax=axes[1], width=0.8)
axes[1].set_title("Bird species share: training calls vs field soundscapes"); axes[1].set_ylabel("share of labels")
plt.tight_layout()
empty = (birds[birds.split == "test"]["labels"].fillna("").astype(str).str.strip() == "").mean()
print(f"field soundscape windows with no target species at all: {empty:.0%}")"""),
    md("""The bird chart already shows the deployment problem: the species mix in the field is not the mix in the
training library, and most field windows contain none of the 21 species. A model that has only heard clean,
close-up calls must also learn to stay quiet. One species (white-crowned sparrow, `whcspa`) is over 40% of the
field labels but under 10% of training, so the field score leans heavily on how well that one species is
recognised."""),
    md("""## 3. What the model hears

Every clip is resampled to 16 kHz and turned into the AST's input: a log-mel spectrogram, 128 frequency bands
every 10 ms. The plots below are produced by the same function the model uses (`models.fbank`): time runs left to
right, pitch bottom to top, brightness is loudness."""),
    code("""def example(d, mask, title, ax):
    df = idx[d]
    i = int(np.flatnonzero(mask(df))[0])
    audio = np.load(config.CLIPS / d / "audio.npy", mmap_mode="r")
    clip_s = config.DOMAINS[d]["clip_s"]
    spec = models.fbank(np.asarray(audio[i:i + 1], np.float32), clip_s)[0].numpy()
    ax.imshow(spec.T, origin="lower", aspect="auto", cmap="magma",
              extent=[0, spec.shape[0] / 100, 0, spec.shape[1]])
    ax.set_title(title, fontsize=10); ax.set_xlabel("seconds"); ax.set_ylabel("mel band")

panels = [("esc50", lambda df: df.label_name == "dog", "ESC-50: dog"),
          ("esc50", lambda df: df.label_name == "rain", "ESC-50: rain"),
          ("icbhi", lambda df: df.label == 0, "Lungs: normal cycle"),
          ("icbhi", lambda df: df.label == 1, "Lungs: crackle"),
          ("birds", lambda df: df.split == "train", "Birds: focal training call"),
          ("birds", lambda df: (df.split == "test") & (df["labels"].fillna("").astype(str).str.strip() != ""),
           "Birds: field soundscape")]
if idx.get("mimii") is not None:
    panels += [("mimii", lambda df: df.label == 0, "Machine: normal"),
               ("mimii", lambda df: df.label == 1, "Machine: fault")]
fig, axes = plt.subplots((len(panels) + 1) // 2, 2, figsize=(11, 2.4 * ((len(panels) + 1) // 2)))
for (d, m, t), ax in zip(panels, axes.flat):
    example(d, m, t, ax)
plt.tight_layout()"""),
    md("""The focal bird call is a clear, bright trace on a dark background; the field soundscape is the same kind of
call, faint, inside wind and other birds. That gap is the domain shift measured in section 5.

The regular vertical lines in the lung panels are not breathing: a respiratory cycle is often under a second, so
it is repeated end to end to fill 8 seconds, and each line is a seam. The crackle panel's repeating arcs are the
same short cycle several times over."""),
    md("""## 4. Results: test scores with 90% intervals

Each dot is a method's score on the never-touched test split; the bar is a 90% interval from resampling whole
groups (patients, recordists, machines), so it reflects how much the score would move with different people or
machines. Different domains use different metrics, so compare methods *within* a panel."""),
    code("""LABEL = {"mfcc_lr": "MFCC + LR", "ast_probe": "Frozen AST", "ast_layer_probe": "Frozen AST, best layer",
         "ast_finetune": "Fine-tuned AST"}
recs = []
for p in sorted(config.RESULTS.glob("*.json")):
    r = json.loads(p.read_text())
    if "method" not in r:
        continue
    for sl, b in r["slices"].items():
        for split, v in b.items():
            if split.startswith("test"):
                recs.append({"domain": r["domain"], "slice": sl, "split": split, "method": LABEL.get(r["method"], r["method"]),
                             "metric": r["metric"], "score": v[r["metric"]], "lo": v["ci90"][0], "hi": v["ci90"][1]})
res = pd.DataFrame(recs)
doms = [d for d in dict.fromkeys(res.domain) if d != "mimii"]      # machines: section 7, per machine type
fig, axes = plt.subplots(1, len(doms), figsize=(3.6 * len(doms), 3.2), sharey=True)
for ax, d in zip(np.atleast_1d(axes), doms):
    g = res[(res.domain == d) & (res.slice == "all")]
    y = np.arange(len(g))
    ax.errorbar(g.score, y, xerr=[g.score - g.lo, g.hi - g.score], fmt="o", color="#2a6fbb", capsize=3)
    ax.set_yticks(y, g.method); ax.set_title(f"{d}  ({g.metric.iloc[0]})", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
res[res.domain != "mimii"].round(3)"""),
    md("""**Reading it:** on everyday sounds the frozen model is already near the published fine-tuned score (93% vs
95.6% in the AST paper), so specialising buys little there. On lungs it lifts the ICBHI score from 0.40 to 0.56.
On birds it triples the field score of the classic baseline, but the field score itself stays low."""),
    md("""## 5. Validation can lie

For birds the model is validated on held-out recordists of *clean calls*, and tested on *field soundscapes*.
If the two scores were close, validation would be a good guide. They are not:"""),
    code("""val = {}
for m in ["mfcc_lr", "ast_probe"]:
    p = config.RESULTS / f"birds_{m}.json"
    if p.exists():
        b = json.loads(p.read_text())["slices"]["all"]
        val[LABEL[m]] = {"validation (clean calls)": b["val"]["cmap"], "test (field)": b["test"]["cmap"]}
v = pd.DataFrame(val).T
v["overstated by"] = (v.iloc[:, 0] / v.iloc[:, 1]).round(1).astype(str) + "x"
v.round(3)"""),
    md("""## 6. How many labels are needed?

The label-efficiency curve trains on k labelled groups per class (5 random draws each) and scores on the same
test split. A flat curve means labels are not the bottleneck; a rising one means more labels (or fine-tuning)
would still pay."""),
    code("""ks_all = []
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, d in zip(axes, ["esc50", "icbhi", "birds"]):
    c = json.loads((config.RESULTS / f"{d}_curve.json").read_text())
    for key, rows in c["curves"].items():
        x = [c["ks"].index(r["k"]) for r in rows]
        ax.plot(x, [r["mean"] for r in rows], marker="o", label={"mfcc": "MFCC + LR", "ast": "Frozen AST"}[key])
        ax.fill_between(x, [r["p10"] for r in rows], [r["p90"] for r in rows], alpha=0.2)
    ax.set_xticks(range(len(c["ks"])), c["ks"]); ax.set_xlabel("labelled groups per class")
    ax.set_title(f"{d} ({c['metric']})", fontsize=10); ax.grid(alpha=0.3)
axes[0].legend()
plt.tight_layout()"""),
    md("""ESC-50 is nearly flat for the frozen model: five examples per sound already reach 90%. Lungs keep climbing,
so labels (and probably fine-tuning) still help. Birds stay flat and low: more clean calls do not fix the shift
to field recordings."""),
    md("""## 7. Machines (MIMII)

Pump and valve recordings, trained on machines 00 and 02, validated on 04, tested on 06, at 6 dB and at -6 dB of
added factory noise. Two settings: a supervised classifier that has seen fault examples, and the more realistic
anomaly detector trained on **normal sounds only** (DCASE 2020 Task 2)."""),
    code("""rows = []
for p in sorted(config.RESULTS.glob("mimii_*.json")):
    r = json.loads(p.read_text())
    if "slices" not in r:
        continue
    for sl, b in r["slices"].items():
        for split, v in b.items():
            if split.startswith("test"):
                rows.append({"method": LABEL.get(r["method"], r["method"].replace("_anomaly", ", normal only")
                                                 .replace("mfcc", "MFCC").replace("ast_layer", "Frozen AST, best layer")
                                                 .replace("ast", "Frozen AST")),
                             "machine": sl, "noise": "-6 dB" if "-6" in split else "6 dB", "auc": v["auc"]})
if rows:
    t = pd.DataFrame(rows).pivot_table(index="method", columns=["machine", "noise"], values="auc").round(2)
    display(t.sort_values(("pump", "6 dB"), ascending=False))
else:
    print("MIMII not processed yet: run `python -m astspec prepare mimii` then `cpu mimii`.")"""),
    md("""On pumps, the detector trained on **normal sounds only** does best on the unseen machine (AUC 0.92): it learns
what normal sounds like, which transfers, while the supervised classifier learns what *these* machines' faults
sound like. Valves transfer poorly for every method.

A caution on all of these numbers: each split holds a single machine, so validation is one machine and test is
another. Validation did not predict test (the valve layer probe scored 0.96 on validation and 0.61 on test), and the
intervals (see `ci_unit` in the result files) can only resample clips within one machine, so they understate the
machine-to-machine uncertainty."""),
    md("""## 8. What is still pending

- **Fine-tuning** every domain on the GPU (full, last blocks, LoRA), 3 seeds each, and the gain over the frozen
  model with a paired interval. That gain per domain is the project's main answer.
- A short decision guide: when the frozen model is enough, when a few labels suffice, when fine-tuning earns
  its cost."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).with_name("walkthrough.ipynb")
nbf.write(nb, out)
print(out)
