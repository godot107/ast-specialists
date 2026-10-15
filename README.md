# One audio transformer, four specialists

**Where does fine-tuning a general audio model actually pay off, and how many labelled examples does it take?**

The Audio Spectrogram Transformer (AST) [1] was trained on AudioSet [2]: 2 million YouTube clips, 527 everyday
sound labels. This project takes that one model and puts it to work on four jobs a business might actually have,
then measures, with the same evaluation everywhere, what each way of using it buys.

| Domain | The job | Why it is hard | Data |
|---|---|---|---|
| Environmental sounds | Tell a siren from a dog from rain | It isn't: AudioSet already covers these. **This is the control.** | ESC-50 [3] |
| Machine faults | Flag a failing pump or valve from its sound | Factory noise, faults AudioSet never labels, a machine the model has never heard, and in practice almost no fault recordings | MIMII [4] |
| Lung sounds | Detect crackles and wheezes in stethoscope recordings | Small, imbalanced, several devices; new patients only | ICBHI 2017 [5] |
| Bird species | Identify 21 species in field recordings | Trained on clean close-up calls, tested on noisy all-day soundscapes | BirdSet HSN [6] |

## The ways of using the model

| Method | What is trained | Cost | Status |
|---|---|---|---|
| MFCC + logistic regression | a linear model on 80 classic audio statistics | seconds | done |
| Frozen AST + linear probe | a linear model on the AST's final 768-number summary of each clip | one forward pass per clip | running |
| Frozen AST, best layer | the same, on whichever of the 13 layers does best on validation | same | running |
| Normal-only anomaly score (MIMII) | nothing labelled: distance from the cloud of normal sounds, as in DCASE 2020 Task 2 [7] | same | waiting for MIMII download |
| Partial fine-tune (last blocks / LoRA [9]) | the top of the network | GPU | planned |
| Full fine-tune | all 86M parameters | GPU, hours | code ready, waiting for the GPU |

## Evaluation

Each domain uses the metric its own field reports, plus the same diagnostics everywhere:

- **Headline metric** with a 90% bootstrap interval that resamples whole recordings, patients or machines (clips
  from one source are not independent): accuracy (ESC-50), ROC AUC, PR AUC and pAUC (MIMII), ICBHI score = mean of
  sensitivity and specificity (lungs), class-wise mean average precision, cmAP (birds).
- **Confusion matrix** (`reports/figures/`).
- **Per-class precision, recall and F1**, with macro and weighted averages (`reports/results/*.json`).
- **Thresholds** for yes/no decisions (machine faults, each bird species) chosen on validation by best F1, then
  applied unchanged to test.
- **Label-efficiency curve:** the same probes trained on k = 1, 2, 5, 10, ... labelled *sources* per class
  (recordings, not windows of one recording), five random draws each.

Splits are drawn once, by group, so nothing tested shares a source with training: the held-out ESC-50 fold, an
unseen MIMII machine (also at -6 dB), unseen patients, and a different recording setup for birds. Tests check no
group crosses splits (with one documented ESC-50 quirk, see `CLAUDE.md`).

## Results so far

Test split; macro averages over classes.

| Domain | Method | Headline (90% CI) | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| ESC-50 | MFCC + LR | accuracy 0.440 (0.395-0.489) | 0.426 | 0.440 | 0.418 |
| ESC-50 | **Frozen AST probe** | **accuracy 0.932 (0.906-0.956)** | 0.943 | 0.932 | 0.931 |
| Lungs | MFCC + LR | ICBHI score 0.400 (0.336-0.474) | 0.317 | 0.314 | 0.301 |
| Lungs | **Frozen AST probe** | **ICBHI score 0.558 (0.501-0.610)** | 0.445 | 0.478 | 0.454 |
| Birds | MFCC + LR | cmAP 0.042 (0.038-0.062); validation 0.308 | 0.070 | 0.084 | 0.020 |
| Birds | **Frozen AST probe** | **cmAP 0.139 (0.116-0.180)**; validation 0.672 | 0.251 | 0.161 | 0.093 |

**Machines (MIMII), test machine 06, ROC AUC at 6 dB (and -6 dB):**

| Method | Pump | Valve |
|---|---|---|
| MFCC + LR | 0.59 (0.51) | **0.69** (0.55) |
| Frozen AST probe | 0.73 (0.66) | 0.49 (0.43) |
| MFCC, normal sounds only | 0.73 (0.63) | 0.40 (0.35) |
| **Frozen AST, normal sounds only** | **0.92** (0.72) | 0.67 (0.64) |

On pumps, the detector trained on normal sounds alone beats the fault classifier on an unseen machine. Valves don't
transfer for any method, and validation (one machine) did not predict test (another): the valve layer probe went
0.96 to 0.61. With one machine per split the intervals resample clips (`ci_unit`), so they understate the real
machine-to-machine uncertainty. Thresholds set on the validation machine flag nearly everything on the test machine;
each machine would need its own.

Fine-tunes wait on the GPU.

The full AST fine-tune reported in the AST paper on ESC-50 is 95.6% (5-fold mean) [1]. A frozen model with a
linear layer gets 93.2% here, so on sounds AudioSet already knows, specialising buys at most a couple of points.

**Label efficiency on ESC-50 (test accuracy, mean of 5 draws):**

| Labelled sources per class | MFCC + LR | Frozen AST probe |
|---|---|---|
| 5 | 0.31 | 0.90 |
| 10 | 0.39 | 0.92 |
| all (24 clips per class) | 0.44 | 0.93 |

With five example recordings per class, the frozen general model already beats the classic pipeline trained on
everything, by about 2x.

On lung sounds the frozen AST keeps improving with more labelled patients (0.32 with one per class, 0.41 with
five, 0.56 with all), so labels still matter there. On birds the curve is nearly flat (0.10 to 0.14): the limit is
the shift from clean calls to field recordings, not the number of labels.

**Validation on the wrong data lies.** The birds baseline drops sevenfold from validation to soundscapes (cmAP 0.31
to 0.04); the frozen AST drops fivefold (0.67 to 0.14). It is three times better in the field, and still far from
what validation promised.

**Layer probe:** a linear probe on each of the 13 layers (mean of tokens) improves through the first six blocks and
then levels off in every domain; lungs did not prefer earlier, more acoustic layers. The val-chosen layer did not beat
the pooled output on test, so it locates information rather than offering a better feature.

![ICBHI confusion matrix, MFCC baseline](reports/figures/icbhi_all_mfcc_lr.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
python -m astspec fetch            # ~25 GB without MIMII; MIMII pump+valve ~30 GB more, slow from Zenodo
python -m astspec prepare
python -m astspec cpu              # MFCC, frozen probe, layer probe, label curve, MIMII anomaly
python -m astspec finetune         # GPU
python -m astspec table
```

Weights are saved as safetensors with a JSON config and loaded strictly; nothing is pickled.

## Project layout

```
src/astspec/
  config.py     domains, splits, metrics, sources (single source of truth)
  fetch.py      resumable downloads (standard library only)
  prepare.py    16 kHz clips + index with the group split
  models.py     AST builder (position embeddings cut to clip length), safetensors save/load
  features.py   MFCC statistics; frozen-AST pooled and per-layer embeddings (cached)
  probe.py      logistic regression on fixed features, C chosen on val
  layers.py     probe on each AST layer, layer chosen on val
  curve.py      label-efficiency curve
  anomaly.py    MIMII from normal sounds only (Mahalanobis, Ledoit-Wolf)
  finetune.py   full fine-tune, SpecAugment [8], early stopping on val metric
  metrics.py    field metrics, grouped bootstrap
  evaluate.py   confusion matrices, per-class P/R/F1, thresholds from val, figures
tests/          splits, metric definitions, position-embedding crop, threshold, safetensors round trip
blog.md         write-up draft (results fill in as runs finish)
```

## Data and licences

Code: MIT. Data is downloaded at run time and never committed:
ESC-50 (CC BY-NC 3.0), MIMII (CC BY-SA 4.0), ICBHI 2017 (research use; Kaggle mirror),
BirdSet HSN (Xeno-canto recordings CC BY-NC-SA 4.0; soundscapes CC BY 4.0).
Model: `MIT/ast-finetuned-audioset-10-10-0.4593` (BSD-3-Clause).

`PRIOR_ART.md` has the published reference numbers and the textbook review of the evaluation design.

## References

1. Y. Gong, Y.-A. Chung, J. Glass. *AST: Audio Spectrogram Transformer.* Interspeech 2021. [arXiv:2104.01778](https://arxiv.org/abs/2104.01778)
2. J. F. Gemmeke et al. *Audio Set: An ontology and human-labeled dataset for audio events.* ICASSP 2017.
3. K. J. Piczak. *ESC: Dataset for Environmental Sound Classification.* ACM Multimedia 2015.
4. H. Purohit et al. *MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection.* DCASE 2019 Workshop. [arXiv:1909.09347](https://arxiv.org/abs/1909.09347)
5. B. M. Rocha et al. *An open access database for the evaluation of respiratory sound classification algorithms.* Physiological Measurement 40(3), 2019. [doi:10.1088/1361-6579/ab03ea](https://doi.org/10.1088/1361-6579/ab03ea)
6. L. Rauch et al. *BirdSet: A Multi-Task Benchmark for Classification in Avian Bioacoustics.* ICLR 2025. [arXiv:2403.10380](https://arxiv.org/abs/2403.10380)
7. Y. Koizumi et al. *Description and Discussion on DCASE2020 Challenge Task2: Unsupervised Anomalous Sound Detection for Machine Condition Monitoring.* DCASE 2020 Workshop. [arXiv:2006.05822](https://arxiv.org/abs/2006.05822)
8. D. S. Park et al. *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Interspeech 2019. [arXiv:1904.08779](https://arxiv.org/abs/1904.08779)
9. E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
10. A. Kumar et al. *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution.* ICLR 2022. [arXiv:2202.10054](https://arxiv.org/abs/2202.10054)
11. S. Bae et al. *Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound Classification.* Interspeech 2023. [arXiv:2305.14032](https://arxiv.org/abs/2305.14032)
