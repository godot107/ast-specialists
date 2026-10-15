# Do you need to fine-tune? One audio transformer, four jobs

*Draft. Sections marked **[pending]** fill in as the runs finish. Images use absolute GitHub URLs so the post
renders on Medium.*

---

Every team that wants to classify sound eventually asks the same question: *can we use a big pretrained model as
it is, or do we have to fine-tune it on our own data?* Fine-tuning costs GPU hours, labelled examples and an MLOps
pipeline. Using the model frozen costs almost nothing. The honest answer is "it depends", so I measured what it
depends on.

I took one model, the Audio Spectrogram Transformer (AST) [1], trained on 2 million YouTube clips from
AudioSet [2], and gave it four jobs:

- **Environmental sounds** (ESC-50 [3]): sirens, dogs, rain. AudioSet already knows these. This is the control.
- **Machine faults** (MIMII [4]): is this pump or valve failing? Factory noise, and faults no YouTube label covers.
- **Lung sounds** (ICBHI 2017 [5]): crackles and wheezes in stethoscope recordings of patients the model never saw.
- **Bird species** (BirdSet [6]): trained on clean close-up recordings, tested on noisy all-day field recorders.

For each, I compared a classic MFCC pipeline, the AST used frozen with a single linear layer on top, and the AST
fine-tuned end to end.

## The evaluation, before any result

A number is only as good as the split behind it. Every split here is drawn by *source*: no recording, patient or
machine appears on both sides. The fault model is tested on a machine it has never heard; the lung model on patients
it has never heard; the bird model on a different recording setup entirely.

Every result comes with a confusion matrix, per-class precision, recall and F1, and a confidence interval from
resampling whole recordings or patients. Where a yes/no threshold is needed, it is picked on validation and never
touched on test. Accuracy alone would hide the interesting part: on the lung data, a model can be "right" most of
the time by calling everything normal.

The split tests caught one thing on the first run: four source recordings in ESC-50 straddle the official folds,
each cut into two different classes (hen/rooster, alarm clock/clock tick). Harmless, because no label repeats, but
worth knowing before quoting a number.

## Finding 1: on familiar sounds, the frozen model is nearly all of it

On ESC-50, logistic regression on MFCC statistics reaches **44%** accuracy. The frozen AST with one linear layer
reaches **93.2%** (90% CI 90.6-95.6), with macro F1 0.93. The AST paper's full fine-tune reports 95.6% [1].
Specialising buys a couple of points, at most.

![ESC-50 confusion matrix, frozen AST](https://raw.githubusercontent.com/godot107/ast-specialists/master/reports/figures/esc50_all_ast_probe.png)

## Finding 2: you need far fewer labels than you think

I retrained both cheap methods on only *k* labelled recordings per class, five random draws each.

| Labelled recordings per class | MFCC + LR | Frozen AST |
|---|---|---|
| 5 | 31% | 90% |
| 10 | 39% | 92% |
| all | 44% | 93% |

With five examples per class, the frozen general model is twice as accurate as the classic pipeline trained on
everything. For a team scoping a project, that changes the first question from "how do we collect thousands of
labels?" to "can we get five good ones?".

![Label efficiency](https://raw.githubusercontent.com/godot107/ast-specialists/master/reports/figures/esc50_curve.png)

The same curve where the general model knows less tells a different story. On lung sounds the frozen AST still beats
MFCC at every label budget, but it keeps climbing (ICBHI score 0.32 with one patient per class, 0.41 with five,
0.56 with all of them): labels still matter, which is the first hint that fine-tuning may pay here. On birds the
curve is nearly flat (cmAP 0.10 with one recordist per species, 0.14 with all), because the limit is not the number
of labels but the gap between clean training calls and noisy field recordings (Finding 3).

| Labelled groups per class | ESC-50 (MFCC / AST) | Lungs (MFCC / AST) | Birds (MFCC / AST) |
|---|---|---|---|
| 1 | 17% / 80% | 0.27 / 0.32 | 0.03 / 0.10 |
| 5 | 31% / 90% | 0.32 / 0.41 | 0.03 / 0.10 |
| all | 44% / 93% | 0.40 / 0.56 | 0.04 / 0.14 |

![Lung label efficiency](https://raw.githubusercontent.com/godot107/ast-specialists/master/reports/figures/icbhi_curve.png)

## Finding 3: validation on the wrong data lies

The bird baseline scores a cmAP of 0.31 on held-out recordists of clean calls, and **0.04** on the field
soundscapes it would actually be deployed on. A sevenfold overstatement, from nothing more than validating on the
same kind of recordings as training. This is dataset shift in its plainest form, and the reason BirdSet tests on
soundscapes at all [6].

The frozen AST narrows the gap but does not close it: cmAP **0.67** on held-out recordists, **0.14** on soundscapes.
That is three times the MFCC baseline in the field and still a fivefold drop from what validation promised. Whether
fine-tuning helps here is the open question for the GPU runs, and there is a reason to expect it might not:
Kumar et al. show full fine-tuning can distort pretrained features and do worse out of distribution than a linear
probe [10].

## Finding 4: what each layer knows

A linear probe on each of the AST's 13 layers (mean over tokens), with the layer chosen on validation. I expected
the lung sounds, which AudioSet never labels, to prefer earlier, more acoustic layers. They don't: in all three
domains validation scores climb through the first six blocks and then level off, and the last layers are as good as
any (ESC-50 peaks at block 10, lungs and birds at block 12). The general model's late layers are not over-fitted to
AudioSet's labels in a way a linear probe can see.

The chosen layer also did not beat the model's own pooled output on test (ESC-50 0.90 vs 0.93, lungs 0.58 vs 0.56
within noise, birds 0.11 vs 0.14). The probe averages every token, which is a different readout from the one the
model was trained with, so this locates where information lives; it is not a better feature.

![Lung layer probe](https://raw.githubusercontent.com/godot107/ast-specialists/master/reports/figures/icbhi_layers.png)

## Finding 5: faults without fault labels

Real plants rarely have a library of recorded failures. So besides the supervised fault classifier, I scored every
clip by its distance from the cloud of *normal* sounds of other machines of the same type, the setting of the DCASE
2020 anomaly-detection challenge [7]. No fault label is used in training.

Trained on machines 00 and 02, validated on 04, tested on 06 (ROC AUC; 0.5 is a coin flip):

| Method | Pump, 6 dB | Pump, -6 dB | Valve, 6 dB | Valve, -6 dB |
|---|---|---|---|---|
| MFCC, supervised | 0.59 | 0.51 | **0.69** | 0.55 |
| Frozen AST, supervised | 0.73 | 0.66 | 0.49 | 0.43 |
| MFCC, normal sounds only | 0.73 | 0.63 | 0.40 | 0.35 |
| **Frozen AST, normal sounds only** | **0.92** | **0.72** | 0.67 | **0.64** |

On pumps, the detector that never saw a fault beats the classifier trained on hundreds of them (0.92 vs 0.73).
The supervised model learns what *these* machines' faults sound like, and a new machine fails differently; the
anomaly detector only learns what normal sounds like, which transfers better. Louder factory noise (-6 dB) costs
every method.

Valves are a warning. Nothing does well, and the frozen AST classifier is at chance. Worse, validation does not
predict test: the best AST layer scored 0.96 on the validation valve and 0.61 on the test valve, and the MFCC anomaly
detector scored **0.12** on the validation pump (it ranked faults as *more* normal than normal) and 0.73 on the test
pump. With one machine per split, "validation" is one machine, and choosing anything on it is choosing on an
anecdote. The intervals here can only resample clips within that one machine, so they understate the real
uncertainty, which is machine to machine.

The alarm threshold does not transfer either. Set on the validation machine, it flags almost every clip on the
test machine for most methods (the MFCC classifier flags all 1,036 normal pump clips). The best detector, AST on
normal sounds for pumps, flags 41 of 1,138 clips and catches 24 of 102 faults. A deployed detector would need each
machine's own threshold, set from a few days of its normal running, which is how the DCASE challenge scores it [7].

![Pump anomaly detection, frozen AST](https://raw.githubusercontent.com/godot107/ast-specialists/master/reports/figures/mimii_pump_ast_anomaly.png)

## Finding 6: where fine-tuning pays

**[pending, GPU]** Full fine-tune and partial fine-tune (last blocks, LoRA [9]) per domain, and the gain over the
frozen probe with a paired interval. For lung sounds, the reference point is Patch-Mix contrastive AST at an ICBHI
score of 62.37 on the official split [11]; the 2017 challenge's best was 52.5 [5]. My split is patient-disjoint but
not the official one, so the comparison is in kind, not to the digit.

## What I would tell a team

**[pending]** A one-paragraph decision guide: when the frozen model is enough, when a few labels suffice, and when
fine-tuning earns its cost.

## Reproduce it

Code, tests and every result file: `github.com/godot107/ast-specialists` (MIT). Weights are stored as safetensors;
nothing is pickled. Data is downloaded at run time under each dataset's own licence.

## References

1. Y. Gong, Y.-A. Chung, J. Glass. *AST: Audio Spectrogram Transformer.* Interspeech 2021. arXiv:2104.01778.
2. J. F. Gemmeke et al. *Audio Set: An ontology and human-labeled dataset for audio events.* ICASSP 2017.
3. K. J. Piczak. *ESC: Dataset for Environmental Sound Classification.* ACM Multimedia 2015.
4. H. Purohit et al. *MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection.* DCASE 2019 Workshop. arXiv:1909.09347.
5. B. M. Rocha et al. *An open access database for the evaluation of respiratory sound classification algorithms.* Physiological Measurement 40(3), 2019. doi:10.1088/1361-6579/ab03ea.
6. L. Rauch et al. *BirdSet: A Multi-Task Benchmark for Classification in Avian Bioacoustics.* ICLR 2025. arXiv:2403.10380.
7. Y. Koizumi et al. *Description and Discussion on DCASE2020 Challenge Task2: Unsupervised Anomalous Sound Detection for Machine Condition Monitoring.* DCASE 2020 Workshop. arXiv:2006.05822.
8. D. S. Park et al. *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Interspeech 2019. arXiv:1904.08779.
9. E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. arXiv:2106.09685.
10. A. Kumar et al. *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution.* ICLR 2022. arXiv:2202.10054.
11. S. Bae et al. *Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound Classification.* Interspeech 2023. arXiv:2305.14032.

Textbook background used to check the evaluation design (see `PRIOR_ART.md` for pages): Han, Kamber and Pei,
*Data Mining: Concepts and Techniques* (3rd ed.); Géron, *Hands-On Machine Learning* (2nd ed.); Müller and Guido,
*Introduction to Machine Learning with Python*; Ameisen, *Building Machine Learning Powered Applications*;
Huyen, *AI Engineering*; Peters, Janzing and Schölkopf, *Elements of Causal Inference*.
