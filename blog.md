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

**[pending]** The same curve for lung sounds, birds and machines, where the general model knows less.

## Finding 3: validation on the wrong data lies

The bird baseline scores a cmAP of 0.31 on held-out recordists of clean calls, and **0.04** on the field
soundscapes it would actually be deployed on. A sevenfold overstatement, from nothing more than validating on the
same kind of recordings as training. This is dataset shift in its plainest form, and the reason BirdSet tests on
soundscapes at all [6].

**[pending]** Whether the frozen and fine-tuned AST close that gap. There is a reason to expect fine-tuning might not:
Kumar et al. show full fine-tuning can distort pretrained features and do worse out of distribution than a linear
probe [10].

## Finding 4: what each layer knows

**[pending]** A linear probe on each of the AST's 13 layers. The final layer is shaped by AudioSet's labels; for
machine and lung sounds, earlier, more acoustic layers may carry more.

## Finding 5: faults without fault labels

Real plants rarely have a library of recorded failures. So besides the supervised fault classifier, I scored every
clip by its distance from the cloud of *normal* sounds of other machines of the same type, the setting of the DCASE
2020 anomaly-detection challenge [7]. No fault label is used in training.

**[pending]** AUC, pAUC and the confusion matrix at the validation threshold, at 6 dB and -6 dB of factory noise.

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
