# Where the Weights Are

**Embedding-Aware Pruning, Distillation, and Quantization of BiLSTM Sentiment Classifiers for CPU Deployment**

[![arXiv](https://img.shields.io/badge/arXiv-2612.11281-b31b1b.svg)](https://arxiv.org/abs/2612.11281)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code, trained models and raw metrics for a controlled study of four compression families on a
BiLSTM sentiment classifier trained on 2 million Amazon reviews. The four families are
lottery-ticket pruning, embedding compression, knowledge distillation and INT8 quantization.
They're compared, and combined, under one protocol. Each result is judged by what deployment
depends on: measured **file size on disk** and **single-thread CPU latency**, not sparsity.

**The simplest pipeline wins.** Shrinking the vocabulary and then quantizing to INT8 with ONNX
Runtime gives a model **4.7× smaller (5.82 MB → 1.24 MB)** at **94.14%** accuracy (baseline
94.33%) in **0.90 ms** per review on one CPU thread. That beats the full
prune → distill → quantize pipeline on accuracy, size and latency (93.80%, 1.24 MB, 1.08 ms).

> 📄 **Paper:** [Where the Weights Are: Embedding-Aware Pruning, Distillation, and Quantization
> of BiLSTM Sentiment Classifiers for CPU Deployment](https://arxiv.org/abs/2612.11281) (arXiv:2612.11281, 2026)

---

## System architecture

![System architecture](figures/paper/fig_system.png)

**(a)** The Phase 1 baseline is compressed along two disjoint parameter groups: the
recurrent and dense weights (P2) and the embedding table (P3). Their winners are combined into
one student, which is distilled from the frozen baseline (P4). **(b)** The trained FP32 model is
rewritten without `PackedSequence` (exactly equivalent), exported to ONNX, quantized to INT8
with ONNX Runtime (P5), and run on a single CPU thread.

Phase 6 adds two controls. The **no-KD control** is the student architecture trained with
cross-entropy only. The **equal-parameter control** is the Phase 3 model alone, with the same
430,209 parameters as the student but no pruning mask. Taking the equal-parameter control
straight to deployment is the *embedding-first route*, and it is the best configuration in
the study.

## Model architecture

An embedding, two stacked BiLSTM layers (64 hidden units per direction) and a two-layer head.
Sequences are packed by true length. The classifier reads the last valid hidden state of each
direction, `z = [h_fwd(L); h_bwd(1)] ∈ ℝ¹²⁸`.

| Layer | Shape | Parameters | Compressed in |
|---|---|---:|---|
| Embedding | V × 64 | 64V | Phase 3 |
| BiLSTM-1 | 64 → 2×64 | 66,560 | Phase 2 |
| BiLSTM-2 | 128 → 2×64 | 99,328 | Phase 2 |
| Last valid state | z ∈ ℝ¹²⁸ | 0 | |
| FC + ReLU, dropout 0.3 | 128 → 64 | 8,256 | Phase 2 |
| FC + sigmoid | 64 → 1 | 65 | Phase 2 |
| **Total** | | **1,454,209** at V = 20k · **430,209** at V = 4k | |

The 174,209 non-embedding parameters include the 172,096 prunable weights that Phase 2
targets.

<p align="center">
<img src="figures/paper/fig_model.png" alt="BiLSTM classifier and parameter budget" width="560">
<br>
<sub>Per-layer parameter counts. Orange layers are the Phase 2 pruning target, and the green
embedding is the Phase 3 target. Bottom: the parameter budget drawn to scale at V = 20k and
V = 4k.</sub>
</p>

At V = 20k the embedding holds 88% of the parameters, and this one fact bounds what pruning
can achieve.

## Key findings

1. **Sparsity is not a size metric.** Pruning 97% of the BiLSTM and dense weights costs only
   **0.27 points** (94.06 ± 0.05%), but those layers hold only 12% of the parameters. Even a
   perfect sparse format could shrink the model by at most 12%. With dense tensors, a finalized
   pruned checkpoint is exactly baseline size. Ours was actually *larger* (7.18 MB, +23%),
   because the pruning mask was saved next to the unfinalized weights.
2. **The embedding is the dominant lever.** Of the five embedding-compression strategies
   compared, a 4k vocabulary cuts the table **5×** and the whole model **3.4×**
   (5.82 → 1.73 MB) for **0.14 points**. Per-tensor INT8 of the table reaches 4× for 0.01
   points and needs no retraining.
3. **Compression stages don't compose additively.** Pruning plus a smaller vocabulary costs
   **0.79 points**, almost double the 0.41 expected from their separate costs. The interaction
   term is −0.38 points, with a standard error of 0.05. The same 97% mask removes 166,933
   weights, which is 11.5% of the baseline but **38.8%** of the 430K-parameter model.
   Distillation recovers only 0.29 points of the loss.
4. **Bidirectional LSTMs can be exported to ONNX.** A PackedSequence-free rewrite makes this
   possible, with an exactly equivalent model (max logit difference ~1e-6). ONNX Runtime INT8
   keeps the FP32 accuracy (93.80%) at 1.24 MB and runs in **1.08 ms**, **3.6× faster** than
   PyTorch dynamic INT8 (3.90 ms).
5. **The full pipeline doesn't beat doing less.** The equal-parameter control (4k vocabulary
   only, no pruning, no distillation), quantized the same way, scores **94.14%** at the same
   **1.24 MB** with **0.90 ms** latency. It beats the full pipeline on all three axes. At this
   scale, pruning and distillation don't pay for themselves.

## Results

Test set: 300,000 held-out reviews, balanced. ± is the std over 3 seeds (42, 13, 1337).

| Stage | Accuracy | Size on disk | Params |
|---|---|---|---|
| Baseline BiLSTM (20k vocab) | 94.33 ± 0.03% | 5.82 MB | 1.45M |
| + LTH pruning, 97% of BiLSTM/Dense | 94.06 ± 0.05% | 5.82 MB¹ | 1.45M |
| Vocabulary 20k → 4k | 94.19 ± 0.05% | 1.73 MB | 430K |
| Pruned + 4k vocab, no teacher (control) | 93.54 ± 0.02% | 1.72 MB¹ | 430K |
| Pruned + 4k vocab + vanilla KD (student) | 93.83 ± 0.10% | 1.72 MB¹ | 430K |
| Student → ONNX Runtime INT8 (full pipeline) | 93.80% | 1.24 MB | — |
| **Vocab 4k → ONNX Runtime INT8 (embedding-first, best)** | **94.14%** | **1.24 MB** | — |
| Student, embedding quantized too² | 93.79% | 0.47 MB | — |

¹ Size as a dense tensor. A sparse format could save at most 12%. Raw `torch.save` files with
unfinalized pruning masks are larger (e.g. 7.18 MB for the pruned baseline).
² Single run, not yet repeated across seeds. 12.3× smaller than the baseline, 0.92 ms.

**Embedding compression** (seed 42, except Baseline and Vocab 4k: three-seed means)

| Candidate | Table size | Ratio | Accuracy |
|---|---|---|---|
| Baseline (20k, fp32) | 5.12 MB | 1.0× | 94.33% |
| Vocab 8k | 2.05 MB | 2.5× | 94.33% |
| **Vocab 4k (selected)** | **1.02 MB** | **5.0×** | **94.19 ± 0.05%** |
| Rank-16 factorization | 1.28 MB | 4.0× | 94.21% |
| INT8 PTQ, per-tensor | 1.28 MB | 4.0× | 94.32% |
| INT8 PTQ, per-row | 1.36 MB | 3.8× | 94.32% |

**Distillation objectives** (same pruned, 4k-vocabulary student)

| Objective | Acc. (seed 42) | F1 (seed 42) | Epochs | Acc. (3 seeds) |
|---|---|---|---|---|
| **Vanilla KD** | **93.96%** | **93.92%** | 20 | **93.83 ± 0.10%** |
| FitNets | 93.74% | 93.70% | 20 | 93.70 ± 0.03% |
| AFD (adapted) | 88.72% | 88.29% | 4 | — |

**INT8 quantization of the distilled student** (single-thread CPU, batch 1, 300 runs)

| Method | Accuracy | Size | Latency, ms (mean / p50 / p95) |
|---|---|---|---|
| FP32 (PyTorch) | 93.80% | 1.73 MB | 7.40 / 7.13 / 8.86 |
| Dynamic INT8 (PyTorch) | 93.71% | 1.21 MB | 3.90 / 3.80 / 4.43 |
| Static PTQ³ | 90.55% | 1.28 MB | 86.14 / 85.68 / 90.62 |
| QAT, 20k reviews³ | 92.72% | 1.28 MB | 88.53 / 86.76 / 97.34 |
| **ONNX Runtime INT8** | **93.80%** | **1.24 MB** | **1.08 / 1.01 / 1.72** |

³ Uses PyTorch's quantizable LSTM, which runs a Python loop per timestep and can't use
sequence packing, so it processes all 170 steps.

Structured pruning holds at 50% and 70% but collapses to chance at 90%. Every number above
comes from the `metrics.json` files in [`results/`](results/).

<p align="center">
<img src="figures/paper/fig_accuracy_vs_size.png" alt="Accuracy vs. on-disk size" width="560">
<br>
<sub>Accuracy vs. on-disk size (log scale) along the two routes. The embedding-first route
(green) reaches higher accuracy than the full pipeline (orange) at the same 1.24 MB, with lower
latency.</sub>
</p>

<table>
<tr>
<td width="50%"><img src="figures/paper/fig_pruning_sweep.png" alt="Pruning sweep"></td>
<td width="50%"><img src="figures/paper/fig_embedding_compression.png" alt="Embedding compression"></td>
</tr>
<tr>
<td align="center"><sub>Accuracy vs. sparsity of the BiLSTM and dense weights. Structured
pruning at 90% falls to chance.</sub></td>
<td align="center"><sub>Accuracy vs. embedding table size for the five candidates. The dashed
line is the Pareto frontier.</sub></td>
</tr>
<tr>
<td width="50%"><img src="figures/paper/fig_interaction_effect.png" alt="Interaction effect"></td>
<td width="50%"><img src="figures/paper/fig_quantization.png" alt="Quantization"></td>
</tr>
<tr>
<td align="center"><sub>Accuracy change vs. baseline. The combined cost is 0.38 points worse
than the additive expectation, and KD recovers 0.29.</sub></td>
<td align="center"><sub>Accuracy and CPU latency (log scale) of the quantization paths. Hollow
markers (†) can't use sequence packing.</sub></td>
</tr>
</table>

### Practical guidelines

For embedding-dominated text classifiers deployed on CPUs:

1. Measure the parameter budget before choosing a technique.
2. Compress the embedding first, by reducing the vocabulary or by quantizing the table (no
   retraining needed).
3. Use a compiled INT8 runtime rather than eager-mode quantization of recurrent layers.
4. Add pruning or distillation only if a sparse-aware storage format or a compute-bound target
   makes their savings measurable, and evaluate them together with the other stages.

## Quick start: classify a review

The deployed model needs only `numpy`, `onnxruntime` and `sentencepiece`.

```bash
git clone https://github.com/Bipin-km/bilstm-sentiment-compression.git
cd bilstm-sentiment-compression
pip install numpy onnxruntime sentencepiece

python predict.py "Absolutely love this shampoo, my hair has never felt better." \
                  "Broke after two days. Total waste of money."
```

```
positive  p(positive)=0.994  |  Absolutely love this shampoo, my hair has never felt better.
negative  p(positive)=0.000  |  Broke after two days. Total waste of money.
```

By default `predict.py` runs the full-pipeline student (`phase5_student_int8_ort.onnx`, 93.80%).
To run the embedding-first model, the best one in the study (94.14%, 0.90 ms), pass it with
`--model`:

```bash
python predict.py --model checkpoints/phase6b_control_int8_ort.onnx "It was fine."
```

The training data is mostly beauty/personal-care and movie/TV reviews, so the model is most
reliable in those domains.

## Repository layout

```
├── predict.py              # ONNX inference demo
├── src/                    # the full pipeline (PyTorch)
│   ├── model.py            #   BiLSTM classifier
│   ├── data.py             #   loads the tokenized splits
│   ├── train_loop.py       #   training with early stopping, evaluation
│   ├── phase1_baseline.py … phase6d_multiseed_controls.py
│   └── verify_sparsity.py  #   recomputes sparsity from a checkpoint on disk
├── scripts/make_figures.py # rebuilds figures/ from results/
├── results/                # metrics.json and training log for every phase
├── figures/                # all result figures (PNG and PDF)
│   └── paper/              #   PNG copies of the paper's figures
├── checkpoints/            # selected trained models, see checkpoints/README.md
├── tokenizers/             # SentencePiece models (20k and 4k vocabulary)
└── docs/DATASET.md         # dataset provenance and statistics
```

## Reproducing the pipeline

Use Python ≥ 3.10. Results were produced with Python 3.14, PyTorch 2.12 and CUDA 12.6 on one
machine: AMD Ryzen 7 6800HS, 16 GB RAM, NVIDIA RTX 3050 4 GB.

```bash
pip install -r requirements.txt
```

The dataset isn't included (about 5 GB of tensors, upstream licence unconfirmed). See
[`data/README.md`](data/README.md) for the expected layout and
[`docs/DATASET.md`](docs/DATASET.md) for its provenance. Put it in `data/` or set
`BILSTM_DATA_DIR`. Then run each phase from the repository root:

| Step | Command | What it does |
|---|---|---|
| 0 | `python -m src.make_init` · `python -m src.dry_run` | Seeded rewind checkpoint, 5k-row smoke test |
| 1 | `python -m src.phase1_baseline` | Baseline, 3 seeds |
| 2 | `python -m src.phase2_lth` | Iterative LTH pruning sweep (50–97%), unstructured and structured |
| 3 | `python -m src.prepare_vocab 4000` · `python -m src.phase3_embedding` | Vocabulary reduction, low-rank factorization, INT8 embedding |
| 4 | `python -m src.phase4_distillation` | Vanilla KD vs. FitNets vs. AFD, then 3 seeds of the winner |
| 5 | `python -m src.phase5_quantization` · `python -m src.phase5_onnx` | Dynamic / static PTQ / QAT, and the ONNX Runtime INT8 export |
| 6 | `python -m src.phase6_final` (+ `phase6b`/`6c`/`6d`) | Final table, controls, embedding quantization, multi-seed controls |

Each phase writes `results/<phase>/metrics.json` and a `DONE` marker. A phase with a `DONE`
marker is skipped on re-run; delete the marker to force a re-run. Phase 6 reads checkpoints
that aren't all in this repo, so run Phases 1–5 first.

Training uses Adam (learning rate 1e-3, batch 1024, no weight decay or gradient clipping) with
early stopping on validation loss (patience 3). Distillation runs are capped at 20 epochs.

The figures can be rebuilt from the included results, without the dataset:

```bash
python scripts/make_figures.py
```

## Notes on method

- **Pruning scope.** LTH magnitude pruning targets only the BiLSTM and dense weights, with
  weight rewinding to the seed-42 initialization. The sparsity schedule is 50 → 70 → 80 → 90 →
  95 → 97%, and every seed replays the full schedule (pruning to 97% in one shot collapses to
  chance). Element-wise pruning of an embedding table doesn't shrink its shape, so the
  embedding is handled in Phase 3 instead.
- **Fair comparison.** Every architectural variant has a matching control: a no-teacher
  control for distillation, and an equal-parameter control for the whole pipeline.
- **Distillation across vocabularies.** The student (4k tokens) and the teacher (20k tokens)
  tokenize the same review differently. The AFD variant therefore attends from each student
  timestep to all teacher timesteps rather than matching them one to one.
- **ONNX export.** `pack_padded_sequence` can't be traced to ONNX. `src/phase5_onnx.py`
  rewrites each BiLSTM layer as two unidirectional LSTMs with the trained weights. A per-row
  index gather reverses only the real tokens before the backward LSTM, so padding never enters
  its recurrence (max logit difference ~1e-6). Export uses the legacy TorchScript exporter,
  because ONNX Runtime's quantizer rejects the dynamo-exported graph.

## Limitations

- **One model, one dataset, one task.** The argument depends on the embedding holding most of
  the parameters (88% here). Transfer to Transformers, multi-class or multilingual tasks is
  untested.
- **Hardware.** Latency was measured on one laptop-class x86 CPU, at batch size 1 on a single
  thread. Peak memory and energy weren't measured.
- **Statistics.** Final configurations use three seeds, so the interaction estimate is
  indicative rather than a formal test. The exploratory sweeps, the embedding-quantized model
  and the equal-parameter ONNX result are single runs.
- **Method coverage.** The 97% mask was found on the 20k model and transferred to the 4k
  student. Structured pruning wasn't gate-aware. Pruned models were stored densely, so sparse
  formats and kernels weren't measured. AFD used one untuned configuration, and QAT was
  fine-tuned on a 20k-review subset only.
- **Fixed length.** The exported ONNX graph is padded to 170 tokens, so it doesn't get faster
  on short reviews.

## Citation

```bibtex
@misc{chaudhary2026weights,
  title         = {Where the Weights Are: Embedding-Aware Pruning, Distillation, and
                   Quantization of BiLSTM Sentiment Classifiers for CPU Deployment},
  author        = {Chaudhary, Dharmendra Singh and Marasini, Bipin Kumar and
                   Dallakoti, Kohinoor and Kathayat, Ramesh and Sapkota, Binod},
  year          = {2026},
  eprint        = {2612.11281},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.11281}
}
```

## Authors

[Dharmendra Singh Chaudhary](https://github.com/dharmendra016)\*, Bipin Kumar Marasini\* · Kohinoor Dallakoti, Ramesh Kathayat ·
Binod Sapkota (supervisor)

\* Joint first authors, equal contribution.

Department of Electronics and Computer Engineering, Thapathali Campus, Institute of
Engineering, Tribhuvan University, Kathmandu, Nepal.

## License

Code and trained models: [MIT](LICENSE). The review dataset is not distributed here and is
not covered by this licence.
