# Where the Weights Actually Are

**Pruning, Embedding Compression, Distillation and Quantization for BiLSTM Sentiment Classification**

[![Paper](https://img.shields.io/badge/Paper-blue)](https://doi.org/10.0000/placeholder)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code, trained models and raw metrics for a controlled study of how four
compression families interact on a BiLSTM sentiment classifier trained on 2 million Amazon
reviews. The final model is **4.7× smaller (5.82 MB → 1.24 MB)**, loses **0.53 accuracy
points**, and runs in **~1 ms per review** on one CPU thread.

> 📄 **Paper:** [Where the Weights Actually Are: Pruning, Embedding Compression, Distillation,
> and Quantization for BiLSTM Sentiment Classification](https://doi.org/10.0000/placeholder)
> (2026)

![Pipeline overview](figures/fig_pipeline_overview.png)

---

## Key findings

1. **The embedding table is the model.** 88% of the 1.45M parameters sit in the 20k × 64
   embedding table. Pruning **97%** of the BiLSTM and dense weights costs only 0.27 points, but
   it can't shrink the file. Those layers are only 12% of the model, so even a perfect sparse
   format saves at most 12%.
2. **Shrinking the vocabulary is the best lever.** Retraining SentencePiece at 4,000 tokens
   instead of 20,000 cuts total size **3.4×** for **0.14 points**.
3. **Compression costs don't add up.** Pruning plus a smaller vocabulary costs **0.79 points**,
   almost double the 0.41 points you'd expect from summing their separate costs. Knowledge
   distillation recovers 0.29 points of that.
4. **ONNX Runtime INT8 is the best deployment path.** The distilled student keeps its FP32
   accuracy (93.80%) at 1.24 MB, with **1.08 ms** mean single-thread latency. PyTorch dynamic
   quantization of the same model takes 4.14 ms.
5. **Negative result: doing less wins.** An *equal-parameter control* (4k vocabulary only, no
   pruning, no distillation), quantized the same way, beats the full pipeline on accuracy
   (94.14%), size (1.24 MB) and latency (0.90 ms). At this scale, pruning and distillation
   don't pay for themselves.

## Results

Test set: 300,000 held-out reviews, balanced. ± is the std over 3 seeds (42, 13, 1337).

| Stage | Accuracy | Size on disk | Params |
|---|---|---|---|
| Baseline BiLSTM (20k vocab) | 94.33 ± 0.03% | 5.82 MB | 1.45M |
| + LTH pruning, 97% of BiLSTM/Dense | 94.06 ± 0.05% | 5.82 MB¹ | 1.45M |
| Vocabulary 20k → 4k | 94.19 ± 0.05% | 1.73 MB | 430K |
| Pruned + 4k vocab, no teacher (control) | 93.54 ± 0.02% | 1.72 MB¹ | 430K |
| Pruned + 4k vocab + vanilla KD (student) | 93.83 ± 0.10% | 1.72 MB¹ | 430K |
| **Student → ONNX Runtime INT8 (deployed)** | **93.80%** | **1.24 MB** | — |
| Equal-parameter control → ONNX INT8 | 94.14% | 1.24 MB | — |
| Student, embedding quantized too | 93.79% | 0.47 MB | — |

¹ Size as a dense tensor. A sparse format could save at most 12%. Raw `torch.save` files with
unfinalized pruning masks are larger (e.g. 7.18 MB for the pruned baseline).

The paper also covers structured pruning (which collapses past 70%), low-rank factorized
embeddings, FitNets and attention-feature distillation, static PTQ and QAT. Every number
above comes from the `metrics.json` files in [`results/`](results/).

<table>
<tr>
<td><img src="figures/fig_accuracy_vs_size.png" alt="Accuracy vs. model size"></td>
<td><img src="figures/fig_interaction_effect.png" alt="Interaction effect"></td>
</tr>
<tr>
<td align="center"><sub>Accuracy vs. size for every stage and control</sub></td>
<td align="center"><sub>Combined cost vs. the sum of separate costs</sub></td>
</tr>
<tr>
<td><img src="figures/fig_pruning_sweep.png" alt="Pruning sweep"></td>
<td><img src="figures/fig_embedding_compression.png" alt="Embedding compression"></td>
</tr>
<tr>
<td align="center"><sub>LTH pruning sweep, unstructured vs. structured</sub></td>
<td align="center"><sub>Embedding compression methods</sub></td>
</tr>
<tr>
<td><img src="figures/fig_kd_variants.png" alt="Distillation variants"></td>
<td><img src="figures/fig_quantization.png" alt="Quantization"></td>
</tr>
<tr>
<td align="center"><sub>Distillation objectives</sub></td>
<td align="center"><sub>Quantization methods</sub></td>
</tr>
</table>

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
├── checkpoints/            # selected trained models, see checkpoints/README.md
├── tokenizers/             # SentencePiece models (20k and 4k vocabulary)
└── docs/DATASET.md         # dataset provenance and statistics
```

## Reproducing the pipeline

Use Python ≥ 3.10 (results were produced with Python 3.14, PyTorch 2.12, CUDA 12.6 on an
RTX 3050 4 GB).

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

The figures can be rebuilt from the included results, without the dataset:

```bash
python scripts/make_figures.py
```

## Notes on method

- **Pruning scope.** LTH magnitude pruning targets only the BiLSTM and dense weights, with
  weight rewinding to the seed-42 initialization. Element-wise pruning of an embedding table
  doesn't shrink its shape, so the embedding is handled in Phase 3 instead.
- **Fair comparison.** Every architectural variant has a matching control: a no-teacher
  control for distillation, and an equal-parameter control for the whole pipeline.
- **ONNX export.** `pack_padded_sequence` can't be traced to ONNX. `src/phase5_onnx.py`
  replaces it with an equivalent reverse-index gather (max logit difference ~1e-6) and uses
  the legacy TorchScript exporter, because ONNX Runtime's quantizer rejects the dynamo-exported
  graph.

## Citation

```bibtex
@article{marasini2026weights,
  title   = {Where the Weights Actually Are: Pruning, Embedding Compression, Distillation,
             and Quantization for BiLSTM Sentiment Classification},
  author  = {Marasini, Bipin Kumar and Chaudhary, Dharmendra Singh and Dallakoti, Kohinoor
             and Kathayat, Ramesh and Sapkota, Binod},
  year    = {2026},
  url     = {https://doi.org/10.0000/placeholder}
}
```

## Authors

Bipin Kumar Marasini, Dharmendra Singh Chaudhary (primary authors) · Kohinoor Dallakoti,
Ramesh Kathayat (co-authors) · Binod Sapkota (supervisor)

## License

Code and trained models: [MIT](LICENSE). The review dataset is not distributed here and is
not covered by this licence.
