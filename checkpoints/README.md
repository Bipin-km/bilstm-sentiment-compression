# Checkpoints

A curated subset of the trained models (the full sweep, every seed and sparsity level, is
~194 MB and was left out). PyTorch files are `state_dict`s for `src.model.BiLSTMClassifier`.

| File | What it is | Test acc. |
|---|---|---|
| `init_seed42.pt` | Random init, the lottery-ticket rewind point | – |
| `phase1_seed42.pt` | Baseline BiLSTM, 20k vocab, 1.45M params | 94.31% |
| `phase2_unstructured_seed42_sparsity97.pt` | Baseline with 97% of BiLSTM+Dense weights pruned (masks not finalized) | 94.08% |
| `phase3_winner_vocab_4000.pt` | Baseline architecture, 4k vocab | 94.13% |
| `phase4_student_vanilla_seed13.pt` | Final student: 4k vocab + 97% pruned + vanilla KD | 93.80% |
| `phase6_no_kd_control.pt` | Same student, trained without a teacher | 93.51% |
| `phase6_equal_size_control.pt` | Equal-parameter control (4k vocab, unpruned, no KD) | 94.13% |
| `phase5_student_fp32_nopack.onnx` | Final student exported to ONNX (FP32) | 93.80% |
| **`phase5_student_int8_ort.onnx`** | **Deployed model: ONNX Runtime dynamic INT8, 1.24 MB** | **93.80%** |
| `phase6b_control_int8_ort.onnx` | Equal-parameter control, same INT8 path | 94.14% |
| `phase6c_int8_ort_with_gather.onnx` | Student with the embedding quantized too, 472 KB | 93.79% |

ONNX models take `input_ids` (int64 `[1, 170]`) and `lengths` (int64 `[1]`) and return one
logit. Use `tokenizers/spm_vocab4000.model` for every 4k-vocab model. See `../predict.py`.
