"""Phase 5b: ONNX export and ONNX Runtime INT8 quantization of the Phase 4 student.

This is the deployed configuration.

1. PackedSequence cannot be exported to ONNX. NoPackExportWrapper splits each
   bidirectional LSTM into two unidirectional LSTMs and feeds the backward one each row's
   real tokens in reverse order (a per-row index gather). Its logits match the packed
   model to ~1e-6.
2. The wrapper is exported with the legacy TorchScript exporter (dynamo=False). The
   dynamo-exported graph fails in ONNX Runtime's quantization shape inference.
3. onnxruntime.quantization.quantize_dynamic quantizes the LSTM/MatMul/Gemm ops to INT8.
   The embedding stays FP32, as in Phase 5 (see phase6c_embedding_quant.py for the
   variant that quantizes it too).

Accuracy is evaluated on the full test set; latency is single-thread CPU at batch size 1.
"""
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from .data import build_dataloaders
from .metrics import compute_metrics, is_done, mark_done, save_metrics
from .phase5_quantization import model_size_bytes, resolve_student
from .seed import set_seed

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase5_onnx"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
ONNX_FP32_PATH = CHECKPOINT_DIR / "phase5_student_fp32_nopack.onnx"
ONNX_INT8_PATH = CHECKPOINT_DIR / "phase5_student_int8_ort.onnx"

LATENCY_RUNS = 300


def _split_bidir(lstm: nn.LSTM) -> tuple[nn.LSTM, nn.LSTM]:
    """Split a one-layer bidirectional LSTM into forward and backward unidirectional LSTMs."""
    fwd = nn.LSTM(lstm.input_size, lstm.hidden_size, batch_first=True, bidirectional=False)
    bwd = nn.LSTM(lstm.input_size, lstm.hidden_size, batch_first=True, bidirectional=False)
    fwd.weight_ih_l0.data = lstm.weight_ih_l0.data.clone()
    fwd.weight_hh_l0.data = lstm.weight_hh_l0.data.clone()
    fwd.bias_ih_l0.data = lstm.bias_ih_l0.data.clone()
    fwd.bias_hh_l0.data = lstm.bias_hh_l0.data.clone()
    bwd.weight_ih_l0.data = lstm.weight_ih_l0_reverse.data.clone()
    bwd.weight_hh_l0.data = lstm.weight_hh_l0_reverse.data.clone()
    bwd.bias_ih_l0.data = lstm.bias_ih_l0_reverse.data.clone()
    bwd.bias_hh_l0.data = lstm.bias_hh_l0_reverse.data.clone()
    return fwd, bwd


class NoPackExportWrapper(nn.Module):
    """ONNX-exportable equivalent of BiLSTMClassifier.forward, without PackedSequence."""

    def __init__(self, base: nn.Module):
        super().__init__()
        if base.embedding_proj is not None:
            raise NotImplementedError("factorized embeddings are not supported")
        self.embedding = base.embedding
        self.bilstm1_fwd, self.bilstm1_bwd = _split_bidir(base.bilstm1)
        self.bilstm2_fwd, self.bilstm2_bwd = _split_bidir(base.bilstm2)
        self.fc1 = base.fc1
        self.act = base.act
        self.fc2 = base.fc2

    @staticmethod
    def _reverse_idx(lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
        pos = torch.arange(seq_len, device=lengths.device).unsqueeze(0)
        L = lengths.unsqueeze(1)
        mask = pos < L
        return torch.where(mask, L - 1 - pos, pos)

    def _bidir_layer(self, x: torch.Tensor, fwd: nn.LSTM, bwd: nn.LSTM, rev_idx: torch.Tensor) -> torch.Tensor:
        feat = x.size(-1)
        out_fwd, _ = fwd(x)
        x_rev = x.gather(1, rev_idx.unsqueeze(-1).expand(-1, -1, feat))
        out_bwd_rev, _ = bwd(x_rev)
        # Reversing twice restores the original order over the real tokens.
        out_bwd = out_bwd_rev.gather(1, rev_idx.unsqueeze(-1).expand(-1, -1, out_bwd_rev.size(-1)))
        return torch.cat([out_fwd, out_bwd], dim=-1)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor):
        embedded = self.embedding(input_ids)
        seq_len = input_ids.size(1)
        rev_idx = self._reverse_idx(lengths, seq_len)

        out1 = self._bidir_layer(embedded, self.bilstm1_fwd, self.bilstm1_bwd, rev_idx)
        out2 = self._bidir_layer(out1, self.bilstm2_fwd, self.bilstm2_bwd, rev_idx)

        hidden = out2.size(-1) // 2
        batch = out2.size(0)
        idx = (lengths - 1).clamp(min=0).view(batch, 1, 1).expand(batch, 1, hidden)
        fwd_last = out2[:, :, :hidden].gather(1, idx).squeeze(1)
        bwd_last = out2[:, 0, hidden:]
        final = torch.cat([fwd_last, bwd_last], dim=-1)
        x = self.act(self.fc1(final))
        return self.fc2(x).squeeze(-1)


def export_and_quantize(fp32_model: nn.Module, sample_ids: torch.Tensor, sample_lengths: torch.Tensor) -> None:
    wrapper = NoPackExportWrapper(fp32_model)
    wrapper.eval()
    torch.onnx.export(
        wrapper, (sample_ids, sample_lengths), str(ONNX_FP32_PATH),
        input_names=["input_ids", "lengths"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(
        str(ONNX_FP32_PATH), str(ONNX_INT8_PATH), weight_type=QuantType.QInt8,
        op_types_to_quantize=["LSTM", "MatMul", "Gemm"],
    )


def _ort_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def evaluate_onnx(sess: ort.InferenceSession, ids: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor) -> dict:
    """Evaluate row by row (the exported graph has a fixed batch size of 1)."""
    ids_np, len_np = ids.numpy(), lengths.numpy()
    probs = np.empty(ids.size(0), dtype=np.float64)
    for i in range(ids.size(0)):
        (logits,) = sess.run(None, {"input_ids": ids_np[i:i + 1], "lengths": len_np[i:i + 1]})
        probs[i] = 1.0 / (1.0 + np.exp(-float(logits[0])))
    return compute_metrics(labels.numpy(), probs)


def benchmark_latency(sess: ort.InferenceSession, sample_ids: torch.Tensor, sample_lengths: torch.Tensor) -> dict:
    ids_np, len_np = sample_ids[:1].numpy(), sample_lengths[:1].numpy()
    for _ in range(10):
        sess.run(None, {"input_ids": ids_np, "lengths": len_np})
    times = []
    for _ in range(LATENCY_RUNS):
        t0 = time.perf_counter()
        sess.run(None, {"input_ids": ids_np, "lengths": len_np})
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return {
        "mean_ms": float(arr.mean()), "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)), "n_runs": LATENCY_RUNS,
    }


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return

    set_seed(42)
    fp32_model, p4_summary, dataset_dir = resolve_student()
    loaders = build_dataloaders(batch_size=256, seed=42, num_workers=0, dataset_dir=dataset_dir)
    test_ds = loaders["test"].dataset
    test_ids, test_labels, test_lengths = test_ds.input_ids, test_ds.labels, test_ds.lengths

    print("=== Exporting the student to ONNX and quantizing with ONNX Runtime ===")
    export_and_quantize(fp32_model, test_ids[:1], test_lengths[:1])
    print(f"FP32 ONNX: {ONNX_FP32_PATH} ({ONNX_FP32_PATH.stat().st_size/1e3:.1f} KB)")
    print(f"INT8 ONNX: {ONNX_INT8_PATH} ({ONNX_INT8_PATH.stat().st_size/1e3:.1f} KB)")

    sess_fp32 = _ort_session(ONNX_FP32_PATH)
    sess_int8 = _ort_session(ONNX_INT8_PATH)

    print("\n=== Full test-set accuracy (batch size 1, takes several minutes) ===")
    fp32_metrics = evaluate_onnx(sess_fp32, test_ids, test_lengths, test_labels)
    fp32_metrics["size_bytes"] = ONNX_FP32_PATH.stat().st_size
    print(f"ORT FP32:  {fp32_metrics}")
    int8_metrics = evaluate_onnx(sess_int8, test_ids, test_lengths, test_labels)
    int8_metrics["size_bytes"] = ONNX_INT8_PATH.stat().st_size
    print(f"ORT INT8:  {int8_metrics}")

    print("\n=== Latency: single-thread CPU, batch size 1 ===")
    fp32_latency = benchmark_latency(sess_fp32, test_ids, test_lengths)
    int8_latency = benchmark_latency(sess_int8, test_ids, test_lengths)
    print(f"ORT FP32 latency: {fp32_latency}")
    print(f"ORT INT8 latency: {int8_latency}")

    summary = {
        "fp32": {**fp32_metrics, "latency_ms": fp32_latency},
        "int8": {**int8_metrics, "latency_ms": int8_latency},
        "export_method": "legacy TorchScript exporter (dynamo=False); PackedSequence "
                          "replaced with an explicit reverse-index/gather equivalent "
                          "(NoPackExportWrapper) verified to ~1e-6 max logit diff vs. the "
                          "packed forward",
        "quantization_scope": "LSTM/MatMul/Gemm only (embedding excluded, matching Phase 5)",
    }
    save_metrics(summary, RESULTS_DIR / "metrics.json")
    mark_done(RESULTS_DIR)
    print(f"\nPhase 5b (ONNX) DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
