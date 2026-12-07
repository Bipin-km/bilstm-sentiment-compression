"""Phase 5: INT8 quantization of the Phase 4 student, in PyTorch.

Compares three approaches, all on CPU:
  1. Dynamic quantization of the LSTM and Linear layers (torch.ao.quantization.quantize_dynamic).
     No calibration needed; suits RNNs, whose activation ranges vary across timesteps.
  2. Static post-training quantization, using torch.ao.nn.quantizable.LSTM and calibration
     on validation batches.
  3. Quantization-aware training (QAT): the same quantizable LSTM, fine-tuned with
     fake-quantization.

The embedding is not quantized here; it is compressed separately in Phase 3.
The winner's single-thread CPU latency is reported as mean/p50/p95 over repeated runs.
See phase5_onnx.py for the ONNX Runtime deployment path.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.ao.nn.quantizable as nnqable
import torch.ao.quantization as tq
import torch.nn as nn

from .data import DATASET_DIR, build_dataloaders
from .metrics import compute_metrics, is_done, mark_done, save_metrics
from .model import BiLSTMClassifier
from .seed import set_seed
from .verify_sparsity import PRUNABLE_KEYS, effective_weight

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase5"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
PHASE4_METRICS = Path(__file__).resolve().parents[1] / "results" / "phase4" / "metrics.json"

N_CALIBRATION_BATCHES = 20
QAT_EPOCHS = 2
# QAT is a short fine-tune of an already-trained model, so it uses a subset of the data.
# torch.ao.nn.quantizable.LSTM runs a Python loop per timestep and is far slower than
# nn.LSTM; a full-dataset epoch takes hours.
QAT_TRAIN_LIMIT = 20_000
QAT_VAL_LIMIT = 5_000
QAT_BATCH_SIZE = 512
LATENCY_RUNS = 300
LATENCY_BATCH_SIZE = 1


def load_pruned_or_plain_state_dict(model: nn.Module, ckpt_path: Path) -> None:
    """Load a checkpoint that may still hold pruning reparametrization ("<key>_orig" and
    "<key>_mask") into a plain model, using the effective masked weights."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    clean = {}
    for key, value in raw.items():
        if key.endswith("_orig") or key.endswith("_mask"):
            continue
        clean[key] = value
    for key in PRUNABLE_KEYS:
        if f"{key}_orig" in raw:
            clean[key] = effective_weight(raw, key)
    model.load_state_dict(clean)


def resolve_student() -> tuple[BiLSTMClassifier, dict, Path]:
    with open(PHASE4_METRICS) as f:
        p4 = json.load(f)
    winner_variant = p4["winner_variant"]
    kwargs = p4["student_config"]["kwargs"]
    ckpt_path = CHECKPOINT_DIR / f"phase4_student_{winner_variant}_seed42.pt"
    if not ckpt_path.exists():
        # Only the seed-13 and seed-1337 re-runs are saved to disk.
        ckpt_path = CHECKPOINT_DIR / f"phase4_student_{winner_variant}_seed13.pt"
    model = BiLSTMClassifier(**kwargs)
    load_pruned_or_plain_state_dict(model, ckpt_path)
    dataset_dir = (
        DATASET_DIR / f"vocab{kwargs['vocab_size']}" if "vocab_size" in kwargs else DATASET_DIR
    )
    return model, p4, dataset_dir


# --- Quantizable model for static PTQ and QAT ---

class QuantizableBiLSTM(nn.Module):
    """BiLSTMClassifier with its LSTMs replaced by torch.ao.nn.quantizable.LSTM.

    A plain nn.LSTM supports only dynamic quantization. The quantizable LSTMs must be built
    with LSTM.from_float(), which wires up the observers on the gate layers; constructing
    them by hand and copying weights breaks conversion.
    """

    def __init__(self, base: BiLSTMClassifier):
        super().__init__()
        self.embedding = base.embedding
        self.embedding_proj = base.embedding_proj
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()
        self.bilstm1 = base.bilstm1  # replaced in prepare_lstms()
        self.bilstm2 = base.bilstm2
        self.dropout = base.dropout
        self.fc1 = base.fc1
        self.act = base.act
        self.fc2 = base.fc2

    def prepare_lstms(self, qconfig, training: bool) -> None:
        """Replace both LSTMs with prepared quantizable LSTMs.

        training=True prepares for QAT (fake-quant), False for static PTQ (observers).
        Call this before tq.prepare / tq.prepare_qat on the rest of the model.
        """
        self.bilstm1.qconfig = qconfig
        self.bilstm2.qconfig = qconfig
        self.bilstm1.train(training)
        self.bilstm2.train(training)
        self.bilstm1 = nnqable.LSTM.from_float(self.bilstm1, qconfig=qconfig)
        self.bilstm2 = nnqable.LSTM.from_float(self.bilstm2, qconfig=qconfig)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # The quantizable LSTM does not accept PackedSequence, so the full padded sequence
        # is processed. Accuracy is compared with an FP32 model evaluated the same way.
        embedded = self.embedding(input_ids)
        if self.embedding_proj is not None:
            embedded = self.embedding_proj(embedded)
        embedded = self.quant(embedded)
        out1, _ = self.bilstm1(embedded)
        _, (h_n2, _) = self.bilstm2(out1)
        final = torch.cat([h_n2[0], h_n2[1]], dim=-1)
        # fc1/fc2 become quantized Linear layers, so dequantize only after fc2.
        x = self.dropout(final)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x).squeeze(-1)
        logits = self.dequant(logits)
        return logits


def evaluate_fixed_len(model, loader, device=torch.device("cpu")) -> dict:
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for input_ids, labels, lengths in loader:
            logits = model(input_ids.to(device), lengths.to(device))
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.numpy())
    return compute_metrics(np.concatenate(all_labels), np.concatenate(all_probs))


def model_size_bytes(model: nn.Module) -> int:
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


# --- Quantization approaches ---

def run_dynamic_quant(fp32_model: BiLSTMClassifier) -> nn.Module:
    fp32_model.eval()
    return tq.quantize_dynamic(fp32_model, {nn.LSTM, nn.Linear}, dtype=torch.qint8)


def run_static_ptq(fp32_model: BiLSTMClassifier, calib_loader) -> QuantizableBiLSTM:
    qmodel = QuantizableBiLSTM(fp32_model)
    qmodel.eval()
    qconfig = tq.get_default_qconfig("x86")
    qmodel.prepare_lstms(qconfig, training=False)
    qmodel.embedding.qconfig = None
    if qmodel.embedding_proj is not None:
        qmodel.embedding_proj.qconfig = None
    qmodel.qconfig = qconfig
    tq.prepare(qmodel, inplace=True)
    with torch.no_grad():
        for i, (input_ids, _, lengths) in enumerate(calib_loader):
            if i >= N_CALIBRATION_BATCHES:
                break
            qmodel(input_ids, lengths)
    tq.convert(qmodel, inplace=True)
    return qmodel


def run_qat(fp32_model: BiLSTMClassifier, train_loader, val_loader) -> QuantizableBiLSTM:
    qmodel = QuantizableBiLSTM(fp32_model)
    qconfig = tq.get_default_qat_qconfig("x86")
    qmodel.prepare_lstms(qconfig, training=True)

    # The LSTMs are already prepared by from_float(). Running tq.prepare_qat() over them
    # again breaks their internal fake-quant setup, so detach them while preparing the
    # rest of the model and reattach afterwards.
    real_bilstm1, real_bilstm2 = qmodel.bilstm1, qmodel.bilstm2
    qmodel.bilstm1 = nn.Identity()
    qmodel.bilstm2 = nn.Identity()
    qmodel.fc1.qconfig = qconfig
    qmodel.fc2.qconfig = qconfig
    qmodel.quant.qconfig = qconfig
    qmodel.dequant.qconfig = qconfig
    qmodel.train()
    tq.prepare_qat(qmodel, inplace=True)
    qmodel.bilstm1 = real_bilstm1
    qmodel.bilstm2 = real_bilstm2

    optimizer = torch.optim.Adam(qmodel.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(QAT_EPOCHS):
        qmodel.train()
        for input_ids, labels, lengths in train_loader:
            logits = qmodel(input_ids, lengths)
            loss = criterion(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val_metrics = evaluate_fixed_len(qmodel, val_loader)
        print(f"[QAT] epoch {epoch+1}/{QAT_EPOCHS} val_acc={val_metrics['accuracy']:.4f}")

    qmodel.eval()
    tq.convert(qmodel, inplace=True)
    return qmodel


# --- Latency benchmark ---

def benchmark_latency(forward_fn, sample_batch, n_runs=LATENCY_RUNS) -> dict:
    torch.set_num_threads(1)
    for _ in range(10):  # warmup
        forward_fn(*sample_batch)
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        forward_fn(*sample_batch)
        times.append((time.perf_counter() - start) * 1000)  # ms
    times = np.array(times)
    return {
        "mean_ms": float(times.mean()),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "n_runs": n_runs,
    }


def export_onnx(model: nn.Module, sample_input_ids, sample_lengths, out_path: Path) -> None:
    model.eval()
    torch.onnx.export(
        model, (sample_input_ids, sample_lengths), str(out_path),
        input_names=["input_ids", "lengths"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch"}, "lengths": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return
    if not PHASE4_METRICS.exists():
        raise SystemExit("Phase 5 needs results from Phase 4. Run it first.")

    set_seed(42)
    fp32_model, p4_summary, dataset_dir = resolve_student()
    loaders = build_dataloaders(batch_size=256, seed=42, num_workers=0, dataset_dir=dataset_dir)

    print("=== FP32 student (reference) ===")
    fp32_metrics = evaluate_fixed_len(fp32_model, loaders["test"])
    fp32_metrics["size_bytes"] = model_size_bytes(fp32_model)
    print(fp32_metrics)

    print("\n=== Dynamic quantization ===")
    # Quantize a fresh copy so fp32_model stays unchanged for the other methods.
    fresh = BiLSTMClassifier(**p4_summary["student_config"]["kwargs"])
    ckpt_path = CHECKPOINT_DIR / "phase4_student_dyn_ref.pt"
    torch.save(fp32_model.state_dict(), ckpt_path)
    fresh.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    dyn_model = run_dynamic_quant(fresh)
    dyn_metrics = evaluate_fixed_len(dyn_model, loaders["test"])
    dyn_metrics["size_bytes"] = model_size_bytes(dyn_model)
    print(dyn_metrics)

    print("\n=== Static PTQ ===")
    ptq_model = run_static_ptq(fp32_model, loaders["val"])
    ptq_metrics = evaluate_fixed_len(ptq_model, loaders["test"])
    ptq_metrics["size_bytes"] = model_size_bytes(ptq_model)
    print(ptq_metrics)

    print("\n=== QAT ===")
    qat_loaders = build_dataloaders(
        batch_size=QAT_BATCH_SIZE, seed=42, num_workers=0, dataset_dir=dataset_dir,
        limit=QAT_TRAIN_LIMIT,
    )
    qat_val_loader = build_dataloaders(
        batch_size=QAT_BATCH_SIZE, seed=42, num_workers=0, dataset_dir=dataset_dir,
        limit=QAT_VAL_LIMIT,
    )["val"]
    qat_model = run_qat(fp32_model, qat_loaders["train"], qat_val_loader)
    qat_metrics = evaluate_fixed_len(qat_model, loaders["test"])
    qat_metrics["size_bytes"] = model_size_bytes(qat_model)
    print(qat_metrics)

    candidates = {"fp32": fp32_metrics, "dynamic": dyn_metrics, "static_ptq": ptq_metrics, "qat": qat_metrics}
    winner = max(
        (k for k in candidates if k != "fp32"),
        key=lambda k: candidates[k]["accuracy"] - 0.05 * (candidates[k]["size_bytes"] / candidates["fp32"]["size_bytes"]),
    )
    print(f"\nWinner: {winner}")

    sample_ids, sample_labels, sample_lengths = next(iter(
        build_dataloaders(batch_size=LATENCY_BATCH_SIZE, seed=42, num_workers=0, dataset_dir=dataset_dir)["test"]
    ))
    winner_model = {"dynamic": dyn_model, "static_ptq": ptq_model, "qat": qat_model}[winner]

    print("\n=== Latency: PyTorch winner model (single-thread CPU) ===")
    torch_latency = benchmark_latency(lambda ids, lengths: winner_model(ids, lengths), (sample_ids, sample_lengths))
    print(torch_latency)

    onnx_path = CHECKPOINT_DIR / "phase5_winner.onnx"
    onnx_latency = None
    try:
        export_onnx(winner_model, sample_ids, sample_lengths, onnx_path)
        import onnxruntime as ort
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options, providers=["CPUExecutionProvider"])

        def onnx_forward(ids, lengths):
            sess.run(None, {"input_ids": ids.numpy(), "lengths": lengths.numpy()})

        print("\n=== Latency: ONNX Runtime (single-thread CPU) ===")
        onnx_latency = benchmark_latency(onnx_forward, (sample_ids, sample_lengths))
        print(onnx_latency)
    except Exception as e:
        print(f"ONNX export of the PyTorch-quantized model failed (see phase5_onnx.py): {e}")

    summary = {
        "candidates": candidates,
        "winner": winner,
        "torch_latency_ms": torch_latency,
        "onnx_latency_ms": onnx_latency,
    }
    save_metrics(summary, RESULTS_DIR / "metrics.json")
    mark_done(RESULTS_DIR)
    print(f"\nPhase 5 DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
