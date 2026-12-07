"""Phase 5 supplement: latency of every PyTorch quantization candidate, and parameter counts.

Rebuilds the FP32, dynamic, static-PTQ and QAT models with the functions from
phase5_quantization.py and measures single-thread CPU latency for each. The QAT model is
built without its fine-tuning epochs, since weight values do not affect latency.
Also counts the stored elements of the dynamically quantized model, to confirm that
quantization changes storage type, not the number of weights.
"""
import json
from pathlib import Path

import torch
import torch.ao.quantization as tq

from .data import build_dataloaders
from .phase5_quantization import (
    CHECKPOINT_DIR,
    LATENCY_BATCH_SIZE,
    N_CALIBRATION_BATCHES,
    QuantizableBiLSTM,
    benchmark_latency,
    model_size_bytes,
    resolve_student,
    run_dynamic_quant,
    run_static_ptq,
)
from .model import BiLSTMClassifier
from .seed import set_seed

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase5_supplementary"


def count_params(model: torch.nn.Module) -> dict:
    """Count elements in parameters and buffers.

    Quantized layers store their weights as buffers, so parameters() alone undercounts.
    The few scale/zero-point scalars also counted are negligible.
    """
    n_params = sum(p.numel() for p in model.parameters())
    n_buffers = sum(b.numel() for b in model.buffers())
    return {"param_numel": n_params, "buffer_numel": n_buffers, "total_numel": n_params + n_buffers}


def build_qat_structure_only(fp32_model: BiLSTMClassifier) -> QuantizableBiLSTM:
    """Build the converted QAT model exactly as run_qat() does, but skip fine-tuning."""
    qmodel = QuantizableBiLSTM(fp32_model)
    qconfig = tq.get_default_qat_qconfig("x86")
    qmodel.prepare_lstms(qconfig, training=True)
    real_bilstm1, real_bilstm2 = qmodel.bilstm1, qmodel.bilstm2
    qmodel.bilstm1 = torch.nn.Identity()
    qmodel.bilstm2 = torch.nn.Identity()
    qmodel.fc1.qconfig = qconfig
    qmodel.fc2.qconfig = qconfig
    qmodel.quant.qconfig = qconfig
    qmodel.dequant.qconfig = qconfig
    qmodel.train()
    tq.prepare_qat(qmodel, inplace=True)
    qmodel.bilstm1 = real_bilstm1
    qmodel.bilstm2 = real_bilstm2
    qmodel.eval()
    tq.convert(qmodel, inplace=True)
    return qmodel


def main() -> None:
    set_seed(42)
    fp32_model, p4_summary, dataset_dir = resolve_student()
    fp32_model.eval()

    print("Building dynamic-quantized model...")
    fresh = BiLSTMClassifier(**p4_summary["student_config"]["kwargs"])
    ckpt_path = CHECKPOINT_DIR / "phase4_student_dyn_ref.pt"
    if not ckpt_path.exists():
        torch.save(fp32_model.state_dict(), ckpt_path)
    fresh.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    dyn_model = run_dynamic_quant(fresh)

    print("Building static-PTQ model...")
    val_loader = build_dataloaders(
        batch_size=256, seed=42, num_workers=0, dataset_dir=dataset_dir
    )["val"]
    fresh_for_ptq = BiLSTMClassifier(**p4_summary["student_config"]["kwargs"])
    fresh_for_ptq.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    ptq_model = run_static_ptq(fresh_for_ptq, val_loader)

    print("Building QAT model (without fine-tuning)...")
    fresh_for_qat = BiLSTMClassifier(**p4_summary["student_config"]["kwargs"])
    fresh_for_qat.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    qat_model = build_qat_structure_only(fresh_for_qat)

    sample_ids, sample_labels, sample_lengths = next(iter(
        build_dataloaders(batch_size=LATENCY_BATCH_SIZE, seed=42, num_workers=0, dataset_dir=dataset_dir)["test"]
    ))

    results = {}
    for name, model in [("fp32", fp32_model), ("dynamic", dyn_model),
                         ("static_ptq", ptq_model), ("qat", qat_model)]:
        print(f"\n=== {name}: latency ===")
        latency = benchmark_latency(lambda ids, lengths, m=model: m(ids, lengths), (sample_ids, sample_lengths))
        print(latency)
        results[name] = {"latency_ms": latency, "size_bytes": model_size_bytes(model)}

    print("\n=== dynamic-quantized model: parameter count ===")
    dyn_params = count_params(dyn_model)
    fp32_params = count_params(fp32_model)
    print("fp32:", fp32_params)
    print("dynamic:", dyn_params)
    results["param_counts"] = {"fp32": fp32_params, "dynamic": dyn_params}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWritten to {RESULTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
