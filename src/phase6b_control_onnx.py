"""Phase 6b: ONNX Runtime INT8 quantization of the equal-parameter control.

The control is the Phase 3 winner alone (4k vocabulary, no pruning, no distillation). It is
exported and quantized with exactly the same path as the deployed student
(phase5_onnx.py), to test whether pruning and distillation pay off after quantization.
"""
import json
from pathlib import Path

import torch

from .data import build_dataloaders, DATASET_DIR
from .metrics import is_done, mark_done, save_metrics
from .model import BiLSTMClassifier
from .phase5_onnx import (
    NoPackExportWrapper, _ort_session, benchmark_latency, evaluate_onnx,
)
from .seed import set_seed

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase6b_control_onnx"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
CONTROL_CKPT = CHECKPOINT_DIR / "phase6_equal_size_control.pt"
ONNX_FP32_PATH = CHECKPOINT_DIR / "phase6b_control_fp32_nopack.onnx"
ONNX_INT8_PATH = CHECKPOINT_DIR / "phase6b_control_int8_ort.onnx"


def export_and_quantize(fp32_model, sample_ids, sample_lengths) -> None:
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


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return

    set_seed(42)
    p4 = json.load(open(Path(__file__).resolve().parents[1] / "results" / "phase4" / "metrics.json"))
    kwargs = p4["student_config"]["kwargs"]  # same architecture as the control
    dataset_dir = DATASET_DIR / f"vocab{kwargs['vocab_size']}" if "vocab_size" in kwargs else DATASET_DIR

    model = BiLSTMClassifier(**kwargs)
    model.load_state_dict(torch.load(CONTROL_CKPT, map_location="cpu"))
    model.eval()

    loaders = build_dataloaders(batch_size=256, seed=42, num_workers=0, dataset_dir=dataset_dir)
    test_ds = loaders["test"].dataset
    test_ids, test_labels, test_lengths = test_ds.input_ids, test_ds.labels, test_ds.lengths

    print("=== Exporting the equal-parameter control to ONNX and quantizing ===")
    export_and_quantize(model, test_ids[:1], test_lengths[:1])
    print(f"FP32 ONNX: {ONNX_FP32_PATH} ({ONNX_FP32_PATH.stat().st_size/1e3:.1f} KB)")
    print(f"INT8 ONNX: {ONNX_INT8_PATH} ({ONNX_INT8_PATH.stat().st_size/1e3:.1f} KB)")

    sess_fp32 = _ort_session(ONNX_FP32_PATH)
    sess_int8 = _ort_session(ONNX_INT8_PATH)

    print("\n=== Full test-set accuracy (batch size 1) ===")
    fp32_metrics = evaluate_onnx(sess_fp32, test_ids, test_lengths, test_labels)
    fp32_metrics["size_bytes"] = ONNX_FP32_PATH.stat().st_size
    print(f"ORT FP32:  {fp32_metrics}")
    int8_metrics = evaluate_onnx(sess_int8, test_ids, test_lengths, test_labels)
    int8_metrics["size_bytes"] = ONNX_INT8_PATH.stat().st_size
    print(f"ORT INT8:  {int8_metrics}")

    print("\n=== Latency: single-thread CPU, batch size 1 ===")
    int8_latency = benchmark_latency(sess_int8, test_ids, test_lengths)
    print(f"ORT INT8 latency: {int8_latency}")

    summary = {
        "fp32": fp32_metrics,
        "int8": {**int8_metrics, "latency_ms": int8_latency},
        "note": "Equal-parameter control (Phase 3 winner alone, unpruned, undistilled), "
                "quantized via the identical ONNX Runtime INT8 path used for the deployed "
                "(pruned+distilled) student in phase5_onnx.py, for direct comparison.",
    }
    save_metrics(summary, RESULTS_DIR / "metrics.json")
    mark_done(RESULTS_DIR)
    print(f"\nPhase 6b DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
