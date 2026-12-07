"""Phase 6c: INT8-quantize the embedding table of the deployed ONNX model as well.

phase5_onnx.py quantizes only LSTM/MatMul/Gemm ops, leaving the 1.02 MB FP32 embedding as
most of the 1.24 MB model. Adding "Gather" (the ONNX op for an embedding lookup) to
op_types_to_quantize quantizes the embedding too. This script measures the resulting size,
accuracy and latency.
"""
import json
from pathlib import Path

import torch

from .data import build_dataloaders, DATASET_DIR
from .metrics import is_done, mark_done, save_metrics
from .phase5_onnx import NoPackExportWrapper, _ort_session, benchmark_latency, evaluate_onnx
from .phase5_quantization import resolve_student
from .seed import set_seed

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase6c_embedding_quant"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
ONNX_FP32_PATH = CHECKPOINT_DIR / "phase6c_fp32_nopack.onnx"
ONNX_INT8_GATHER_PATH = CHECKPOINT_DIR / "phase6c_int8_ort_with_gather.onnx"


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return

    set_seed(42)
    fp32_model, p4_summary, dataset_dir = resolve_student()
    loaders = build_dataloaders(batch_size=256, seed=42, num_workers=0, dataset_dir=dataset_dir)
    test_ds = loaders["test"].dataset
    test_ids, test_labels, test_lengths = test_ds.input_ids, test_ds.labels, test_ds.lengths

    wrapper = NoPackExportWrapper(fp32_model)
    wrapper.eval()
    torch.onnx.export(
        wrapper, (test_ids[:1], test_lengths[:1]), str(ONNX_FP32_PATH),
        input_names=["input_ids", "lengths"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )

    from onnxruntime.quantization import quantize_dynamic, QuantType

    result = {"attempted_op_types": ["LSTM", "MatMul", "Gemm", "Gather"]}
    try:
        quantize_dynamic(
            str(ONNX_FP32_PATH), str(ONNX_INT8_GATHER_PATH), weight_type=QuantType.QInt8,
            op_types_to_quantize=["LSTM", "MatMul", "Gemm", "Gather"],
        )
        result["export_succeeded"] = True
        size_bytes = ONNX_INT8_GATHER_PATH.stat().st_size
        result["size_bytes"] = size_bytes
        print(f"Quantize-with-Gather succeeded: {size_bytes/1e3:.1f} KB "
              f"(vs. 1240.2 KB excluding the embedding)")

        sess = _ort_session(ONNX_INT8_GATHER_PATH)
        print("Evaluating the full test set (batch size 1, takes several minutes)...")
        metrics = evaluate_onnx(sess, test_ids, test_lengths, test_labels)
        result.update(metrics)
        print(f"Accuracy with embedding quantized: {metrics}")

        latency = benchmark_latency(sess, test_ids, test_lengths)
        result["latency_ms"] = latency
        print(f"Latency: {latency}")
    except Exception as e:
        result["export_succeeded"] = False
        result["error_type"] = type(e).__name__
        result["error"] = str(e)
        print(f"Quantize-with-Gather FAILED: {type(e).__name__}: {e}")

    save_metrics(result, RESULTS_DIR / "metrics.json")
    mark_done(RESULTS_DIR)
    print(f"\nPhase 6c DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
