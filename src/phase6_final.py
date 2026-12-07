"""Phase 6: controls and the final comparison table.

Builds the final table from results/*/metrics.json and the saved checkpoints, and trains two
controls:
  1. Equal-parameter control: the student's embedding config (4k vocabulary) trained with
     plain supervised loss, with no pruning and no distillation.
  2. No-KD control: the exact student architecture (same embedding, pruning mask and
     initialization) trained with plain BCE instead of distillation. This isolates the
     contribution of distillation.

Each checkpoint is reported with both its raw file size and its dense-equivalent size
(parameters x 4 bytes). Pruned checkpoints do not shrink on disk without a sparse storage
format; quantized ones do, because quantization changes the stored dtype.

Writes results/phase6/metrics.json, final_table.md and accuracy_vs_size.png.
Run `python -m src.phase6_final --controls-only` to train only the two controls.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import DATASET_DIR, build_dataloaders
from .metrics import is_done, mark_done, save_metrics
from .model import BiLSTMClassifier
from .seed import set_seed
from .train_loop import evaluate_split, fit
from .verify_sparsity import PRUNABLE_KEYS, effective_weight

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase6"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"
FP32_BYTES = 4


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


# --- Checkpoint statistics ---

def describe_checkpoint(path: Path) -> dict:
    """Report raw file size, dense-equivalent size (params x 4 bytes) and sparsity of a
    saved state_dict."""
    path = Path(path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    total_params, zero_params = 0, 0
    seen = set()
    for key in list(sd.keys()):
        base = key[:-5] if key.endswith("_orig") else key
        if base in seen:
            continue
        if key.endswith("_mask"):
            continue
        seen.add(base)
        w = effective_weight(sd, base) if base in PRUNABLE_KEYS else sd.get(base)
        if w is None:
            continue
        total_params += w.numel()
        zero_params += int((w == 0).sum().item())

    return {
        "checkpoint": str(path),
        "raw_file_bytes": path.stat().st_size,
        "dense_equivalent_bytes": total_params * FP32_BYTES,
        "total_params": total_params,
        "nonzero_params": total_params - zero_params,
        "sparsity": zero_params / total_params if total_params else 0.0,
    }


def _cached(ckpt_path: Path) -> dict | None:
    """Return cached metrics for an already-trained control, or None."""
    sidecar = ckpt_path.with_suffix(".metrics.json")
    if ckpt_path.exists() and sidecar.exists():
        print(f"{ckpt_path.name} already trained, reusing cached result.")
        return load_json(sidecar)
    return None


def _cache(ckpt_path: Path, test_metrics: dict) -> None:
    save_metrics(test_metrics, ckpt_path.with_suffix(".metrics.json"))


# --- Equal-parameter control ---

def run_equal_size_control(device) -> tuple[dict, Path]:
    ckpt_path = CHECKPOINT_DIR / "phase6_equal_size_control.pt"
    cached = _cached(ckpt_path)
    if cached is not None:
        return cached, ckpt_path

    p4 = load_json(RESULTS_ROOT / "phase4" / "metrics.json")
    kwargs = p4["student_config"]["kwargs"]
    dataset_dir = DATASET_DIR / f"vocab{kwargs['vocab_size']}" if "vocab_size" in kwargs else DATASET_DIR

    set_seed(42)
    model = BiLSTMClassifier(**kwargs)
    model.to(device)
    loaders = build_dataloaders(batch_size=1024, seed=42, num_workers=0, dataset_dir=dataset_dir)

    result = fit(model, loaders["train"], loaders["val"], device, max_epochs=20, patience=3,
                 lr=1e-3, log_prefix="[equal_size_control] ")
    model.load_state_dict(result.best_state_dict)
    test_metrics = evaluate_split(model, loaders["test"], device)
    test_metrics["stopped_epoch"] = result.stopped_epoch

    torch.save(model.state_dict(), ckpt_path)
    _cache(ckpt_path, test_metrics)
    return test_metrics, ckpt_path


# --- No-KD control ---

def run_no_kd_control(device) -> tuple[dict, Path]:
    ckpt_path = CHECKPOINT_DIR / "phase6_no_kd_control.pt"
    cached = _cached(ckpt_path)
    if cached is not None:
        return cached, ckpt_path

    from .phase4_distillation import build_student, resolve_sparsity_mask, resolve_student_config

    student_config = resolve_student_config()
    mask_info = resolve_sparsity_mask()
    student = build_student(student_config, mask_info, seed=42, device=device)
    loaders = build_dataloaders(batch_size=1024, seed=42, num_workers=0,
                                 dataset_dir=student_config["dataset_dir"])

    result = fit(student, loaders["train"], loaders["val"], device, max_epochs=20, patience=3,
                 lr=1e-3, log_prefix="[no_kd_control] ")
    student.load_state_dict(result.best_state_dict)
    test_metrics = evaluate_split(student, loaders["test"], device)
    test_metrics["stopped_epoch"] = result.stopped_epoch

    torch.save(student.state_dict(), ckpt_path)
    _cache(ckpt_path, test_metrics)
    return test_metrics, ckpt_path


# --- Final table ---

def build_final_table(device) -> list[dict]:
    rows = []

    p1 = load_json(RESULTS_ROOT / "phase1" / "metrics.json")
    base_ckpt = CHECKPOINT_DIR / "phase1_seed42.pt"
    rows.append({"stage": "baseline", **p1["per_seed"]["42"], **describe_checkpoint(base_ckpt)})

    p2 = load_json(RESULTS_ROOT / "phase2" / "metrics.json")
    knee = p2["unstructured_knee"]
    p2_ckpt = CHECKPOINT_DIR / f"phase2_unstructured_seed42_sparsity{int(knee*100)}.pt"
    rows.append({"stage": f"pruned_{int(knee*100)}pct", **p2["unstructured_sweep"][f"{knee:.2f}"],
                 **describe_checkpoint(p2_ckpt)})

    p3 = load_json(RESULTS_ROOT / "phase3" / "metrics.json")
    winner3 = p3["winner"]
    if winner3.startswith("vocab_") or winner3 == "factorized_rank16":
        p3_ckpt = CHECKPOINT_DIR / f"phase3_winner_{winner3}.pt"
        p3_metrics = p3["candidates"][winner3]
        if p3_ckpt.exists():
            rows.append({"stage": f"embedding_{winner3}", **p3_metrics, **describe_checkpoint(p3_ckpt)})
        else:
            rows.append({"stage": f"embedding_{winner3}", **p3_metrics})
    else:
        rows.append({"stage": f"embedding_{winner3}", **p3["candidates"][winner3]})

    p4 = load_json(RESULTS_ROOT / "phase4" / "metrics.json")
    winner4 = p4["winner_variant"]
    p4_ckpt = CHECKPOINT_DIR / f"phase4_student_{winner4}_seed42.pt"
    p4_metrics = p4["per_variant"][winner4]
    if not p4_ckpt.exists():
        # The seed-42 sweep run was not saved to disk, so use the seed-13 checkpoint and
        # that seed's own metrics, keeping size and accuracy from the same model.
        p4_ckpt = CHECKPOINT_DIR / f"phase4_student_{winner4}_seed13.pt"
        p4_metrics = p4["winner_3seed_stats"]["per_seed"]["13"]
    rows.append({"stage": f"distilled_{winner4}", **p4_metrics, **describe_checkpoint(p4_ckpt)})

    p5_path = RESULTS_ROOT / "phase5" / "metrics.json"
    if p5_path.exists():
        p5 = load_json(p5_path)
        winner5 = p5["winner"]
        rows.append({
            "stage": f"quantized_{winner5}",
            **{k: v for k, v in p5["candidates"][winner5].items() if k != "size_bytes"},
            "raw_file_bytes": p5["candidates"][winner5]["size_bytes"],
            "torch_latency_ms": p5.get("torch_latency_ms"),
            "onnx_latency_ms": p5.get("onnx_latency_ms"),
        })

    p5b_path = RESULTS_ROOT / "phase5_onnx" / "metrics.json"
    if p5b_path.exists():
        p5b = load_json(p5b_path)
        int8 = p5b["int8"]
        rows.append({
            "stage": "quantized_onnx",
            **{k: v for k, v in int8.items() if k not in ("size_bytes", "latency_ms")},
            "raw_file_bytes": int8["size_bytes"],
            "torch_latency_ms": int8["latency_ms"],
        })

    no_kd_metrics, no_kd_ckpt = run_no_kd_control(device)
    rows.append({"stage": "no_kd_control", **no_kd_metrics, **describe_checkpoint(no_kd_ckpt)})

    control_metrics, control_ckpt = run_equal_size_control(device)
    rows.append({"stage": "equal_size_control", **control_metrics, **describe_checkpoint(control_ckpt)})

    return rows


def write_markdown_table(rows: list[dict], path: Path) -> None:
    cols = ["stage", "accuracy", "f1", "roc_auc", "raw_file_bytes", "dense_equivalent_bytes",
            "total_params", "sparsity"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in rows:
        vals = []
        for c in cols:
            v = row.get(c, "")
            if isinstance(v, float):
                v = f"{v:.4f}" if c in ("accuracy", "f1", "roc_auc", "sparsity") else f"{v:,.0f}"
            elif isinstance(v, int):
                v = f"{v:,}"
            vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n")


def plot_accuracy_vs_size(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for row in rows:
        if "accuracy" not in row or "raw_file_bytes" not in row:
            continue
        ax.scatter(row["raw_file_bytes"] / 1e6, row["accuracy"] * 100, s=60)
        ax.annotate(row["stage"], (row["raw_file_bytes"] / 1e6, row["accuracy"] * 100),
                    fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Raw checkpoint size on disk (MB, log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy vs. on-disk model size, by pipeline stage")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_controls_only() -> None:
    """Train only the two controls (they need Phases 1-4, not Phase 5). Results are cached
    and reused by main()."""
    for phase in ("phase1", "phase2", "phase3", "phase4"):
        if not (RESULTS_ROOT / phase / "metrics.json").exists():
            raise SystemExit(f"{phase}/metrics.json missing. The controls need Phases 1-4.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    m1, _ = run_no_kd_control(device)
    print("no_kd_control:", m1)
    m2, _ = run_equal_size_control(device)
    print("equal_size_control:", m2)
    print("\nControls trained and cached.")


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return
    for phase in ("phase1", "phase2", "phase3", "phase4"):
        if not (RESULTS_ROOT / phase / "metrics.json").exists():
            raise SystemExit(f"{phase}/metrics.json missing. Phase 6 needs Phases 1-4.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    rows = build_final_table(device)
    for row in rows:
        print(row["stage"], {k: v for k, v in row.items() if k != "stage"})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_markdown_table(rows, RESULTS_DIR / "final_table.md")
    plot_accuracy_vs_size(rows, RESULTS_DIR / "accuracy_vs_size.png")
    save_metrics({"rows": rows}, RESULTS_DIR / "metrics.json")

    mark_done(RESULTS_DIR)
    print(f"\nPhase 6 DONE marker written to {RESULTS_DIR}")
    print(f"Final table: {RESULTS_DIR / 'final_table.md'}")
    print(f"Plot: {RESULTS_DIR / 'accuracy_vs_size.png'}")


if __name__ == "__main__":
    import sys
    if "--controls-only" in sys.argv:
        run_controls_only()
    else:
        main()
