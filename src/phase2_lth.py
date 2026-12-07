"""Phase 2: Lottery Ticket Hypothesis pruning of the BiLSTM and dense weights.

Iterative magnitude pruning with weight rewinding to checkpoints/init_seed42.pt. Only the
10 BiLSTM/dense weight tensors are pruned; the embedding is handled separately in Phase 3,
because element-wise pruning of an embedding table does not reduce its size. Each round's
sparsity is re-checked from the saved checkpoint (verify_sparsity.py).

Two sweeps, both seed 42:
  1. Unstructured (global L1 magnitude): cumulative targets 50/70/80/90/95/97%.
  2. Structured (per-tensor L2 norm over whole rows / hidden units): 50/70/90%. Pruning
     is applied as a mask; the LSTM is not physically compacted.

The knee of the unstructured accuracy/sparsity curve is re-run with seeds 13 and 1337.

Rewinding resets only the pruned weight tensors. The embedding and biases keep training
across rounds, so the embedding table is not re-learned from scratch every round.
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.utils.prune as prune

from .data import build_dataloaders
from .metrics import is_done, mark_done, save_metrics
from .model import BiLSTMClassifier
from .seed import set_seed
from .train_loop import evaluate_split, fit
from .verify_sparsity import verify_sparsity

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase2"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
INIT_PATH = CHECKPOINT_DIR / "init_seed42.pt"

# (module attribute path, parameter name) for every Dense+BiLSTM weight tensor.
PRUNABLE = [
    ("fc1", "weight"),
    ("fc2", "weight"),
    ("bilstm1", "weight_ih_l0"),
    ("bilstm1", "weight_hh_l0"),
    ("bilstm1", "weight_ih_l0_reverse"),
    ("bilstm1", "weight_hh_l0_reverse"),
    ("bilstm2", "weight_ih_l0"),
    ("bilstm2", "weight_hh_l0"),
    ("bilstm2", "weight_ih_l0_reverse"),
    ("bilstm2", "weight_hh_l0_reverse"),
]

UNSTRUCTURED_TARGETS = [0.50, 0.70, 0.80, 0.90, 0.95, 0.97]
STRUCTURED_TARGETS = [0.50, 0.70, 0.90]
STAT_SEEDS = [42, 13, 1337]


def relative_amounts(targets: list[float]) -> list[float]:
    """Convert cumulative sparsity targets to per-round prune amounts.

    torch.nn.utils.prune takes `amount` as a fraction of the still-unpruned entries, so
    [0.5, 0.7] becomes [0.5, 0.4].
    """
    amounts = []
    prev = 0.0
    for t in targets:
        amounts.append((t - prev) / (1 - prev))
        prev = t
    return amounts


def get_prunable_params(model):
    return [(getattr(model, mod_name), param_name) for mod_name, param_name in PRUNABLE]


def load_init_tensors():
    sd = torch.load(INIT_PATH, map_location="cpu", weights_only=True)
    return {f"{mod}.{param}": sd[f"{mod}.{param}"].clone() for mod, param in PRUNABLE}


def rewind(model, init_tensors):
    """Reset the pruned weights to their initial values. Masks are kept, so pruned
    entries stay zero."""
    with torch.no_grad():
        for mod_name, param_name in PRUNABLE:
            module = getattr(model, mod_name)
            key = f"{mod_name}.{param_name}"
            orig_param = getattr(module, f"{param_name}_orig", None)
            if orig_param is not None:
                orig_param.copy_(init_tensors[key])
            else:
                getattr(module, param_name).data.copy_(init_tensors[key])


def run_sweep(kind: str, targets: list[float], device, loaders, seed: int = 42) -> dict:
    """Run iterative prune -> rewind -> retrain, one round per cumulative target.

    kind: "unstructured" or "structured". Returns {target_sparsity: test metrics}.
    """
    assert kind in ("unstructured", "structured")
    set_seed(seed)
    model = BiLSTMClassifier()
    model.load_state_dict(torch.load(INIT_PATH, map_location="cpu", weights_only=True))
    model.to(device)

    init_tensors = load_init_tensors()
    amounts = relative_amounts(targets)
    per_target = {}

    for target, amount in zip(targets, amounts):
        params = get_prunable_params(model)
        if kind == "unstructured":
            prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=amount)
        else:
            for module, name in params:
                prune.ln_structured(module, name, amount=amount, n=2, dim=0)

        rewind(model, init_tensors)

        start = time.time()
        result = fit(
            model, loaders["train"], loaders["val"], device,
            max_epochs=15, patience=3, lr=1e-3,
            log_prefix=f"[{kind} target={target:.0%}] ",
        )
        elapsed = time.time() - start
        model.load_state_dict(result.best_state_dict)

        test_metrics = evaluate_split(model, loaders["test"], device)
        test_metrics["stopped_epoch"] = result.stopped_epoch
        test_metrics["train_seconds"] = round(elapsed, 1)

        ckpt_path = CHECKPOINT_DIR / f"phase2_{kind}_seed{seed}_sparsity{int(target*100)}.pt"
        torch.save(model.state_dict(), ckpt_path)

        disk_check = verify_sparsity(ckpt_path)
        test_metrics["target_sparsity"] = target
        test_metrics["disk_verified_sparsity"] = disk_check["combined_sparsity"]
        test_metrics["embedding_sparsity_sanity"] = disk_check["embedding_sparsity_sanity_check"]

        print(
            f"[{kind} target={target:.0%}] test_acc={test_metrics['accuracy']:.4f} "
            f"disk_verified_sparsity={disk_check['combined_sparsity']:.4f} "
            f"(target {target:.2f}) embedding_sanity={disk_check['embedding_sparsity_sanity_check']}"
        )
        assert abs(disk_check["combined_sparsity"] - target) < 0.01, (
            f"sparsity mismatch: disk-verified {disk_check['combined_sparsity']:.4f} vs "
            f"target {target:.4f}"
        )

        per_target[f"{target:.2f}"] = test_metrics

    return per_target


def rerun_winner_all_seeds(kind: str, winner_target: float, device, seed42_result: dict | None = None) -> dict:
    """Re-run the winning sparsity level for every statistical seed.

    Each seed replays the full cumulative schedule up to winner_target. A one-shot prune
    straight to high sparsity does not train (accuracy collapses to chance).

    seed42_result: the seed-42 result from the main sweep, reused instead of recomputed.
    """
    full_targets = UNSTRUCTURED_TARGETS if kind == "unstructured" else STRUCTURED_TARGETS
    cumulative_targets = [t for t in full_targets if t <= winner_target + 1e-9]
    per_seed = {42: seed42_result} if seed42_result is not None else {}
    for seed in STAT_SEEDS:
        if seed in per_seed:
            continue
        loaders = build_dataloaders(batch_size=1024, seed=seed, num_workers=0)
        result = run_sweep(kind, cumulative_targets, device, loaders, seed=seed)
        per_seed[seed] = result[f"{winner_target:.2f}"]
    accuracies = [m["accuracy"] for m in per_seed.values()]
    return {
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
    }


def pick_knee(per_target: dict) -> float:
    """Return the highest sparsity whose accuracy is within 1 point of the least-pruned
    result."""
    targets_sorted = sorted(float(k) for k in per_target)
    ref_acc = per_target[f"{targets_sorted[0]:.2f}"]["accuracy"]
    knee = targets_sorted[0]
    for t in targets_sorted:
        acc = per_target[f"{t:.2f}"]["accuracy"]
        if ref_acc - acc <= 0.01:
            knee = t
    return knee


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    loaders = build_dataloaders(batch_size=1024, seed=42, num_workers=0)

    print("\n=== Unstructured sweep (seed 42) ===")
    unstructured = run_sweep("unstructured", UNSTRUCTURED_TARGETS, device, loaders, seed=42)
    unstructured_knee = pick_knee(unstructured)
    print(f"Unstructured knee: {unstructured_knee:.0%}")

    print("\n=== Structured sweep (seed 42) ===")
    structured = run_sweep("structured", STRUCTURED_TARGETS, device, loaders, seed=42)
    structured_knee = pick_knee(structured)
    print(f"Structured knee: {structured_knee:.0%}")

    print(f"\n=== Re-running unstructured winner ({unstructured_knee:.0%}) at 3 seeds ===")
    seed42_winner_result = unstructured[f"{unstructured_knee:.2f}"]
    winner_stats = rerun_winner_all_seeds("unstructured", unstructured_knee, device, seed42_result=seed42_winner_result)

    summary = {
        "unstructured_sweep": unstructured,
        "structured_sweep": structured,
        "unstructured_knee": unstructured_knee,
        "structured_knee": structured_knee,
        "winner_3seed_stats": winner_stats,
    }
    save_metrics(summary, RESULTS_DIR / "metrics.json")
    print("\nsummary written.")
    mark_done(RESULTS_DIR)
    print(f"Phase 2 DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
