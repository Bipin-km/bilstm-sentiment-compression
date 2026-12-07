"""Phase 1: train the baseline BiLSTM on the full 1.4M-row training set with 3 seeds.

Seed 42 starts from checkpoints/init_seed42.pt, the same initialization Phase 2 rewinds
to. Seeds 13 and 1337 use fresh initializations and are only used to report mean and std.
The phase fails if mean test accuracy is below 85%.
"""
import time
from pathlib import Path

import numpy as np
import torch

from .data import build_dataloaders
from .metrics import is_done, mark_done, save_metrics
from .model import BiLSTMClassifier
from .seed import set_seed
from .train_loop import evaluate_split, fit

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase1"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
INIT_PATH = CHECKPOINT_DIR / "init_seed42.pt"
SEEDS = [42, 13, 1337]
GATE_ACCURACY = 0.85


def run_one_seed(seed: int, device: torch.device, loaders) -> dict:
    set_seed(seed)
    model = BiLSTMClassifier()
    if seed == 42:
        model.load_state_dict(torch.load(INIT_PATH, map_location="cpu", weights_only=True))
        print(f"[seed {seed}] loaded exact checkpoints/init_seed42.pt (the LTH rewind point)")
    else:
        print(f"[seed {seed}] fresh init from this seed")
    model.to(device)

    start = time.time()
    result = fit(
        model,
        loaders["train"],
        loaders["val"],
        device,
        max_epochs=20,
        patience=3,
        lr=1e-3,
        log_prefix=f"[seed {seed}] ",
    )
    elapsed = time.time() - start

    model.load_state_dict(result.best_state_dict)
    test_metrics = evaluate_split(model, loaders["test"], device)
    test_metrics["stopped_epoch"] = result.stopped_epoch
    test_metrics["train_seconds"] = round(elapsed, 1)
    print(f"[seed {seed}] test: {test_metrics}")

    ckpt_path = CHECKPOINT_DIR / f"phase1_seed{seed}.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"[seed {seed}] saved {ckpt_path}")

    return test_metrics


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    loaders = build_dataloaders(batch_size=1024, seed=42, num_workers=0)
    print(
        "rows -> train:", len(loaders["train"].dataset),
        "val:", len(loaders["val"].dataset),
        "test:", len(loaders["test"].dataset),
    )

    per_seed = {}
    for seed in SEEDS:
        per_seed[seed] = run_one_seed(seed, device, loaders)

    accuracies = [m["accuracy"] for m in per_seed.values()]
    f1s = [m["f1"] for m in per_seed.values()]
    aucs = [m["roc_auc"] for m in per_seed.values()]

    summary = {
        "per_seed": {str(k): v for k, v in per_seed.items()},
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "roc_auc_mean": float(np.mean(aucs)),
        "roc_auc_std": float(np.std(aucs)),
        "gate_accuracy": GATE_ACCURACY,
        "gate_passed": bool(np.mean(accuracies) >= GATE_ACCURACY),
    }
    save_metrics(summary, RESULTS_DIR / "metrics.json")
    print("\nsummary:", summary)

    if not summary["gate_passed"]:
        raise SystemExit(
            f"GATE FAILED: mean accuracy {summary['accuracy_mean']:.4f} < {GATE_ACCURACY}. "
            f"Not marking DONE."
        )

    mark_done(RESULTS_DIR)
    print(f"\nPhase 1 DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
