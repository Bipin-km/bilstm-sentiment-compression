"""Phase 6d: re-run FitNets and the no-KD control with seeds 13 and 1337.

Seed 42 results come from Phases 4 and 6. Reports the 3-seed mean and std for both, using
the same training functions as those phases.
"""
from pathlib import Path

import numpy as np
import torch

from .data import build_dataloaders
from .metrics import is_done, mark_done, save_metrics
from .model import BiLSTMClassifier
from .phase4_distillation import (
    build_student, resolve_sparsity_mask, resolve_student_config, run_variant,
)
from .phase6_final import load_json
from .seed import set_seed
from .train_loop import evaluate_split, fit

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR = RESULTS_ROOT / "phase6d_multiseed_controls"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"


def run_no_kd_control_at_seed(student_config, mask_info, seed: int, device) -> dict:
    student = build_student(student_config, mask_info, seed=seed, device=device)
    loaders = build_dataloaders(batch_size=1024, seed=seed, num_workers=0,
                                 dataset_dir=student_config["dataset_dir"])
    result = fit(student, loaders["train"], loaders["val"], device, max_epochs=20, patience=3,
                 lr=1e-3, log_prefix=f"[no_kd_control seed{seed}] ")
    student.load_state_dict(result.best_state_dict)
    test_metrics = evaluate_split(student, loaders["test"], device)
    test_metrics["stopped_epoch"] = result.stopped_epoch
    return test_metrics


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    student_config = resolve_student_config()
    mask_info = resolve_sparsity_mask()

    p4 = load_json(RESULTS_ROOT / "phase4" / "metrics.json")
    p6 = load_json(RESULTS_ROOT / "phase6" / "metrics.json")
    fitnets_seed42 = p4["per_variant"]["fitnets"]
    no_kd_seed42 = next(r for r in p6["rows"] if r["stage"] == "no_kd_control")

    teacher = BiLSTMClassifier()
    teacher.load_state_dict(torch.load(
        Path(__file__).resolve().parents[1] / "checkpoints" / "phase1_seed42.pt",
        map_location="cpu", weights_only=True))
    teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    fitnets_per_seed = {"42": fitnets_seed42}
    for seed in (13, 1337):
        print(f"\n=== FitNets rerun (seed {seed}) ===")
        metrics, student = run_variant("fitnets", student_config, mask_info, teacher, device, seed=seed)
        fitnets_per_seed[str(seed)] = metrics
        torch.save(student.state_dict(), CHECKPOINT_DIR / f"phase4_student_fitnets_seed{seed}.pt")
        print(f"fitnets seed{seed}: test_acc={metrics['accuracy']:.4f}")

    no_kd_per_seed = {"42": no_kd_seed42}
    for seed in (13, 1337):
        print(f"\n=== No-KD control rerun (seed {seed}) ===")
        set_seed(seed)
        metrics = run_no_kd_control_at_seed(student_config, mask_info, seed, device)
        no_kd_per_seed[str(seed)] = metrics
        print(f"no_kd_control seed{seed}: test_acc={metrics['accuracy']:.4f}")

    fitnets_accs = [m["accuracy"] for m in fitnets_per_seed.values()]
    no_kd_accs = [m["accuracy"] for m in no_kd_per_seed.values()]

    summary = {
        "fitnets_3seed": {
            "per_seed": fitnets_per_seed,
            "accuracy_mean": float(np.mean(fitnets_accs)),
            "accuracy_std": float(np.std(fitnets_accs)),
        },
        "no_kd_control_3seed": {
            "per_seed": no_kd_per_seed,
            "accuracy_mean": float(np.mean(no_kd_accs)),
            "accuracy_std": float(np.std(no_kd_accs)),
        },
    }
    save_metrics(summary, RESULTS_DIR / "metrics.json")
    mark_done(RESULTS_DIR)
    print("\n=== Summary ===")
    print(f"FitNets:       {summary['fitnets_3seed']['accuracy_mean']*100:.2f}% "
          f"+/- {summary['fitnets_3seed']['accuracy_std']*100:.2f}%")
    print(f"No-KD control: {summary['no_kd_control_3seed']['accuracy_mean']*100:.2f}% "
          f"+/- {summary['no_kd_control_3seed']['accuracy_std']*100:.2f}%")
    print(f"\nPhase 6d DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
