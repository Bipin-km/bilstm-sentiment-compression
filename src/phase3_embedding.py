"""Phase 3: embedding compression.

The 20000 x 64 embedding table holds 88% of the baseline's 1.45M parameters, so it is where
model size can actually be reduced. Ablations, each compared with the Phase 1 seed-42
baseline:
  1. Smaller vocabulary: retrain SentencePiece and the model at 8k and 4k tokens
     (run `python -m src.prepare_vocab N` first).
  2. Factorized embedding (ALBERT-style): 20000 x 16 table plus a 16 x 64 projection.
  3. Post-training INT8 quantization of the trained embedding table, without retraining,
     with one scale per tensor or one scale per row.

The winner (smallest embedding within 1 point of baseline accuracy) is re-run with seeds
13 and 1337.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import DATASET_DIR, build_dataloaders
from .metrics import is_done, mark_done, save_metrics
from .model import BiLSTMClassifier
from .seed import set_seed
from .train_loop import evaluate_split, fit

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase3"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
PHASE1_CKPT = CHECKPOINT_DIR / "phase1_seed42.pt"
PHASE1_METRICS = Path(__file__).resolve().parents[1] / "results" / "phase1" / "metrics.json"

STAT_SEEDS = [42, 13, 1337]
FP32_BYTES = 4


def baseline_accuracy() -> float:
    with open(PHASE1_METRICS) as f:
        m = json.load(f)
    return m["per_seed"]["42"]["accuracy"]


def embedding_stats(model: BiLSTMClassifier) -> dict:
    emb = model.embedding.weight
    stats = {"embedding_rows": emb.shape[0], "embedding_cols": emb.shape[1],
              "embedding_params": emb.numel(), "embedding_bytes_fp32": emb.numel() * FP32_BYTES}
    if model.embedding_proj is not None:
        proj = model.embedding_proj.weight
        stats["proj_params"] = proj.numel()
        stats["embedding_total_params"] = emb.numel() + proj.numel()
        stats["embedding_total_bytes_fp32"] = (emb.numel() + proj.numel()) * FP32_BYTES
    else:
        stats["proj_params"] = 0
        stats["embedding_total_params"] = emb.numel()
        stats["embedding_total_bytes_fp32"] = emb.numel() * FP32_BYTES
    return stats


def train_from_scratch(model_fn, seed: int, loaders, device, log_prefix: str) -> dict:
    set_seed(seed)
    model = model_fn()
    model.to(device)
    start = time.time()
    result = fit(
        model, loaders["train"], loaders["val"], device,
        max_epochs=20, patience=3, lr=1e-3, log_prefix=log_prefix,
    )
    elapsed = time.time() - start
    model.load_state_dict(result.best_state_dict)
    test_metrics = evaluate_split(model, loaders["test"], device)
    test_metrics["stopped_epoch"] = result.stopped_epoch
    test_metrics["train_seconds"] = round(elapsed, 1)
    test_metrics.update(embedding_stats(model))
    return test_metrics, model


# --- Ablation 1: smaller vocabulary ---

def run_smaller_vocab(vocab_size: int, device, seed: int = 42) -> tuple[dict, torch.nn.Module]:
    vocab_dir = DATASET_DIR / f"vocab{vocab_size}"
    if not (vocab_dir / "train_input_ids.pt").exists():
        raise FileNotFoundError(
            f"{vocab_dir} not found. Run `python -m src.prepare_vocab {vocab_size}` first."
        )
    loaders = build_dataloaders(batch_size=1024, seed=seed, num_workers=0, dataset_dir=vocab_dir)
    metrics, model = train_from_scratch(
        lambda: BiLSTMClassifier(vocab_size=vocab_size),
        seed, loaders, device, log_prefix=f"[vocab{vocab_size} seed{seed}] ",
    )
    return metrics, model


# --- Ablation 2: factorized embedding ---

def run_factorized(rank: int, device, seed: int = 42, loaders=None) -> tuple[dict, torch.nn.Module]:
    if loaders is None:
        loaders = build_dataloaders(batch_size=1024, seed=seed, num_workers=0)
    metrics, model = train_from_scratch(
        lambda: BiLSTMClassifier(embedding_rank=rank),
        seed, loaders, device, log_prefix=f"[factorized_rank{rank} seed{seed}] ",
    )
    return metrics, model


# --- Ablation 3: post-training embedding quantization ---

def quantize_embedding_per_tensor(weight: torch.Tensor) -> tuple[torch.Tensor, dict]:
    scale = weight.abs().max() / 127.0
    q = torch.clamp(torch.round(weight / scale), -127, 127)
    dq = q * scale
    size_bytes = weight.numel() * 1 + 4  # int8 values + one fp32 scale
    return dq, {"scale_count": 1, "compressed_bytes": size_bytes}


def quantize_embedding_per_row(weight: torch.Tensor) -> tuple[torch.Tensor, dict]:
    scale = weight.abs().amax(dim=1, keepdim=True) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)  # padding row is all zeros
    q = torch.clamp(torch.round(weight / scale), -127, 127)
    dq = q * scale
    size_bytes = weight.numel() * 1 + weight.shape[0] * FP32_BYTES  # int8 values + one fp32 scale per row
    return dq, {"scale_count": weight.shape[0], "compressed_bytes": size_bytes}


def run_ptq_embedding(variant: str, device, loaders) -> dict:
    assert variant in ("per_tensor", "per_row")
    model = BiLSTMClassifier()
    model.load_state_dict(torch.load(PHASE1_CKPT, map_location="cpu", weights_only=True))

    quant_fn = quantize_embedding_per_tensor if variant == "per_tensor" else quantize_embedding_per_row
    dq_weight, size_info = quant_fn(model.embedding.weight.data)
    with torch.no_grad():
        model.embedding.weight.data.copy_(dq_weight)
    model.to(device)

    test_metrics = evaluate_split(model, loaders["test"], device)
    test_metrics.update(embedding_stats(model))
    test_metrics.update(size_info)
    test_metrics["embedding_bytes_compressed"] = size_info["compressed_bytes"]
    return test_metrics


def pick_winner(candidates: dict, baseline_acc: float) -> str:
    """Return the config with the smallest embedding among those within 1 point of
    baseline accuracy (or among all configs if none qualifies)."""
    within_budget = {
        k: v for k, v in candidates.items() if baseline_acc - v["accuracy"] <= 0.01
    }
    pool = within_budget if within_budget else candidates
    return min(pool, key=lambda k: pool[k]["embedding_total_bytes_fp32" if "embedding_total_bytes_fp32" in pool[k] else "embedding_bytes_compressed"])


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    baseline_acc = baseline_accuracy()
    print("baseline (phase1 seed42) accuracy:", baseline_acc)

    candidates = {}

    print("\n=== Ablation 1: smaller vocab ===")
    for v in (8000, 4000):
        metrics, _ = run_smaller_vocab(v, device)
        candidates[f"vocab_{v}"] = metrics
        print(f"vocab_{v}: acc={metrics['accuracy']:.4f} embedding_bytes={metrics['embedding_total_bytes_fp32']:,}")

    print("\n=== Ablation 2: factorized embedding (rank=16) ===")
    metrics, _ = run_factorized(16, device)
    candidates["factorized_rank16"] = metrics
    print(f"factorized_rank16: acc={metrics['accuracy']:.4f} embedding_bytes={metrics['embedding_total_bytes_fp32']:,}")

    print("\n=== Ablation 3: post-training int8 embedding quantization ===")
    loaders_default = build_dataloaders(batch_size=1024, seed=42, num_workers=0)
    for variant in ("per_tensor", "per_row"):
        metrics = run_ptq_embedding(variant, device, loaders_default)
        candidates[f"ptq_{variant}"] = metrics
        print(f"ptq_{variant}: acc={metrics['accuracy']:.4f} embedding_bytes={metrics['embedding_bytes_compressed']:,}")

    winner = pick_winner(candidates, baseline_acc)
    print(f"\nWinner: {winner}")

    winner_3seed = None
    if winner.startswith("vocab_"):
        v = int(winner.split("_")[1])
        per_seed = {}
        for seed in STAT_SEEDS:
            m, model = run_smaller_vocab(v, device, seed=seed)
            per_seed[seed] = m
            if seed == 42:
                torch.save(model.state_dict(), CHECKPOINT_DIR / f"phase3_winner_{winner}.pt")
        accs = [m["accuracy"] for m in per_seed.values()]
        winner_3seed = {"per_seed": {str(k): v for k, v in per_seed.items()},
                         "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs))}
    elif winner == "factorized_rank16":
        per_seed = {}
        for seed in STAT_SEEDS:
            loaders = build_dataloaders(batch_size=1024, seed=seed, num_workers=0)
            m, model = run_factorized(16, device, seed=seed, loaders=loaders)
            per_seed[seed] = m
            if seed == 42:
                torch.save(model.state_dict(), CHECKPOINT_DIR / f"phase3_winner_{winner}.pt")
        accs = [m["accuracy"] for m in per_seed.values()]
        winner_3seed = {"per_seed": {str(k): v for k, v in per_seed.items()},
                         "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs))}
    else:
        print(f"winner {winner} is a post-training variant; it is deterministic, so no "
              f"seed re-runs are needed")

    summary = {
        "baseline_accuracy": baseline_acc,
        "candidates": candidates,
        "winner": winner,
        "winner_3seed_stats": winner_3seed,
    }
    save_metrics(summary, RESULTS_DIR / "metrics.json")
    print("\nsummary written.")
    mark_done(RESULTS_DIR)
    print(f"Phase 3 DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
