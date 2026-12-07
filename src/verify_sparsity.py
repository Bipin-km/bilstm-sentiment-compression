"""Recompute sparsity directly from a checkpoint file on disk.

Handles both pruning-reparametrized state_dicts ("<name>.weight_orig" and
"<name>.weight_mask", effective weight = orig * mask) and plain state_dicts
("<name>.weight").

Usage: python -m src.verify_sparsity checkpoints/<file>.pt [...]
"""
from pathlib import Path

import torch

# Weight tensors targeted by LTH pruning. The embedding is excluded: element-wise
# pruning of an embedding table does not reduce its size.
PRUNABLE_KEYS = [
    "fc1.weight",
    "fc2.weight",
    "bilstm1.weight_ih_l0",
    "bilstm1.weight_hh_l0",
    "bilstm1.weight_ih_l0_reverse",
    "bilstm1.weight_hh_l0_reverse",
    "bilstm2.weight_ih_l0",
    "bilstm2.weight_hh_l0",
    "bilstm2.weight_ih_l0_reverse",
    "bilstm2.weight_hh_l0_reverse",
]


def effective_weight(state_dict: dict, key: str) -> torch.Tensor:
    orig_key, mask_key = f"{key}_orig", f"{key}_mask"
    if orig_key in state_dict and mask_key in state_dict:
        return state_dict[orig_key] * state_dict[mask_key]
    if key in state_dict:
        return state_dict[key]
    raise KeyError(f"neither {key} nor {orig_key}/{mask_key} found in state_dict")


def verify_sparsity(checkpoint_path: str | Path) -> dict:
    """Returns per-tensor and combined sparsity, computed fresh from the file on disk."""
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    per_tensor = {}
    total_zeros, total_params = 0, 0
    for key in PRUNABLE_KEYS:
        w = effective_weight(state_dict, key)
        zeros = int((w == 0).sum().item())
        n = w.numel()
        per_tensor[key] = {"zeros": zeros, "n": n, "sparsity": zeros / n}
        total_zeros += zeros
        total_params += n

    embedding_sparsity = None
    if "embedding.weight" in state_dict:
        emb = state_dict["embedding.weight"]
        embedding_sparsity = float((emb == 0).sum().item()) / emb.numel()

    return {
        "checkpoint": str(checkpoint_path),
        "per_tensor": per_tensor,
        "combined_sparsity": total_zeros / total_params,
        "combined_zeros": total_zeros,
        "combined_params": total_params,
        "embedding_sparsity_sanity_check": embedding_sparsity,  # expected ~0: never pruned
    }


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        result = verify_sparsity(p)
        print(f"{p}: combined_sparsity={result['combined_sparsity']:.4f} "
              f"(embedding sanity={result['embedding_sparsity_sanity_check']})")
