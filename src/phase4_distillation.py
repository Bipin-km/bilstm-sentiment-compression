"""Phase 4: knowledge distillation, comparing three objectives.

Teacher: the Phase 1 baseline (checkpoints/phase1_seed42.pt, 20k vocabulary).
Student: the Phase 3 winning embedding config with the Phase 2 winning sparsity mask on its
BiLSTM/dense weights. The mask is transferred from Phase 2 (the layer shapes are identical
across embedding configs); the student's weights start from their own fresh initialization.

Objectives:
  - vanilla: temperature-scaled logit distillation plus hard-label BCE.
  - fitnets: MSE between a projected student pooled state and the teacher's, plus BCE.
  - afd: attention-based feature distillation. Teacher and student may use different
    tokenizers, so timestep t is not the same subword in both. Each student position
    therefore attends over all teacher positions instead of being compared position-wise.

The best objective is re-run with seeds 13 and 1337.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, Dataset

from .data import DATASET_DIR
from .metrics import compute_metrics, is_done, mark_done, save_metrics
from .model import BiLSTMClassifier
from .phase2_lth import PRUNABLE, get_prunable_params, rewind
from .seed import set_seed, worker_init_fn

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "phase4"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
PHASE1_CKPT = CHECKPOINT_DIR / "phase1_seed42.pt"
PHASE2_METRICS = Path(__file__).resolve().parents[1] / "results" / "phase2" / "metrics.json"
PHASE3_METRICS = Path(__file__).resolve().parents[1] / "results" / "phase3" / "metrics.json"

STAT_SEEDS = [42, 13, 1337]
KD_VARIANTS = ["vanilla", "fitnets", "afd"]


# --- Student configuration ---

def resolve_student_config() -> dict:
    """Return the student architecture from Phase 3's winner.

    A post-training quantization winner is not an architecture, so in that case the most
    accurate retrained candidate is used instead.
    """
    with open(PHASE3_METRICS) as f:
        p3 = json.load(f)
    winner = p3["winner"]
    if winner.startswith("ptq_"):
        retrain_candidates = {k: v for k, v in p3["candidates"].items() if not k.startswith("ptq_")}
        winner = max(retrain_candidates, key=lambda k: retrain_candidates[k]["accuracy"])
        print(f"Phase 3 winner ({p3['winner']}) is post-training; using the best retrained "
              f"candidate '{winner}' as the student architecture.")

    if winner.startswith("vocab_"):
        vocab_size = int(winner.split("_")[1])
        return {"kind": "vocab", "vocab_size": vocab_size, "kwargs": {"vocab_size": vocab_size},
                "dataset_dir": DATASET_DIR / f"vocab{vocab_size}"}
    elif winner == "factorized_rank16":
        return {"kind": "factorized", "kwargs": {"embedding_rank": 16}, "dataset_dir": DATASET_DIR}
    raise ValueError(f"unrecognized Phase 3 winner: {winner}")


def resolve_sparsity_mask() -> dict:
    """Load the pruning masks of the Phase 2 unstructured winner."""
    with open(PHASE2_METRICS) as f:
        p2 = json.load(f)
    knee = p2["unstructured_knee"]
    ckpt_path = CHECKPOINT_DIR / f"phase2_unstructured_seed42_sparsity{int(knee*100)}.pt"
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    masks = {f"{mod}.{param}": sd[f"{mod}.{param}_mask"].clone() for mod, param in PRUNABLE}
    return {"knee": knee, "masks": masks}


# --- Paired teacher/student data ---

class PairedDataset(Dataset):
    """Yield (teacher_ids, teacher_lengths, student_ids, student_lengths, label) for each
    row, tokenized with the teacher's and the student's vocabularies. If both share a
    tokenizer, the same tensors are reused."""

    def __init__(self, split: str, student_dataset_dir: Path, limit: int | None = None):
        self.teacher_ids = torch.load(DATASET_DIR / f"{split}_input_ids.pt", map_location="cpu", weights_only=True)
        self.teacher_lengths = torch.load(DATASET_DIR / f"{split}_lengths.pt", map_location="cpu", weights_only=True)
        self.labels = torch.load(DATASET_DIR / f"{split}_labels.pt", map_location="cpu", weights_only=True)
        if student_dataset_dir == DATASET_DIR:
            self.student_ids = self.teacher_ids
            self.student_lengths = self.teacher_lengths
        else:
            self.student_ids = torch.load(student_dataset_dir / f"{split}_input_ids.pt", map_location="cpu", weights_only=True)
            self.student_lengths = torch.load(student_dataset_dir / f"{split}_lengths.pt", map_location="cpu", weights_only=True)
        if limit is not None:
            self.teacher_ids, self.teacher_lengths = self.teacher_ids[:limit], self.teacher_lengths[:limit]
            self.student_ids, self.student_lengths = self.student_ids[:limit], self.student_lengths[:limit]
            self.labels = self.labels[:limit]

    def __len__(self):
        return self.teacher_ids.size(0)

    def __getitem__(self, idx):
        return (
            self.teacher_ids[idx], self.teacher_lengths[idx],
            self.student_ids[idx], self.student_lengths[idx],
            self.labels[idx],
        )


def build_paired_loaders(student_dataset_dir: Path, seed: int, batch_size: int = 1024, num_workers: int = 0, limit: int | None = None) -> dict:
    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for split in ("train", "val", "test"):
        ds = PairedDataset(split, student_dataset_dir, limit=limit)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, worker_init_fn=worker_init_fn,
            generator=generator if split == "train" else None,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


# --- Distillation losses ---

class KDHead(nn.Module):
    """Trainable projections used by the distillation loss (FitNets hint projector, AFD
    per-layer projectors). Trained together with the student."""

    def __init__(self, variant: str, hidden_size: int = 64, afd_common_dim: int = 64):
        super().__init__()
        self.variant = variant
        if variant == "fitnets":
            self.hint_proj = nn.Linear(hidden_size * 2, hidden_size * 2)
        elif variant == "afd":
            self.t_proj1 = nn.Linear(hidden_size * 2, afd_common_dim)
            self.s_proj1 = nn.Linear(hidden_size * 2, afd_common_dim)
            self.t_proj2 = nn.Linear(hidden_size * 2, afd_common_dim)
            self.s_proj2 = nn.Linear(hidden_size * 2, afd_common_dim)
            self.afd_dim = afd_common_dim


def vanilla_kd_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.5):
    hard = nn.functional.binary_cross_entropy_with_logits(student_logits, labels)
    teacher_prob = torch.sigmoid(teacher_logits / T)
    soft = nn.functional.binary_cross_entropy_with_logits(student_logits / T, teacher_prob) * (T * T)
    return alpha * soft + (1 - alpha) * hard


def fitnets_loss(student_logits, teacher_logits, labels, student_feats, teacher_feats, head: KDHead, hint_weight=1.0):
    hard = nn.functional.binary_cross_entropy_with_logits(student_logits, labels)
    hint = head.hint_proj(student_feats["pooled"])
    hint_loss = nn.functional.mse_loss(hint, teacher_feats["pooled"].detach())
    return hint_weight * hint_loss + hard


def _cross_attention_mse(s_seq, t_seq, s_mask, t_mask, s_proj, t_proj, dim):
    s_p = s_proj(s_seq)  # (B, Ss, d)
    t_p = t_proj(t_seq)  # (B, St, d)
    scores = torch.bmm(s_p, t_p.transpose(1, 2)) / (dim ** 0.5)  # (B, Ss, St)
    scores = scores.masked_fill(~t_mask.unsqueeze(1), float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    attn = torch.nan_to_num(attn, nan=0.0)  # guard against fully-masked rows
    attended_t = torch.bmm(attn, t_p.detach())  # (B, Ss, d)
    per_pos_mse = ((s_p - attended_t) ** 2).mean(dim=-1)  # (B, Ss)
    masked_mse = (per_pos_mse * s_mask).sum() / s_mask.sum().clamp(min=1)
    return masked_mse


def afd_loss(student_logits, labels, student_feats, teacher_feats, head: KDHead, beta=0.5):
    hard = nn.functional.binary_cross_entropy_with_logits(student_logits, labels)
    l1 = _cross_attention_mse(
        student_feats["bilstm1_seq"], teacher_feats["bilstm1_seq"],
        student_feats["mask"], teacher_feats["mask"], head.s_proj1, head.t_proj1, head.afd_dim,
    )
    l2 = _cross_attention_mse(
        student_feats["bilstm2_seq"], teacher_feats["bilstm2_seq"],
        student_feats["mask"], teacher_feats["mask"], head.s_proj2, head.t_proj2, head.afd_dim,
    )
    attn_mse = (l1 + l2) / 2
    return beta * attn_mse + (1 - beta) * hard


# --- Training loop (like train_loop.fit, with a teacher and paired data) ---

def fit_kd(student, teacher, head, variant, loaders, device, max_epochs=20, patience=3, lr=1e-3, log_prefix=""):
    params = list(student.parameters()) + list(head.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    stopped_epoch = 0

    for epoch in range(max_epochs):
        student.train()
        head.train()
        train_loss_sum, train_n = 0.0, 0
        for t_ids, t_len, s_ids, s_len, labels in loaders["train"]:
            t_ids, t_len = t_ids.to(device), t_len.to(device)
            s_ids, s_len = s_ids.to(device), s_len.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                teacher_logits, teacher_feats = teacher(t_ids, t_len, return_features=True)
            student_logits, student_feats = student(s_ids, s_len, return_features=True)

            if variant == "vanilla":
                loss = vanilla_kd_loss(student_logits, teacher_logits, labels)
            elif variant == "fitnets":
                loss = fitnets_loss(student_logits, teacher_logits, labels, student_feats, teacher_feats, head)
            else:
                loss = afd_loss(student_logits, labels, student_feats, teacher_feats, head)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.size(0)
            train_n += labels.size(0)

        student.eval()
        head.eval()
        val_loss_sum, val_n = 0.0, 0
        with torch.no_grad():
            for t_ids, t_len, s_ids, s_len, labels in loaders["val"]:
                t_ids, t_len = t_ids.to(device), t_len.to(device)
                s_ids, s_len = s_ids.to(device), s_len.to(device)
                labels = labels.to(device)
                teacher_logits, teacher_feats = teacher(t_ids, t_len, return_features=True)
                student_logits, student_feats = student(s_ids, s_len, return_features=True)
                if variant == "vanilla":
                    loss = vanilla_kd_loss(student_logits, teacher_logits, labels)
                elif variant == "fitnets":
                    loss = fitnets_loss(student_logits, teacher_logits, labels, student_feats, teacher_feats, head)
                else:
                    loss = afd_loss(student_logits, labels, student_feats, teacher_feats, head)
                val_loss_sum += loss.item() * labels.size(0)
                val_n += labels.size(0)

        train_loss, val_loss = train_loss_sum / train_n, val_loss_sum / val_n
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_state = copy.deepcopy(student.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(f"{log_prefix}epoch {epoch+1:>2}/{max_epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} {'*' if improved else ''}", flush=True)
        stopped_epoch = epoch + 1
        if epochs_without_improvement >= patience:
            print(f"{log_prefix}early stop (patience={patience})", flush=True)
            break

    return best_state, stopped_epoch


def evaluate_kd_student(student, loaders, device) -> dict:
    student.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for _, _, s_ids, s_len, labels in loaders["test"]:
            s_ids, s_len = s_ids.to(device), s_len.to(device)
            logits = student(s_ids, s_len)
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.numpy())
    return compute_metrics(np.concatenate(all_labels), np.concatenate(all_probs))


# --- Experiment runner ---

def build_student(student_config: dict, mask_info: dict, seed: int, device):
    set_seed(seed)
    student = BiLSTMClassifier(**student_config["kwargs"])
    init_tensors = {f"{mod}.{param}": getattr(getattr(student, mod), param).data.clone() for mod, param in PRUNABLE}

    params = get_prunable_params(student)
    for (module, name), (mod, param) in zip(params, PRUNABLE):
        prune.custom_from_mask(module, name, mask_info["masks"][f"{mod}.{param}"])
    rewind(student, init_tensors)
    student.to(device)
    return student


def run_variant(variant: str, student_config: dict, mask_info: dict, teacher, device, seed: int = 42,
                 max_epochs: int = 20, patience: int = 3, limit: int | None = None, num_workers: int = 0) -> dict:
    student = build_student(student_config, mask_info, seed, device)
    head = KDHead(variant).to(device)
    loaders = build_paired_loaders(student_config["dataset_dir"], seed=seed, limit=limit, num_workers=num_workers)

    start = time.time()
    best_state, stopped_epoch = fit_kd(
        student, teacher, head, variant, loaders, device,
        max_epochs=max_epochs, patience=patience, lr=1e-3, log_prefix=f"[{variant} seed{seed}] ",
    )
    elapsed = time.time() - start
    student.load_state_dict(best_state)

    metrics = evaluate_kd_student(student, loaders, device)
    metrics["stopped_epoch"] = stopped_epoch
    metrics["train_seconds"] = round(elapsed, 1)
    return metrics, student


def main() -> None:
    if is_done(RESULTS_DIR):
        print(f"{RESULTS_DIR} already has a DONE marker, skipping.")
        return
    if not PHASE2_METRICS.exists() or not PHASE3_METRICS.exists():
        raise SystemExit("Phase 4 needs results from Phases 2 and 3. Run those first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    student_config = resolve_student_config()
    mask_info = resolve_sparsity_mask()
    print(f"Student config: {student_config['kind']} kwargs={student_config['kwargs']}, "
          f"pruning knee={mask_info['knee']:.0%}")

    teacher = BiLSTMClassifier()
    teacher.load_state_dict(torch.load(PHASE1_CKPT, map_location="cpu", weights_only=True))
    teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    results = {}
    for variant in KD_VARIANTS:
        print(f"\n=== KD variant: {variant} (seed 42) ===")
        metrics, _ = run_variant(variant, student_config, mask_info, teacher, device, seed=42)
        results[variant] = metrics
        print(f"{variant}: test_acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")

    winner = max(results, key=lambda k: results[k]["accuracy"])
    print(f"\nWinner KD variant: {winner}")

    per_seed = {42: results[winner]}
    for seed in (13, 1337):
        m, student = run_variant(winner, student_config, mask_info, teacher, device, seed=seed)
        per_seed[seed] = m
        torch.save(student.state_dict(), CHECKPOINT_DIR / f"phase4_student_{winner}_seed{seed}.pt")
    accs = [m["accuracy"] for m in per_seed.values()]
    winner_3seed = {"per_seed": {str(k): v for k, v in per_seed.items()},
                     "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs))}

    summary = {
        "student_config": {"kind": student_config["kind"], "kwargs": student_config["kwargs"]},
        "pruning_knee": mask_info["knee"],
        "per_variant": results,
        "winner_variant": winner,
        "winner_3seed_stats": winner_3seed,
    }
    save_metrics(summary, RESULTS_DIR / "metrics.json")
    print("\nsummary written.")
    mark_done(RESULTS_DIR)
    print(f"Phase 4 DONE marker written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
