"""Shared training loop with early stopping, and evaluation helpers."""
import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .metrics import compute_metrics


@dataclass
class FitResult:
    history: dict = field(default_factory=lambda: {"train_loss": [], "val_loss": []})
    best_state_dict: dict = None
    best_val_loss: float = float("inf")
    stopped_epoch: int = 0


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run one pass over `loader`. With optimizer=None, evaluate without gradient steps."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, total_n = 0.0, 0
    all_probs, all_labels = [], []

    with torch.set_grad_enabled(is_train):
        for input_ids, labels, lengths in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_n = labels.size(0)
            total_loss += loss.item() * batch_n
            total_n += batch_n
            all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

    avg_loss = total_loss / total_n
    return avg_loss, np.concatenate(all_probs), np.concatenate(all_labels)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_epochs: int = 20,
    patience: int = 3,
    lr: float = 1e-3,
    verbose: bool = True,
    log_prefix: str = "",
) -> FitResult:
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    result = FitResult()
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        train_loss, _, _ = _run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_probs, val_labels = _run_epoch(model, val_loader, device, criterion)

        result.history["train_loss"].append(train_loss)
        result.history["val_loss"].append(val_loss)

        improved = val_loss < result.best_val_loss
        if improved:
            result.best_val_loss = val_loss
            result.best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose:
            flag = "*" if improved else ""
            print(
                f"{log_prefix}epoch {epoch + 1:>2}/{max_epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} {flag}",
                flush=True,
            )

        result.stopped_epoch = epoch + 1
        if epochs_without_improvement >= patience:
            if verbose:
                print(f"{log_prefix}early stop (patience={patience})", flush=True)
            break

    return result


def evaluate_split(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict:
    criterion = nn.BCEWithLogitsLoss()
    loss, probs, labels = _run_epoch(model, loader, device, criterion)
    metrics = compute_metrics(labels, probs)
    metrics["loss"] = float(loss)
    return metrics
