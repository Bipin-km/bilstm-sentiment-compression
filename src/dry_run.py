"""Smoke test: train for 2 epochs on a 5k-row slice.

Checks that the data loads, that the model matches the initial checkpoint, and that the
training loss decreases.
"""
import torch

from .data import build_dataloaders
from .make_init import CHECKPOINT_DIR, SEED
from .model import BiLSTMClassifier
from .seed import set_seed
from .train_loop import evaluate_split, fit


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    loaders = build_dataloaders(batch_size=256, seed=SEED, limit=5_000, num_workers=0)

    model = BiLSTMClassifier()
    init_path = CHECKPOINT_DIR / f"init_seed{SEED}.pt"
    model.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True))
    model.to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    result = fit(model, loaders["train"], loaders["val"], device, max_epochs=2, patience=5)
    print("train_loss per epoch:", [f"{v:.4f}" for v in result.history["train_loss"]])
    print("val_loss per epoch:  ", [f"{v:.4f}" for v in result.history["val_loss"]])

    model.load_state_dict(result.best_state_dict)
    test_metrics = evaluate_split(model, loaders["test"], device)
    print("dry-run test metrics (5k rows, 2 epochs):")
    print(test_metrics)

    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"peak GPU memory: {peak_gb:.3f} GB")

    assert result.history["train_loss"][-1] < result.history["train_loss"][0], (
        "train loss did not decrease"
    )
    print("\nDRY RUN OK")


if __name__ == "__main__":
    main()
