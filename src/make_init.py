"""Create the seeded initial weights used as the lottery-ticket rewind point.

Re-running with the same seed reproduces the same weights.
"""
from pathlib import Path

from .model import BiLSTMClassifier
from .seed import set_seed

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
SEED = 42


def main() -> None:
    import torch

    set_seed(SEED)
    model = BiLSTMClassifier()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CHECKPOINT_DIR / f"init_seed{SEED}.pt"
    torch.save(model.state_dict(), out_path)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"saved {out_path} ({n_params:,} params, seed={SEED})")


if __name__ == "__main__":
    main()
