"""Dataset and DataLoader construction for the pre-tokenized train/val/test splits.

See data/README.md for the expected file layout.
"""
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .seed import worker_init_fn

DATASET_DIR = Path(os.environ.get("BILSTM_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
VOCAB_SIZE = 20_000
MAX_LEN = 170
PAD_ID = 0


class SentimentDataset(Dataset):
    def __init__(self, split: str, limit: int | None = None, dataset_dir: Path = DATASET_DIR):
        """Load one split.

        Args:
            split: "train", "val" or "test".
            limit: keep only the first `limit` rows (for smoke tests).
            dataset_dir: directory holding the token tensors, e.g. data/vocab4000/ for a
                retokenized vocabulary. Labels are always read from the root data
                directory, since retokenization does not change rows or labels.
        """
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unknown split: {split}")
        self.input_ids = torch.load(
            dataset_dir / f"{split}_input_ids.pt", map_location="cpu", weights_only=True
        )
        self.labels = torch.load(
            DATASET_DIR / f"{split}_labels.pt", map_location="cpu", weights_only=True
        )
        self.lengths = torch.load(
            dataset_dir / f"{split}_lengths.pt", map_location="cpu", weights_only=True
        )
        if limit is not None:
            self.input_ids = self.input_ids[:limit]
            self.labels = self.labels[:limit]
            self.lengths = self.lengths[:limit]

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int):
        return self.input_ids[idx], self.labels[idx], self.lengths[idx]


def build_dataloaders(
    batch_size: int = 1024,
    seed: int = 42,
    limit: int | None = None,
    num_workers: int = 0,
    dataset_dir: Path = DATASET_DIR,
) -> dict[str, DataLoader]:
    """Build train/val/test loaders. Only the train loader is shuffled.

    `limit` caps the row count of every split (for smoke tests).
    """
    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for split in ("train", "val", "test"):
        ds = SentimentDataset(split, limit=limit, dataset_dir=dataset_dir)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            worker_init_fn=worker_init_fn,
            generator=generator if split == "train" else None,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
