"""Train a SentencePiece tokenizer with a smaller vocabulary and retokenize the corpus.

Uses the same trainer settings as the 20k baseline tokenizer (unigram,
character_coverage=0.9995, nmt_nfkc, pad/unk/bos/eos = 0/1/2/3), so vocabulary size is the
only difference. Writes data/vocab{N}/ with the tokenizer and the train/val/test token and
length tensors. Rows, splits and labels are unchanged.

Usage: python -m src.prepare_vocab 4000
"""
import os
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

DATASET_DIR = Path(os.environ.get("BILSTM_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
MAX_LEN = 170


def train_tokenizer(vocab_size: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = out_dir / "spm"
    if (out_dir / "spm.model").exists():
        print(f"[vocab{vocab_size}] tokenizer already trained, skipping: {out_dir/'spm.model'}")
        return out_dir / "spm.model"
    spm.SentencePieceTrainer.train(
        input=str(DATASET_DIR / "corpus.txt"),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=0.9995,
        normalization_rule_name="nmt_nfkc",
        byte_fallback=False,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        num_threads=16,
    )
    print(f"[vocab{vocab_size}] trained tokenizer -> {out_dir/'spm.model'}")
    return out_dir / "spm.model"


def retokenize_corpus(sp: spm.SentencePieceProcessor, out_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    ids_path = out_dir / "all_input_ids.pt"
    lengths_path = out_dir / "all_lengths.pt"
    if ids_path.exists() and lengths_path.exists():
        print(f"[{out_dir.name}] retokenized corpus already cached, skipping")
        return (
            torch.load(ids_path, map_location="cpu", weights_only=True),
            torch.load(lengths_path, map_location="cpu", weights_only=True),
        )

    with open(DATASET_DIR / "corpus.txt", encoding="utf-8") as f:
        lines = f.readlines()
    n = len(lines)
    print(f"[{out_dir.name}] encoding {n:,} rows...")

    all_ids = torch.zeros((n, MAX_LEN), dtype=torch.int64)
    all_lengths = torch.zeros((n,), dtype=torch.int64)
    batch_size = 50_000
    for start in range(0, n, batch_size):
        batch = [line.rstrip("\n") for line in lines[start : start + batch_size]]
        encoded = sp.encode(batch, out_type=int)
        for i, tok_ids in enumerate(encoded):
            row = start + i
            L = min(len(tok_ids), MAX_LEN)
            all_lengths[row] = L
            if L > 0:
                all_ids[row, :L] = torch.tensor(tok_ids[:L], dtype=torch.int64)
        if start % 500_000 == 0:
            print(f"[{out_dir.name}] encoded {start + len(batch):,}/{n:,}")

    torch.save(all_ids, ids_path)
    torch.save(all_lengths, lengths_path)
    print(f"[{out_dir.name}] cached full retokenized corpus -> {out_dir}")
    return all_ids, all_lengths


def build_splits(all_ids: torch.Tensor, all_lengths: torch.Tensor, out_dir: Path) -> None:
    for split in ("train", "val", "test"):
        out_path = out_dir / f"{split}_input_ids.pt"
        if out_path.exists():
            continue
        idx = np.load(DATASET_DIR / f"{split}_idx.npy")
        idx_t = torch.from_numpy(idx.astype(np.int64))
        torch.save(all_ids[idx_t], out_path)
        torch.save(all_lengths[idx_t], out_dir / f"{split}_lengths.pt")
        print(f"[{out_dir.name}] wrote {split}: {len(idx):,} rows")


def prepare(vocab_size: int) -> Path:
    out_dir = DATASET_DIR / f"vocab{vocab_size}"
    model_path = train_tokenizer(vocab_size, out_dir)
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    assert sp.get_piece_size() == vocab_size, (
        f"trained tokenizer has {sp.get_piece_size()} pieces, expected {vocab_size}"
    )
    all_ids, all_lengths = retokenize_corpus(sp, out_dir)
    build_splits(all_ids, all_lengths, out_dir)
    return out_dir


if __name__ == "__main__":
    for v in (int(a) for a in sys.argv[1:]) if len(sys.argv) > 1 else (8000, 4000):
        prepare(v)
