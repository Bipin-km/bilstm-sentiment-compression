"""Classify review sentiment with the deployed INT8 ONNX model (1.24 MB).

Needs only numpy, onnxruntime and sentencepiece. No PyTorch, no dataset.

    python predict.py "Absolutely love this shampoo, my hair has never felt better."
    python predict.py "Broke after two days. Total waste of money." "It was fine."
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "checkpoints" / "phase5_student_int8_ort.onnx"
TOKENIZER = ROOT / "tokenizers" / "spm_vocab4000.model"
MAX_LEN = 170  # sequence length used in training; longer reviews are truncated
PAD_ID = 0


def encode(sp: spm.SentencePieceProcessor, text: str) -> tuple[np.ndarray, np.ndarray]:
    ids = sp.encode(text, out_type=int)[:MAX_LEN]
    length = max(len(ids), 1)
    padded = np.full((1, MAX_LEN), PAD_ID, dtype=np.int64)
    padded[0, : len(ids)] = ids
    return padded, np.array([length], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", nargs="+", help="one or more review texts")
    parser.add_argument("--model", type=Path, default=MODEL, help="ONNX model path")
    args = parser.parse_args()

    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])

    for text in args.texts:
        input_ids, lengths = encode(sp, text)
        (logit,) = session.run(["logits"], {"input_ids": input_ids, "lengths": lengths})
        p_pos = float(1.0 / (1.0 + np.exp(-logit.reshape(-1)[0])))
        label = "positive" if p_pos >= 0.5 else "negative"
        print(f"{label:8s}  p(positive)={p_pos:.3f}  |  {text}")


if __name__ == "__main__":
    main()
