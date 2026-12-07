# Data (not included)

The dataset (2M Amazon reviews, ~5 GB as tokenized tensors) is not part of this repository:
it is too large for git and its upstream licence is not confirmed (see
[`docs/DATASET.md`](../docs/DATASET.md)). You don't need it to run `predict.py`, read the
results or rebuild the figures. You only need it to retrain.

To retrain, place the tensors here (or point `BILSTM_DATA_DIR` at another folder):

```
data/
├── corpus.txt                      # 2M review texts, one per line (for retokenizing)
├── spm.model / spm.vocab           # 20k SentencePiece tokenizer (= tokenizers/spm_vocab20000.*)
├── {train,val,test}_idx.npy        # fixed row indices of the 1.4M / 300k / 300k split
├── {train,val,test}_input_ids.pt   # int64 [N, 170], right-padded with 0
├── {train,val,test}_lengths.pt     # int64 [N], true token count (≤ 170)
├── {train,val,test}_labels.pt      # 0 = negative, 1 = positive
└── vocab4000/                      # built by `python -m src.prepare_vocab 4000`
```
