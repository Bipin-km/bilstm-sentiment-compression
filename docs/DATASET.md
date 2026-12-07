# Dataset

Binary sentiment-classification data over Amazon product reviews. Everything below was
reconstructed by inspecting the dataset files (the raw CSV, `corpus.txt`, `spm.model` and the
`train/val/test_*.pt` tensors), because the original data-preparation script was not kept. Claims are marked **confirmed** (verified by inspection) or
**inferred** (strong circumstantial evidence, not certain) so this can be cited honestly.

## What this is

A balanced, tokenized, pre-split binary sentiment dataset built from a much larger pool of
Amazon reviews. Working set: **2,000,000 reviews**, exactly balanced 1,000,000
positive / 1,000,000 negative, drawn as a shuffled sample from a 32.47M-review raw pool.

## Provenance — **inferred, not confirmed**

No download script was kept, so the exact source dataset and version can't be certified.
The evidence points strongly at `McAuley-Lab/Amazon-Reviews-2023`:
- Manual sampling of `corpus.txt` shows two clearly dominant product domains: **beauty/personal
  care** (shampoo, deodorant, hair dye, nail/gel polish, skincare, trimmers) and **movies/TV**
  (film reviews, DVDs, "this movie," genre commentary) — the two categories
  (`raw_review_Beauty_and_Personal_Care`, `raw_review_Movies_and_TV`) that an earlier version
  of this project used from that dataset.
- No category/product-ID column survives in `dataset-003.csv` (only `text,sentiment`), so the
  presence of additional categories beyond these two can't be ruled out.

## Raw pool (`dataset-003.csv`) — **confirmed**

- 32,473,903 rows, columns `text,sentiment` (binary, already collapsed from star rating).
- Natural class skew: **26,598,674 positive (81.9%) / 5,875,229 negative (18.1%)** — consistent
  with real-world Amazon review skew and with a labeling scheme that drops neutral reviews
  (see below), which removes middling scores that would otherwise pad the negative class.
- Contains unescaped markup: **637,220 rows (~2.0%)** have HTML entities (e.g. `&#34;`), and
  **3,022,557 rows (~9.3%)** contain literal `<br` tags. No HTML cleanup was applied before
  tokenization.

## Labeling scheme — **inferred**

An exploratory plot from data preparation (not included) is titled
*"Star Rating Distribution (After Filtering Neutrals)"* — confirming 3-star reviews were
filtered out entirely before binarizing, rather than folded into "positive" as an earlier
`rating >= 3` rule did. Consistent with 4–5★ → positive, 1–2★ → negative,
3★ dropped. (The plot itself is empty, so this is read from its title only.)

## Sampling — **confirmed**

The 2,000,000-review working set is a **shuffled sample, not a contiguous slice**: the first
line of `corpus.txt` was located at row 19,635,677 of the 32.47M-row CSV, not row 1. Since no
sampling script survives, this exact sample cannot be regenerated from the raw CSV — treat
`corpus.txt` and the split tensors as the source of truth, not reproducible byproducts.

Implied sampling rates given the raw pool's skew: roughly all ~5.9M negatives were
undersampled down to 1M (~17% keep rate) while positives were undersampled far harder
(~3.8% keep rate from 26.6M) to force the 1:1 balance.

## Splits — **confirmed**

| Split | Rows | Positive | Negative | Share |
|---|---|---|---|---|
| train | 1,400,000 | 700,000 | 700,000 | 70% |
| val   | 300,000   | 150,000 | 150,000 | 15% |
| test  | 300,000   | 150,000 | 150,000 | 15% |

Every split is exactly 50/50 — the split was stratified by label, not a naive random cut.
`train/val/test_idx.npy` give each row's position in the original 2M-row order (0–1,999,999),
so the split is reproducible from `corpus.txt` as long as those index files are kept.

## Tokenization — **confirmed**

- SentencePiece **Unigram language model** (not BPE — checked directly against the
  trainer_spec protobuf, `model_type=1`), **20,000-token vocabulary** (`spm.model` /
  `spm.vocab`) — smaller than the original TF project's 30,000-token BPE vocab, and a
  different algorithm besides.
- `character_coverage=0.9995`, normalization rule `nmt_nfkc` (Unicode NFKC + NMT-style
  whitespace/punctuation handling — does not lowercase), `byte_fallback=False`.
- Whitespace-marked pieces (`▁`); reserved specials at fixed IDs: `<pad>=0`, `<unk>=1`,
  `<s>=2`, `</s>=3`.
- Fixed sequence length **170 tokens**, pad/truncate applied **post**-sequence (padding
  appended after the real tokens, not prepended).

## Sequence length distribution — **confirmed**

Computed over all 2,000,000 rows (`*_lengths.pt`):

| Stat | Value |
|---|---|
| min | 1 |
| median | 29 |
| mean | 45.2 |
| p90 | 112 |
| p95 | 170 (already at cap) |
| max (cap) | 170 |
| truncated (len ≥ 170) | 101,652 rows — **5.08%** |

Matches `../figures/sequence_lengths.png`: a right-skewed distribution
peaking around 8–12 tokens, with a distinct spike at the 170 cap from truncated long reviews.

## Files (not distributed)

| File | Rows | What it is |
|---|---|---|
| `dataset-003.csv` | 32,473,903 | Raw pool, `text,sentiment`; source of the 2M sample |
| `corpus.txt` | 2,000,000 | Plain text of the working sample, one review per line, no labels |
| `spm.model` / `spm.vocab` | — | Trained SentencePiece tokenizer, 20k vocab |
| `train_input_ids.pt` / `val_input_ids.pt` / `test_input_ids.pt` | 1.4M / 300k / 300k | Tokenized, int64, shape `(n, 170)` |
| `train_labels.pt` / `val_labels.pt` / `test_labels.pt` | 1.4M / 300k / 300k | float32, 0.0/1.0 |
| `train_lengths.pt` / `val_lengths.pt` / `test_lengths.pt` | 1.4M / 300k / 300k | int64, pre-padding token count |
| `train_idx.npy` / `val_idx.npy` / `test_idx.npy` | 1.4M / 300k / 300k | int64, each row's position in `corpus.txt`'s order |

## Limitations

The sampling, neutral filtering, balancing, tokenizer training and split were not recorded
as a script. This document reconstructs them from the files. The fixed split indices
(`*_idx.npy`) make the train/val/test split itself reproducible.
