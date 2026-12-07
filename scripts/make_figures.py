"""Regenerate every results figure from results/*/metrics.json.

Usage: python scripts/make_figures.py
Writes PDF and PNG versions to figures/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)

# ---- palette (colorblind-safe, consistent across figures) ----------------
C_BASE = "#4C72B0"
C_PRUNE = "#DD8452"
C_EMB = "#55A868"
C_KD = "#C44E52"
C_QUANT = "#8172B2"
C_CTRL = "#937860"
C_GRID = "#B0B0B0"

plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "axes.grid": True,
    "grid.color": C_GRID,
    "grid.alpha": 0.35,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def load(phase):
    with open(RESULTS / phase / "metrics.json") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# LTH pruning sweep (unstructured vs structured), accuracy vs sparsity
# ---------------------------------------------------------------------------
p2 = load("phase2")


def sweep_xy(sweep):
    xs = sorted(float(k) for k in sweep)
    ys = [sweep[f"{x:.2f}"]["accuracy"] * 100 for x in xs]
    return xs, ys


ux, uy = sweep_xy(p2["unstructured_sweep"])
sx, sy = sweep_xy(p2["structured_sweep"])
baseline_acc = load("phase1")["accuracy_mean"] * 100

fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.axhline(baseline_acc, color="black", linestyle=":", linewidth=1, label="Baseline (0% sparsity)")
ax.plot([x * 100 for x in ux], uy, "o-", color=C_PRUNE, ms=4, linewidth=1.4, label="Unstructured")
ax.plot([x * 100 for x in sx], sy, "s-", color=C_KD, ms=4, linewidth=1.4, label="Structured")
ax.axvline(p2["unstructured_knee"] * 100, color=C_PRUNE, linestyle="--", linewidth=0.8, alpha=0.6)
ax.set_xlabel("Dense+BiLSTM target sparsity (%)")
ax.set_ylabel("Test accuracy (%)")
ax.set_ylim(45, 97)
ax.set_xlim(45, 102)
# Explicit ticks so the 94.0-94.3% band, where most points sit, is labeled.
ax.set_yticks([50, 60, 70, 80, 94])
ax.legend(loc="lower left", frameon=False, fontsize=7.5)
fig.tight_layout(pad=0.4)
save(fig, "fig_pruning_sweep")
plt.close(fig)

# ---------------------------------------------------------------------------
# Embedding compression candidates: accuracy vs embedding size
# ---------------------------------------------------------------------------
p3 = load("phase3")
cands = p3["candidates"]
labels = {
    "vocab_8000": "Vocab 8000",
    "vocab_4000": "Vocab 4000",
    "factorized_rank16": "Factorized (rank 16)",
    "ptq_per_tensor": "INT8 PTQ (per-tensor)",
    "ptq_per_row": "INT8 PTQ (per-row)",
}
markers = {"vocab_8000": "o", "vocab_4000": "s", "factorized_rank16": "^",
           "ptq_per_tensor": "D", "ptq_per_row": "P"}
colors = {"vocab_8000": C_EMB, "vocab_4000": "#2E6F40", "factorized_rank16": "#64B5CD",
          "ptq_per_tensor": C_PRUNE, "ptq_per_row": C_QUANT}

fig, ax = plt.subplots(figsize=(3.4, 2.9))
base_emb_mb = 20000 * 64 * 4 / 1e6  # fp32 baseline embedding, MB
base_acc = p3["baseline_accuracy"] * 100
ax.scatter([base_emb_mb], [base_acc], marker="*", s=110, color="black",
           edgecolor="black", linewidth=0.4, zorder=5, label="Baseline (20k$\\times$64 fp32)")

for key, c in cands.items():
    size_mb = c.get("embedding_bytes_compressed", c["embedding_total_bytes_fp32"]) / 1e6
    acc = c["accuracy"] * 100
    ax.scatter(size_mb, acc, marker=markers[key], s=60, color=colors[key],
               edgecolor="black", linewidth=0.4, zorder=4, label=labels[key])

ax.set_xlabel("Embedding table size (MB)")
ax.set_ylabel("Test accuracy (%)")
ax.set_ylim(93.95, 94.55)
ax.set_xlim(0.5, 6.4)
ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="none",
          fontsize=6.3, markerscale=0.9, labelspacing=0.4, handletextpad=0.4)
fig.tight_layout()
save(fig, "fig_embedding_compression")
plt.close(fig)

# ---------------------------------------------------------------------------
# KD variant comparison (bar chart, single-seed 3-way + 3-seed winner)
# ---------------------------------------------------------------------------
p4 = load("phase4")
variants = ["vanilla", "fitnets", "afd"]
vnames = ["Vanilla KD", "FitNets", "AFD"]
vacc = [p4["per_variant"][v]["accuracy"] * 100 for v in variants]
vcolors = [C_KD, "#64B5CD", C_CTRL]

fig, ax = plt.subplots(figsize=(3.4, 2.6))
bars = ax.bar(vnames, vacc, color=vcolors, edgecolor="black", linewidth=0.5, width=0.6)
ax.axhline(baseline_acc, color="black", linestyle=":", linewidth=1, label="Full baseline")
for b, v in zip(bars, vacc):
    yoff = 0.65 if (baseline_acc - v) < 1.0 else 0.4
    ax.text(b.get_x() + b.get_width() / 2, v + yoff, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_ylabel("Test accuracy (%)")
ax.set_ylim(85, 97)
ax.legend(loc="upper right", frameon=False, fontsize=7.5)
fig.tight_layout()
save(fig, "fig_kd_variants")
plt.close(fig)

# ---------------------------------------------------------------------------
# Quantization candidates: accuracy vs size, with latency
# ---------------------------------------------------------------------------
p5 = load("phase5")
p5b = load("phase5_onnx")
qcands = dict(p5["candidates"])
qcands["onnx_int8"] = p5b["int8"]
qlabels = {"fp32": "FP32 (student)", "dynamic": "Dynamic INT8 (PyTorch)", "static_ptq": "Static PTQ",
           "qat": "QAT (20k-row FT)", "onnx_int8": "ONNX Runtime INT8 (sel.)"}
qcolors = {"fp32": C_CTRL, "dynamic": "#64B5CD", "static_ptq": "#8DA0CB", "qat": C_KD,
           "onnx_int8": C_QUANT}
qmarkers = {"fp32": "*", "dynamic": "o", "static_ptq": "D", "qat": "^", "onnx_int8": "P"}

fig, ax = plt.subplots(figsize=(3.4, 2.6))
for key, c in qcands.items():
    size_kb = c["size_bytes"] / 1e3
    ax.scatter(size_kb, c["accuracy"] * 100, marker=qmarkers[key],
               s=90 if key in ("fp32", "onnx_int8") else 60,
               color=qcolors[key], edgecolor="black", linewidth=0.4, zorder=4, label=qlabels[key])
ax.set_xlabel("Model file size (KB)")
ax.set_ylabel("Test accuracy (%)")
ax.set_ylim(89.5, 94.5)
ax.legend(loc="lower right", frameon=False, fontsize=7)
fig.tight_layout()
save(fig, "fig_quantization")
plt.close(fig)

# ---------------------------------------------------------------------------
# end-to-end accuracy vs. dense-equivalent size, all pipeline stages
# ---------------------------------------------------------------------------
p6 = load("phase6")
rows = {r["stage"]: r for r in p6["rows"]}
# Add the quantized equal-parameter control (Phase 6b) as an extra stage.
p6b = load("phase6b_control_onnx")
rows["equal_size_control_onnx"] = {
    "raw_file_bytes": p6b["int8"]["size_bytes"],
    "accuracy": p6b["int8"]["accuracy"],
}
p6c = load("phase6c_embedding_quant")
rows["quantized_onnx_with_embedding"] = {
    "raw_file_bytes": p6c["size_bytes"],
    "accuracy": p6c["accuracy"],
}
stage_order = ["baseline", "pruned_97pct", "embedding_vocab_4000", "distilled_vanilla",
               "quantized_dynamic", "quantized_onnx", "no_kd_control", "equal_size_control",
               "equal_size_control_onnx", "quantized_onnx_with_embedding"]
stage_label = {
    "baseline": "Baseline",
    "pruned_97pct": "+ 97% pruning only",
    "embedding_vocab_4000": "Embedding only (vocab 4000)",
    "distilled_vanilla": "Pruned+Emb+KD (final, pre-quant)",
    "quantized_dynamic": "+ INT8 dynamic quant (PyTorch, alt.)",
    "quantized_onnx": "+ INT8 ONNX Runtime quant (deployed)",
    "no_kd_control": "Pruned+Emb, no KD (control)",
    "equal_size_control": "Equal-parameter control ($\\equiv$ embedding only)",
    "equal_size_control_onnx": "Equal-parameter control, ONNX INT8",
    "quantized_onnx_with_embedding": "+ INT8 ONNX quant, embedding incl. (untested extension)",
}
stage_color = {
    "baseline": C_BASE, "pruned_97pct": C_PRUNE, "embedding_vocab_4000": C_EMB,
    "distilled_vanilla": C_KD, "quantized_dynamic": "#8DA0CB", "quantized_onnx": C_QUANT,
    "no_kd_control": C_CTRL, "equal_size_control": "#64B5CD",
    "equal_size_control_onnx": "#1B7837", "quantized_onnx_with_embedding": "#B8860B",
}
stage_marker = {
    "baseline": "*", "pruned_97pct": "o", "embedding_vocab_4000": "o",
    "distilled_vanilla": "D", "quantized_dynamic": "s", "quantized_onnx": "P",
    "no_kd_control": "x", "equal_size_control": "^", "equal_size_control_onnx": "h",
    "quantized_onnx_with_embedding": "v",
}

fig, ax = plt.subplots(figsize=(7.0, 3.2))
for stage in stage_order:
    r = rows[stage]
    size_kb = r["raw_file_bytes"] / 1e3
    acc = r["accuracy"] * 100
    ms = 150 if stage == "baseline" else 100
    filled = stage_marker[stage] not in ("x", "+")
    ax.scatter(size_kb, acc, marker=stage_marker[stage], s=ms, color=stage_color[stage],
               edgecolor="black" if filled else None, linewidth=0.5,
               zorder=4, label=stage_label[stage])

ax.set_xlabel("On-disk model size (KB, log scale)")
ax.set_ylabel("Test accuracy (%)")
ax.set_xscale("log")
ax.set_ylim(93.3, 94.5)
ax.set_yticks([93.5, 94.0, 94.5])
ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1, frameon=False,
          fontsize=6.6, markerscale=0.7, labelspacing=0.6, handletextpad=0.4)
fig.tight_layout()
save(fig, "fig_accuracy_vs_size")
plt.close(fig)

# ---------------------------------------------------------------------------
# interaction effect bar chart (additive expectation vs measured)
# ---------------------------------------------------------------------------
configs = ["Baseline", "Embedding\nonly", "Pruning\nonly", "Combined,\nno KD", "Combined,\nwith KD\n(final)"]
# All values are 3-seed means.
p6d = load("phase6d_multiseed_controls")
accs = [
    baseline_acc,
    p3["winner_3seed_stats"]["accuracy_mean"] * 100,
    p2["winner_3seed_stats"]["accuracy_mean"] * 100,
    p6d["no_kd_control_3seed"]["accuracy_mean"] * 100,
    p4["winner_3seed_stats"]["accuracy_mean"] * 100,
]
# Additive expectation: baseline minus each technique's separate cost, using the
# rounded displayed values (94.33 - 0.14 - 0.27).
base_r, emb_r, prune_r = round(baseline_acc, 2), round(accs[1], 2), round(accs[2], 2)
additive_expected = base_r - (base_r - emb_r) - (base_r - prune_r)

fig, ax = plt.subplots(figsize=(3.4, 3.0))
bar_colors = [C_BASE, C_EMB, C_PRUNE, C_CTRL, C_KD]
xpos = range(len(configs))
bars = ax.bar(xpos, accs, color=bar_colors, edgecolor="black", linewidth=0.5, width=0.62)
ax.axhline(additive_expected, color="black", linestyle="--", linewidth=1,
           label=f"Additive expectation ({additive_expected:.2f}%)")
for b, v in zip(bars, accs):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=6.8)
ax.set_xticks(list(xpos))
ax.set_xticklabels(configs, fontsize=6.2)
ax.set_ylabel("Test accuracy (%)")
ax.set_ylim(93.0, 94.6)
ax.legend(loc="upper right", frameon=False, fontsize=6.8)
fig.tight_layout()
save(fig, "fig_interaction_effect")
plt.close(fig)

print("Figures written to", OUT)
for f in sorted(OUT.glob("fig_*.pdf")):
    print(" -", f.name)
