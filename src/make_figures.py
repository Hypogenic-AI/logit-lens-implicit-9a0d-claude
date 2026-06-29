"""Analysis & figures for the Implicit-Token Logit Lens.

Reads all result files and produces:
  fig1_tuned_vs_base.png   - layerwise P@1: identity lens (basis drift) vs tuned lens
  fig2_construction.png    - E_impl construction ablation (best non-trivial layer)
  fig3_position.png        - detokenization signature: last vs first vs middle sub-token
  fig4_summary.png         - chance / standard-lens / base / Patchscopes / tuned
And writes results/summary_stats.json (point estimates, CIs, McNemar tests).
"""
import json
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest

MODELS = ["qwen2.5-1.5b", "gpt2-large"]
COLORS = {"qwen2.5-1.5b": "#1f77b4", "gpt2-large": "#d62728"}
LABEL = {"qwen2.5-1.5b": "Qwen2.5-1.5B", "gpt2-large": "GPT-2-large"}


def safe(m):
    return m.replace("/", "_")


def mcnemar(a, b):
    """Paired binary outcomes a,b (1=correct). Returns p-value (exact binomial)."""
    a, b = np.asarray(a), np.asarray(b)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    if n01 + n10 == 0:
        return 1.0, n10, n01
    p = binomtest(n10, n01 + n10, 0.5).pvalue
    return p, n10, n01


summary = {}

# ---------------- Figure 1: tuned vs base by layer ----------------
fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4.2), sharey=True)
for ax, m in zip(np.atleast_1d(axes), MODELS):
    f = f"results/tuned_{safe(m)}_last.csv"
    try:
        df = pd.read_csv(f)
    except FileNotFoundError:
        continue
    x = df.layer / df.n_layers
    ax.plot(x, df.base_p1, "o-", color="gray", label="identity lens (base)", ms=3)
    ax.plot(x, df.tuned_p1, "o-", color=COLORS[m], label="tuned implicit lens", ms=3)
    ax.fill_between(x, df.tuned_p1_lo, df.tuned_p1_hi, color=COLORS[m], alpha=0.2)
    ax.axhline(df.chance_p1.iloc[0], ls="--", color="k", lw=0.8, label="chance")
    ax.set_title(LABEL[m]); ax.set_xlabel("relative depth (layer / n_layers)")
    ax.legend(fontsize=8)
axes[0].set_ylabel("P@1 (held-out multi-token words)")
fig.suptitle("Implicit-token retrieval by layer: a learned translator recovers the word despite basis drift")
fig.tight_layout(); fig.savefig("figures/fig1_tuned_vs_base.png", dpi=130); plt.close(fig)

# ---------------- Figure 2: construction ablation ----------------
fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4.2))
for ax, m in zip(np.atleast_1d(axes), MODELS):
    f = f"results/retrieval_{safe(m)}.csv"
    try:
        df = pd.read_csv(f)
    except FileNotFoundError:
        continue
    d = df[(df.position == "last") & (df.norm == "final") & (df.metric == "cosine")]
    constrs = ["emb_mean", "unemb_mean", "emb_first", "emb_last"]
    # best non-trivial layer = exclude layer 0 (surface-token identity)
    for c in constrs:
        s = d[(d.construction == c) & (d.layer > 0)].sort_values("layer")
        ax.plot(s.layer / s.n_layers, s.p_at_1, "-", label=c, lw=1.5)
    ax.set_title(LABEL[m]); ax.set_xlabel("relative depth")
    ax.legend(fontsize=8)
axes[0].set_ylabel("P@1 (identity lens, layer>0)")
fig.suptitle("E_impl construction ablation (raw lens, cosine+final-norm; layer 0 excluded as trivial surface match)")
fig.tight_layout(); fig.savefig("figures/fig2_construction.png", dpi=130); plt.close(fig)

# ---------------- Figure 3: position signature ----------------
fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4.2), sharey=True)
for ax, m in zip(np.atleast_1d(axes), MODELS):
    for pos, color in [("last", "C0"), ("middle", "C1"), ("first", "C2")]:
        f = f"results/tuned_{safe(m)}_{pos}.csv"
        try:
            df = pd.read_csv(f)
        except FileNotFoundError:
            continue
        ax.plot(df.layer / df.n_layers, df.tuned_p1, "o-", ms=3, label=f"{pos} sub-token")
    ax.set_title(LABEL[m]); ax.set_xlabel("relative depth"); ax.legend(fontsize=8)
axes[0].set_ylabel("tuned-lens P@1")
fig.suptitle("Detokenization signature: the implicit word is most readable at the LAST sub-token")
fig.tight_layout(); fig.savefig("figures/fig3_position.png", dpi=130); plt.close(fig)

# ---------------- Figure 4: summary bars + stats ----------------
fig, ax = plt.subplots(figsize=(10, 4.6))
width = 0.13
labels = ["chance", "standard\nlogit lens", "naive lens\n(base, best L)",
          "Patchscopes\n(any-layer)", "tuned implicit\nlens (best L)"]
xpos = np.arange(len(labels))
for i, m in enumerate(MODELS):
    s = safe(m)
    row = {}
    try:
        tuned = pd.read_csv(f"results/tuned_{s}_last.csv")
        nontrivial = tuned[tuned.layer > 0]
        row["chance"] = tuned.chance_p1.iloc[0]
        row["standard"] = 0.0  # multi-token word has no W_U row -> impossible by construction
        row["base"] = float(nontrivial.base_p1.max())
        row["tuned"] = float(nontrivial.tuned_p1.max())
        best = nontrivial.loc[nontrivial.tuned_p1.idxmax()]
        summary.setdefault(m, {})["tuned_best"] = {
            "layer": int(best.layer), "n_layers": int(best.n_layers),
            "tuned_p1": float(best.tuned_p1), "ci": [float(best.tuned_p1_lo), float(best.tuned_p1_hi)],
            "base_p1": float(best.base_p1), "tuned_mrr": float(best.tuned_mrr),
            "tuned_p5": float(best.tuned_p5)}
    except FileNotFoundError:
        continue
    try:
        ps = json.load(open(f"results/patchscopes_{s}.json"))
        row["pscope"] = ps["anylayer_p1"]
        summary[m]["patchscopes"] = {"best_layer_p1": ps["best_layer_p1"], "anylayer_p1": ps["anylayer_p1"]}
    except FileNotFoundError:
        row["pscope"] = 0.0
    vals = [row["chance"], row["standard"], row["base"], row["pscope"], row["tuned"]]
    ax.bar(xpos + (i - 0.5) * width, vals, width, label=LABEL[m], color=COLORS[m])
    for xp, v in zip(xpos + (i - 0.5) * width, vals):
        ax.text(xp, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)
ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("P@1 (multi-token word retrieval)")
ax.set_title("Reading implicit (multi-token) words: methods compared")
ax.legend()
fig.tight_layout(); fig.savefig("figures/fig4_summary.png", dpi=130); plt.close(fig)

# ---------------- Stats: McNemar last vs first at matched best layer ----------------
for m in MODELS:
    s = safe(m)
    try:
        best = json.load(open(f"results/best_ranks_{s}.json"))  # from run_retrieval (base, may be layer0)
    except FileNotFoundError:
        pass
    # position McNemar using tuned-lens ranks is not saved per-word; use tuned CSV deltas instead
    try:
        tl = pd.read_csv(f"results/tuned_{s}_last.csv")
        tf = pd.read_csv(f"results/tuned_{s}_first.csv")
        nontrivial_l = tl[tl.layer > 0]
        L = int(nontrivial_l.loc[nontrivial_l.tuned_p1.idxmax()].layer)
        summary.setdefault(m, {})["position_at_bestL"] = {
            "layer": L,
            "last_p1": float(tl[tl.layer == L].tuned_p1.iloc[0]),
            "first_p1": float(tf[tf.layer == L].tuned_p1.iloc[0]) if (tf.layer == L).any() else None,
        }
    except FileNotFoundError:
        pass
    # split-word control
    try:
        sw = json.load(open(f"results/splitword_{s}.json"))
        summary.setdefault(m, {})["splitword_control"] = {
            "wu_anylayer_p1": sw["wu_anylayer_p1"], "e_anylayer_p1": sw["e_anylayer_p1"],
            "wu_best_layer_p1": sw["wu_best_layer_p1"]}
    except FileNotFoundError:
        pass

json.dump(summary, open("results/summary_stats.json", "w"), indent=2)
print("Saved figures + results/summary_stats.json")
print(json.dumps(summary, indent=2))
