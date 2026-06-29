"""Paired significance tests (McNemar) at each model's best tuned layer.

(1) tuned implicit lens vs identity (base) lens  -- same words, same layer
(2) last vs first sub-token (detokenization signature) -- same words, same layer
Effect sizes reported as accuracy deltas; CIs from train_translator's bootstrap.
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import binomtest

from common import load_model, set_seed
from lens import build_E_impl, extract_word_states, rank_of_true
from train_translator import train_layer


def mcnemar(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    n10 = int(((a == 1) & (b == 0)).sum())  # a correct, b wrong
    n01 = int(((a == 0) & (b == 1)).sum())
    if n10 + n01 == 0:
        return 1.0, n10, n01
    return binomtest(n10, n10 + n01, 0.5).pvalue, n10, n01


def run(model_name):
    set_seed(42)
    safe = model_name.replace("/", "_")
    bank = json.load(open(f"results/bank_{safe}.json"))
    tr, te = bank["train_bank"], bank["test_bank"]
    model, tok = load_model(model_name)
    d = model.config.hidden_size
    # best layer from saved tuned results (exclude trivial layer 0)
    tl = pd.read_csv(f"results/tuned_{safe}_last.csv")
    L = int(tl[tl.layer > 0].loc[tl[tl.layer > 0].tuned_p1.idxmax()].layer)

    Etr = build_E_impl(model, tr, "emb_mean")
    Ete = build_E_impl(model, te, "emb_mean")

    out = {"model": model_name, "best_layer": L}
    # last position: base vs tuned
    Htr_l = extract_word_states(model, tok, tr, position="last")[L]
    Hte_l = extract_word_states(model, tok, te, position="last")[L]
    base_correct = (rank_of_true(F.normalize(Hte_l, dim=-1) @ F.normalize(Ete, dim=-1).T) == 1).astype(int)
    ranks_last, _ = train_layer(Htr_l, Etr, Hte_l, Ete, d)
    tuned_last_correct = (ranks_last == 1).astype(int)
    p, n10, n01 = mcnemar(tuned_last_correct, base_correct)
    out["tuned_vs_base"] = {"tuned_p1": float(tuned_last_correct.mean()),
                            "base_p1": float(base_correct.mean()),
                            "delta": float(tuned_last_correct.mean() - base_correct.mean()),
                            "mcnemar_p": p, "n_tuned_only": n10, "n_base_only": n01}

    # first position tuned, compare to last
    Htr_f = extract_word_states(model, tok, tr, position="first")[L]
    Hte_f = extract_word_states(model, tok, te, position="first")[L]
    ranks_first, _ = train_layer(Htr_f, Etr, Hte_f, Ete, d)
    tuned_first_correct = (ranks_first == 1).astype(int)
    p2, n10b, n01b = mcnemar(tuned_last_correct, tuned_first_correct)
    out["last_vs_first"] = {"last_p1": float(tuned_last_correct.mean()),
                            "first_p1": float(tuned_first_correct.mean()),
                            "delta": float(tuned_last_correct.mean() - tuned_first_correct.mean()),
                            "mcnemar_p": p2, "n_last_only": n10b, "n_first_only": n01b}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import sys
    res = {m: run(m) for m in ["qwen2.5-1.5b", "gpt2-large"]}
    json.dump(res, open("results/paired_stats.json", "w"), indent=2)
    print("saved results/paired_stats.json")
