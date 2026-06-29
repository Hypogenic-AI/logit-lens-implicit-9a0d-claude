"""Experiment 1 + 2 + 3: layerwise retrieval of multi-token (implicit) words.

For each (construction, norm, metric, sub-token position), at every layer, project the
word's hidden state onto E_impl and record the rank of the correct word among the bank.
Saves a tidy results table.
"""
import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch

from common import load_model, set_seed, apply_final_norm
from lens import (
    build_E_impl, extract_word_states, retrieval_scores, rank_of_true,
    metrics_from_ranks, bootstrap_ci, p1_fn,
)

CONSTRUCTIONS = ["emb_mean", "unemb_mean", "emb_first", "emb_last"]


def run(model_name, n_words=1500, positions=("last",), do_ci=True, tag=""):
    set_seed(42)
    safe = model_name.replace("/", "_")
    bank = json.load(open(f"results/bank_{safe}.json"))["test_bank"][:n_words]
    N = len(bank)
    chance_p1 = 1.0 / N
    print(f"[{model_name}] retrieval over N={N} implicit words (chance P@1={chance_p1:.4f})")

    model, tok = load_model(model_name)
    n_layers = model.config.num_hidden_layers

    # Precompute E_impl for each construction
    E_impls = {m: build_E_impl(model, bank, m) for m in CONSTRUCTIONS}

    rows = []
    for position in positions:
        t0 = time.time()
        H = extract_word_states(model, tok, bank, position=position)  # [L+1, N, d]
        print(f"  position={position}: extracted states in {time.time()-t0:.1f}s")
        for norm_mode in ("none", "final"):
            Hn = H
            if norm_mode == "final":
                Hn = torch.stack([apply_final_norm(model, H[l]) for l in range(H.shape[0])], 0)
            for layer in range(H.shape[0]):
                hL = Hn[layer]  # [N, d]
                for constr in CONSTRUCTIONS:
                    for metric in ("dot", "cosine"):
                        scores = retrieval_scores(hL, E_impls[constr], metric)
                        ranks = rank_of_true(scores)
                        m = metrics_from_ranks(ranks)
                        rec = dict(model=model_name, position=position, norm=norm_mode,
                                   layer=layer, n_layers=n_layers, construction=constr,
                                   metric=metric, chance_p1=chance_p1, **m)
                        rows.append(rec)
    df = pd.DataFrame(rows)
    out = f"results/retrieval_{safe}{tag}.csv"
    df.to_csv(out, index=False)
    print(f"  saved {out} ({len(df)} rows)")

    # Report best config (last position, by P@1) + bootstrap CI
    sub = df[df.position == "last"]
    best = sub.loc[sub.p_at_1.idxmax()]
    print(f"\n  BEST (last-token): {best.construction}/{best.norm}/{best.metric} "
          f"layer {int(best.layer)}/{n_layers}  P@1={best.p_at_1:.3f}  "
          f"P@5={best.p_at_5:.3f}  MRR={best.mrr:.3f}")

    if do_ci:
        # recompute ranks for the best config to get CI
        H = extract_word_states(model, tok, bank, position="last")
        Hn = H if best.norm == "none" else torch.stack(
            [apply_final_norm(model, H[l]) for l in range(H.shape[0])], 0)
        scores = retrieval_scores(Hn[int(best.layer)], E_impls[best.construction], best.metric)
        ranks = rank_of_true(scores)
        lo, hi = bootstrap_ci(ranks, p1_fn)
        print(f"  P@1 95% CI = [{lo:.3f}, {hi:.3f}]")
        json.dump({"best_config": best.to_dict(), "p1_ci": [lo, hi],
                   "ranks": ranks.tolist()},
                  open(f"results/best_ranks_{safe}{tag}.json", "w"))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--n_words", type=int, default=1500)
    ap.add_argument("--positions", default="last,first,middle")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_ci", action="store_true")
    args = ap.parse_args()
    run(args.model, args.n_words, tuple(args.positions.split(",")),
        do_ci=not args.no_ci, tag=args.tag)
