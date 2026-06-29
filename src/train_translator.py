"""Tuned Implicit-Token Lens: a learned per-layer affine translator.

For each layer L we learn an affine map (W_L, b_L) so that the (whitened) hidden state
at the last sub-token of a multi-token word, after translation, retrieves the word's
implicit row E_impl[word]. Trained on a TRAIN bank of words, evaluated on a DISJOINT
TEST bank -> tests generalization (H3), and whether the implicit word is *linearly
recoverable* from middle layers despite basis drift.

This is the implicit-token analogue of the Tuned Lens (Belrose 2023).
"""
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import load_model, set_seed
from lens import build_E_impl, extract_word_states, rank_of_true, metrics_from_ranks, bootstrap_ci, p1_fn


def train_layer(Xtr, Etr, Xte, Ete, d, steps=600, lr=1e-3, wd=1e-4, seed=42):
    """Learn affine W,b mapping whitened hidden states -> implicit-row directions.

    logits = normalize(Xw @ W + b) @ normalize(E)^T * temp ; CE retrieval loss.
    Returns test ranks (1-based) under the learned translator.
    """
    torch.manual_seed(seed)
    dev = Xtr.device
    # whiten inputs using TRAIN statistics only (no leakage from test)
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True) + 1e-6
    Xtr_w = (Xtr - mu) / sd
    Xte_w = (Xte - mu) / sd
    Etr_u = F.normalize(Etr, dim=-1)
    Ete_u = F.normalize(Ete, dim=-1)

    W = nn.Parameter(torch.eye(d, device=dev) * 0.1)
    b = nn.Parameter(torch.zeros(d, device=dev))
    temp = nn.Parameter(torch.tensor(10.0, device=dev))
    opt = torch.optim.Adam([W, b, temp], lr=lr, weight_decay=wd)
    Ntr = Xtr.shape[0]
    target = torch.arange(Ntr, device=dev)

    for step in range(steps):
        opt.zero_grad()
        q = F.normalize(Xtr_w @ W + b, dim=-1)
        logits = q @ Etr_u.T * temp
        loss = F.cross_entropy(logits, target)
        loss.backward()
        opt.step()

    with torch.no_grad():
        qte = F.normalize(Xte_w @ W + b, dim=-1)
        scores = qte @ Ete_u.T  # [Nte, Nte]
        ranks = rank_of_true(scores)
    return ranks, float(loss.item())


def main(model_name, construction="emb_mean", layers=None, tag="", position="last"):
    set_seed(42)
    safe = model_name.replace("/", "_")
    bank = json.load(open(f"results/bank_{safe}.json"))
    train_bank, test_bank = bank["train_bank"], bank["test_bank"]
    Ntr, Nte = len(train_bank), len(test_bank)
    chance = 1.0 / Nte
    print(f"[{model_name}] tuned implicit lens | train={Ntr} test={Nte} "
          f"pos={position} chance P@1={chance:.4f}")

    model, tok = load_model(model_name)
    d = model.config.hidden_size
    nL = model.config.num_hidden_layers

    Etr = build_E_impl(model, train_bank, construction)
    Ete = build_E_impl(model, test_bank, construction)

    print(f"  extracting hidden states (sub-token position={position})...")
    Htr = extract_word_states(model, tok, train_bank, position=position)  # [L+1, Ntr, d]
    Hte = extract_word_states(model, tok, test_bank, position=position)

    if layers is None:
        layers = list(range(nL + 1))
    out = []
    for L in layers:
        # baseline (identity translator): cosine retrieval, no training
        with torch.no_grad():
            base_scores = F.normalize(Hte[L], dim=-1) @ F.normalize(Ete, dim=-1).T
            base_ranks = rank_of_true(base_scores)
        base = metrics_from_ranks(base_ranks)

        ranks, loss = train_layer(Htr[L], Etr, Hte[L], Ete, d)
        tuned = metrics_from_ranks(ranks)
        lo, hi = bootstrap_ci(ranks, p1_fn)
        out.append(dict(model=model_name, layer=L, n_layers=nL, construction=construction,
                        position=position,
                        base_p1=base["p_at_1"], base_mrr=base["mrr"],
                        tuned_p1=tuned["p_at_1"], tuned_p5=tuned["p_at_5"],
                        tuned_mrr=tuned["mrr"], tuned_p1_lo=lo, tuned_p1_hi=hi,
                        chance_p1=chance, train_loss=loss))
        print(f"  L{L:2d}/{nL}: base P@1={base['p_at_1']:.3f} | "
              f"tuned P@1={tuned['p_at_1']:.3f} [{lo:.3f},{hi:.3f}] "
              f"P@5={tuned['p_at_5']:.3f} MRR={tuned['mrr']:.3f}")

    import pandas as pd
    df = pd.DataFrame(out)
    p = f"results/tuned_{safe}{tag}.csv"
    df.to_csv(p, index=False)
    best = df.loc[df.tuned_p1.idxmax()]
    print(f"\n  BEST tuned: layer {int(best.layer)}/{nL} P@1={best.tuned_p1:.3f} "
          f"(base {best.base_p1:.3f}) -> saved {p}")
    # save best-layer ranks for stats
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--construction", default="emb_mean")
    ap.add_argument("--layers", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--position", default="last")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    main(args.model, args.construction, layers, args.tag, args.position)
