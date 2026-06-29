"""Core Implicit-Token Logit Lens (ITLL).

Builds the implicit-row matrix E_impl (one row per multi-token word, from model
parameters) and evaluates layerwise retrieval: at the last sub-token of a word, does
projecting the hidden state onto E_impl rank the *correct* word first?

Constructions of E_impl (all parameter-derived, static -> a faithful generalization
of the parameter-derived logit lens):
  - emb_mean   : mean of the word's sub-token INPUT embeddings (E)
  - unemb_mean : mean of the word's sub-token OUTPUT/unembedding rows (W_U)
  - emb_first  : input embedding of the first sub-token (ablation)
  - emb_last   : input embedding of the last sub-token (ablation)
"""
import torch
import torch.nn.functional as F
import numpy as np

from common import DEVICE, get_embed_matrix, get_unembed_matrix, apply_final_norm


def build_E_impl(model, bank, method="emb_mean"):
    """Return [N, d] implicit-row matrix for the words in `bank`."""
    E = get_embed_matrix(model).to(DEVICE)      # [V, d]
    Wu = get_unembed_matrix(model).to(DEVICE)   # [V, d]
    rows = []
    for item in bank:
        ids = torch.tensor(item["ids"], device=DEVICE)
        if method == "emb_mean":
            rows.append(E[ids].mean(0))
        elif method == "unemb_mean":
            rows.append(Wu[ids].mean(0))
        elif method == "emb_first":
            rows.append(E[ids[0]])
        elif method == "emb_last":
            rows.append(E[ids[-1]])
        else:
            raise ValueError(method)
    return torch.stack(rows, 0)  # [N, d]


@torch.no_grad()
def extract_word_states(model, tok, bank, position="last", batch_note=""):
    """Run the model on BOS + ' word' for each word; return per-layer hidden states.

    position in {'last','first','middle'} selects which sub-token's hidden state.
    Returns tensor [n_layers+1, N, d].
    """
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    per_word = []
    for item in bank:
        ids = item["ids"]
        full = bos + ids
        inp = torch.tensor([full], device=DEVICE)
        out = model(inp, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, 0).squeeze(1).float()  # [L+1, seq, d]
        # index within the word sub-tokens (offset by BOS)
        off = len(bos)
        n = len(ids)
        if position == "last":
            j = off + n - 1
        elif position == "first":
            j = off
        elif position == "middle":
            j = off + (n - 1) // 2
        else:
            raise ValueError(position)
        per_word.append(hs[:, j, :])  # [L+1, d]
    return torch.stack(per_word, 1)  # [L+1, N, d]


def retrieval_scores(H, E_impl, metric="dot"):
    """H [N,d] queries, E_impl [N,d] database. Returns scores [N,N] (rows=queries)."""
    if metric == "cosine":
        H = F.normalize(H, dim=-1)
        E_impl = F.normalize(E_impl, dim=-1)
    return H @ E_impl.T


def rank_of_true(scores):
    """Given [N,N] scores, return the rank (1-based) of the diagonal entry per row."""
    N = scores.shape[0]
    diag = scores.diag().unsqueeze(1)          # [N,1]
    ranks = (scores > diag).sum(1) + 1          # how many beat the true one, +1
    return ranks.cpu().numpy()


def metrics_from_ranks(ranks):
    ranks = np.asarray(ranks)
    return {
        "p_at_1": float((ranks == 1).mean()),
        "p_at_5": float((ranks <= 5).mean()),
        "p_at_10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "median_rank": float(np.median(ranks)),
        "n": int(len(ranks)),
    }


def bootstrap_ci(ranks, fn, n_boot=10000, seed=42):
    """Bootstrap 95% CI for a metric fn(ranks_subset)->float over words."""
    rng = np.random.default_rng(seed)
    ranks = np.asarray(ranks)
    n = len(ranks)
    vals = [fn(ranks[rng.integers(0, n, n)]) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def p1_fn(r):
    return float((np.asarray(r) == 1).mean())
