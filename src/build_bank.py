"""Build the implicit-word bank from the bundled Wikipedia corpus.

A *genuine implicit item* is a real English word that tokenizes into >=2 tokens for
the target model (so it has NO single row in W_U / E and is invisible to the standard
logit lens). We rank candidate words by corpus frequency (a proxy for the model
"knowing" the word) and split into a train bank (for the learned translator) and a
disjoint test bank (for evaluation).

We also collect *single-token* words for the split-word control (Exp 4a).
"""
import re
import json
import argparse
from collections import Counter
import pandas as pd

from common import load_model

WIKI_FILES = [
    "datasets/footprints_data/wikipedia_train_1000.csv",
    "datasets/footprints_data/wikipedia_val_500.csv",
    "datasets/footprints_data/wikipedia_test_500.csv",
]
WORD_RE = re.compile(r"^[a-z]+$")


def corpus_word_freq(min_len=3, max_len=20):
    """Lowercase alphabetic word frequencies across the bundled Wikipedia corpus."""
    ctr = Counter()
    for f in WIKI_FILES:
        df = pd.read_csv(f)
        for txt in df["text"].dropna():
            for w in re.findall(r"[A-Za-z]+", str(txt)):
                wl = w.lower()
                if WORD_RE.match(wl) and min_len <= len(wl) <= max_len:
                    ctr[wl] += 1
    return ctr


def build(model_name, n_test=1500, n_train=2000, min_freq=5, seed=42):
    model, tok = load_model(model_name)
    ctr = corpus_word_freq()
    # rank by frequency, keep words above threshold
    ranked = [w for w, c in ctr.most_common() if c >= min_freq]
    print(f"[{model_name}] {len(ranked)} candidate words (freq>={min_freq})")

    multi, single = [], []
    for w in ranked:
        # tokenize as it would appear mid-sentence (leading space)
        ids = tok(" " + w, add_special_tokens=False)["input_ids"]
        if len(ids) >= 2:
            multi.append({"word": w, "freq": ctr[w], "ids": ids, "n_tok": len(ids)})
        elif len(ids) == 1:
            single.append({"word": w, "freq": ctr[w], "ids": ids, "n_tok": 1})

    print(f"  multi-token words: {len(multi)}  | single-token words: {len(single)}")
    # token-length distribution of multi-token words
    nt = Counter(m["n_tok"] for m in multi)
    print(f"  multi-token length dist: {dict(sorted(nt.items()))}")

    # most frequent multi-token words first (model most likely "knows" them)
    multi = multi[: n_test + n_train]
    import random
    random.Random(seed).shuffle(multi)
    test_bank = multi[:n_test]
    train_bank = multi[n_test : n_test + n_train]

    # single-token words for control: those that split when we force a char-level split
    single = single[: n_test]

    out = {
        "model": model_name,
        "test_bank": test_bank,
        "train_bank": train_bank,
        "single_bank": single,
        "len_dist": {str(k): v for k, v in sorted(nt.items())},
        "n_candidate_words": len(ranked),
    }
    safe = model_name.replace("/", "_")
    path = f"results/bank_{safe}.json"
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"  saved {path}: test={len(test_bank)} train={len(train_bank)} single={len(single)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--n_test", type=int, default=1500)
    ap.add_argument("--n_train", type=int, default=2000)
    args = ap.parse_args()
    build(args.model, args.n_test, args.n_train)
