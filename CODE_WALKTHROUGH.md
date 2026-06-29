# Code Walkthrough

All code is in `src/`. Plain PyTorch + HuggingFace Transformers on real model weights.
Data flow: **Wikipedia text → word bank → hidden states → E_impl projection → retrieval
metrics**.

## Modules

### `common.py`
Model registry, `set_seed(42)`, `load_model(name)` (fp16, `output_hidden_states=True`),
and accessors `get_embed_matrix` (`E`), `get_unembed_matrix` (`W_U`), `get_final_norm`,
`apply_final_norm`, and `hidden_states_for_ids`. Works across Llama/Qwen and GPT-2.

### `build_bank.py`
`corpus_word_freq()` counts lowercase alphabetic words across the three bundled Wikipedia
CSVs. `build(model)` keeps words with freq ≥ 5, tokenizes `" "+word`, and splits them into:
- **multi-token** words (≥2 tokens) → genuine implicit items, shuffled into `test_bank`
  (1500) and disjoint `train_bank` (2000);
- **single-token** words → `single_bank` (1500) for the split-word control.
Saved to `results/bank_<model>.json` with each word's `ids`, `freq`, `n_tok`.

### `lens.py` — the core lens
- `build_E_impl(model, bank, method)` → `[N,d]` implicit rows. Methods: `emb_mean`,
  `unemb_mean`, `emb_first`, `emb_last`.
- `extract_word_states(model, tok, bank, position)` runs `BOS + " word"` through the model
  and returns per-layer hidden states `[n_layers+1, N, d]` at the chosen sub-token
  (`last`/`first`/`middle`).
- `retrieval_scores(H, E_impl, metric)` → `[N,N]` (dot or cosine). `rank_of_true` gives the
  1-based rank of each word's own row; `metrics_from_ranks` → P@1/P@5/P@10/MRR/median.
- `bootstrap_ci` → 95% CI over words (10k resamples).

**Why retrieval?** Ground truth is exact (we know which word produced each state), no probe
training is needed for the raw lens, and it directly answers "does the lens name the word?".

### `train_translator.py` — the tuned implicit lens
`train_layer(Xtr, Etr, Xte, Ete, d)` learns affine `(W,b)` + temperature so that whitened
train-word hidden states, after the map, retrieve their `E_impl` rows (cross-entropy over
the train bank), then returns **test-word** ranks. Inputs are whitened with **train-only**
mean/std (no leakage). `main(model, position)` runs it for every layer, logging base
(identity) vs tuned P@1 with CIs → `results/tuned_<model>_<pos>.csv`.

### `run_retrieval.py`
Exp 1/2/3: sweeps every (construction × norm∈{none,final} × metric∈{dot,cosine} × layer ×
position) for the raw lens, writes `results/retrieval_<model>.csv`, prints the best config
with a bootstrap CI.

### `run_controls.py`
- `split_word_control`: renders single-token words as a 2-piece sub-word split and checks
  whether the **standard** lens (`W_U`) / reverse lens (`E`) recovers the original token.
- `patchscopes`: patches a word's last-subtoken hidden state (swept over 4 source layers)
  into a "Repeat the word twice" prompt via a forward hook and checks if the model verbalizes
  the word. `get_decoder_layers` handles Llama/Qwen (`model.model.layers`) vs GPT-2
  (`transformer.h`).

### `paired_stats.py`
At each model's best tuned layer, recomputes per-word correctness and runs **McNemar**
(exact binomial on discordant pairs) for tuned-vs-base and last-vs-first → `results/paired_stats.json`.

### `make_figures.py`
Reads all result files → `figures/fig1..4.png` and `results/summary_stats.json`.

## Run order & timing
`build_bank.py` (each, ~1 min) → `run_all.sh <model>` (retrieval + 3× tuned + controls,
~25 min on one RTX A6000) → `paired_stats.py` (~3 min) → `make_figures.py` (seconds).
Set `CUDA_VISIBLE_DEVICES` to pick a GPU. All stochastic steps use seed 42.

## Gotchas
- **Tied embeddings:** Qwen2.5 and GPT-2 tie `E` and `W_U`, so `emb_mean ≡ unemb_mean`.
- **Layer 0 is trivial** for embedding-based constructions (the hidden state *is* the token
  embedding); figures/analysis exclude layer 0 when reporting "non-trivial" bests.
- **Patchscopes hook** patches only on the prefill pass (`o.shape[1] > patch_pos`) so cached
  decoding steps are untouched.
