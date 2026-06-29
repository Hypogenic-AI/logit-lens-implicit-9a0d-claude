# Cloned Repositories

Two repositories, both directly implementing the implicit-vocabulary / detokenization
ideas at the heart of this project. Together they provide the erasure-score read-out, the
linear probes, an input-embedding logit lens (`ReverseLogitLens`), Patchscopes retrieval,
and Procrustes representation alignment.

---

## Repo 1: footprints  (★ official code for the user-specified reference paper)

- **URL**: https://github.com/sfeucht/footprints
- **Paper**: Token Erasure as a Footprint of Implicit Vocabulary Items (arXiv:2406.20086)
- **Location**: `code/footprints/`
- **Purpose**: Detect the token-"erasure" footprint and "read out" an LLM's implicit
  vocabulary via the erasure score ψ and Algorithm 1.

### Key files (`scripts/`)
- `segment.py` — implements **Algorithm 1**: segment one document into highest-scoring
  non-overlapping token sequences. `python segment.py --document my_doc.txt --model meta-llama/Llama-2-7b-hf`
  (`--output_html` writes a colored visualization). Uses probes at **layer_start=1,
  layer_end=9**, target indices `{0,-1,-2}`.
- `readout.py` — apply segmentation across a whole dataset → aggregated implicit
  vocabulary (replicates Appendix tables). `get_probe(layer, target_idx, hf_name)` loads
  a probe; `get_doc_info`, `partition_doc` are the core scoring/partition routines.
- `train_probe.py` / `training.py` — train linear probes `p^ℓ_i: R^d→R^|V|` predicting a
  token at offset `i` from layer-`ℓ` hidden states. `python train_probe.py --layer 12 --target_idx -2`.
- `test_probe.py` — evaluate a probe on CounterFact / Wikipedia (MTW or spaCy entities) /
  Pile tokens.
- `utils.py` — `acc`, top-k helpers, and the entity-mask n-gram logic
  (`is_entity_ngram`, `ngram_size`, `is_entity_last`).

### Data (`data/`, mirrored to `datasets/footprints_data/`)
CounterFact-expanded, Pile-tiny train/val/test, Wikipedia train/val/test, plus `monk.txt`,
`solitude.txt` demo docs. See `datasets/README.md`.

### Pretrained probes
On HuggingFace **`sfeucht/footprints`**: `llama-2-7b/layer{L}_tgtidx{i}.ckpt` and
`llama-3-8b/...`. Load with the snippet in the repo README (`LinearModel(4096, |V|)`,
|V|=32000 for Llama-2-7b, 128256 for Llama-3-8b). **No GPU needed to download; inference
needs the Llama model + GPU.**

### Requirements / blockers
- `requirements.txt` pins **nnsight==0.2.19, torch==2.3.1, transformers==4.41.2,
  spacy==3.7.5** (Python 3.8.10 in the original). Running the probes/segmentation requires
  a CUDA GPU and **gated Llama weights** (HF access to `meta-llama/Llama-2-7b-hf`).
- Not run here (no GPU / gated weights in this environment); code inspected instead. The
  erasure-score math (Eq. 1–3, `δ`, `ψ`) and Algorithm 1 are fully reproduced in
  `segment.py`/`readout.py` and documented in `literature_review.md §2.1`.

---

## Repo 2: Tokens2Words  (official code for the Inner Lexicon paper)

- **URL**: https://github.com/schwartz-lab-NLP/Tokens2Words
- **Paper**: From Tokens to Words: On the Inner Lexicon of LLMs (arXiv:2410.05864, ICLR 2025)
- **Location**: `code/Tokens2Words/`
- **Purpose**: Analyze detokenization and expand a tokenizer's vocabulary finetuning-free,
  using logit lens (against input embeddings) and Patchscopes.

### Key files (`src/tokens2words/`)
- `utils/logit_lens.py` — **the most directly reusable code for this project.** Defines
  `Unembed`/`LogitLens` (standard, projects through `W_U` + final norm) **and**
  `Reembed`/`ReverseLogitLens` which project a hidden state onto the **input embedding
  matrix `E`** with selectable `distance_metric ∈ {logits, cosine, euclidean}`. This is
  the mechanism for reading the *current/implicit* item rather than the next token.
- `word_retriever.py` — `PatchscopesRetriever` (prompt *"Next is the same word twice:
  1) {word} 2)"*) and logit-lens-based retrievers; the `retrieve_word(hidden_states,
  layer_idx, num_tokens_to_generate)` API.
- `representation_translator.py` + `utils/procrustes/` — **Procrustes / orthogonal
  alignment** between representation spaces (relevant to aligning implicit-item vectors
  with the vocabulary basis).
- `vocab_modifier.py` — add new (multi-token-word) entries to the tokenizer/embeddings
  without retraining; `run_vocab_expansion_eval.py`, `run_new_vocab_success_estimate.py`
  evaluate them. `run_patchscopes.py` runs the Patchscopes analysis.
- `experiments/detokenization/` — `word_retrieval_typos.py`,
  `word_retrieval_seperations.py`, `word_retrieval_multi_tokens.py`,
  `tokens_aggregation.py` reproduce the paper's Sec. 4–5 experiments.
- `word_lists/` — top-5k Hebrew (no nikud) and Arabic word lists; English uses WikiText-103.
- `demos/patchscopes_app.py` — interactive Patchscopes demo.

### Requirements / blockers
- `requirements.txt` is a full jupyter+torch+transformers environment. Running requires a
  GPU and the (gated) Llama/Mistral weights; not executed here. WikiText-103 must be
  downloaded (see `datasets/README.md`).

---

## How these map to the research plan
- **Propose** implicit items → `footprints/segment.py` (erasure score, Algorithm 1).
- **Name** implicit items with a lens → `Tokens2Words/utils/logit_lens.py`
  (`ReverseLogitLens`) extended with a tuned-lens translator (see `resources.md` for the
  tuned-lens repo).
- **Verify** → `Tokens2Words/word_retriever.py` (Patchscopes) + FFN/attention ablations.

See `../literature_review.md` for the full method synthesis and `../resources.md` for the
catalog and additional reference implementations (tuned-lens, patchscopes, ffn-values,
embedding-space, mat, dual-route, frame-representation).
