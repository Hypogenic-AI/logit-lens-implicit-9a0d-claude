# Literature Review: Logit Lens with Implicit Tokens

**Research hypothesis.** It is possible to build a *logit lens* that reads **implicit
vocabulary tokens** in LLMs — multi-token lexical items (multi-token words, named
entities, multi-word expressions) that are **not rows of the embedding/unembedding
matrices** but behave like vocabulary entries. The standard logit lens can only surface
items that exist as a single row of the unembedding matrix `W_U`; this review surveys the
tools needed to extend it to implicit items.

---

## 1. Research Area Overview

The **logit lens** (nostalgebraist, 2020) projects a hidden state `h^ℓ` at layer `ℓ`
into vocabulary space via the model's own unembedding: `softmax(W_U · LayerNorm(h^ℓ))`.
It treats every intermediate state as if it were the final state, revealing how the
next-token prediction is built up layer by layer. Two structural limitations motivate
this project:

1. **Single-token ceiling.** `W_U ∈ R^{|V|×d}` has one row per BPE token. The lens can
   only name things that are a single vocabulary token; multi-token words/entities have
   no row and are invisible to a naïve lens.
2. **Basis drift / brittleness.** Hidden states at early/middle layers do not live in
   the same linear space as the final layer, so raw projection is unreliable
   (Belrose et al. 2023; Din et al. 2023).

Two recent papers establish that LLMs nonetheless maintain an **implicit / inner
vocabulary** of multi-token lexical items, assembled in early-to-middle layers:

- **Feucht et al. 2024 (Token Erasure, the reference paper)** — last tokens of
  multi-token words/entities show an "erasure" footprint and the implicit vocabulary can
  be "read out" by scoring sequences.
- **Kaplan et al. 2025 (Inner Lexicon)** — a two-stage detokenization process
  (attention aggregation → FFN word retrieval) reconstructs whole-word representations,
  readable via a logit lens against the **input embedding** matrix or via Patchscopes.

The implication is that the information needed for an implicit-token logit lens **is
present in the residual stream**; the open problem is the *readout mechanism* for items
absent from `W_U`.

---

## 2. Key Papers

### 2.1 The two pillars (deeply read)

#### ★ Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs — Feucht, Atkinson, Wallace, Bau (EMNLP 2024, arXiv:2406.20086) — *user-specified reference*
- **Contribution.** First attempt to probe the *implicit vocabulary* of an autoregressive
  LLM. LLMs map arbitrary token groups → non-compositional lexical items
  (e.g. `[_n, ort, he, astern]` → "northeastern").
- **Method.** Train linear probes `p^ℓ_i : R^d → R^|V|` to predict a nearby token `t+i`
  (offsets `i ∈ {-3,-2,-1,0,1}`) from hidden state `h^ℓ_t` at every layer
  (428k Pile tokens, 16 epochs, lr 0.1). Define an **erasure score** `ψ_{p,q}` =
  normalized drop in probe probability of the correct current/previous token between
  layer 1 and layer **L=9** (rewards last-token "self-erasure" `δ(q,0)`, penalizes drops
  outside the span). **Algorithm 1** scores all n-grams in a document and greedily
  selects non-overlapping high-ψ segments → the implicit vocabulary read-out.
- **Datasets.** CounterFact (subjects), Wikipedia (multi-token words + spaCy entities),
  The Pile (probe train/test). Models: Llama-2-7b (|V|=32k), Llama-3-8b (|V|=128k).
- **Results.** Striking erasure of previous/current-token accuracy specifically at last
  subject tokens (not first/middle). Read-out recovers ~1800 sequences (Llama-2) of which
  **44.9%** are multi-token words/entities on Wikipedia (precision 0.31 MTW / 0.14 MTE,
  recall low ~0.016). L=9 chosen by ablation.
- **Limitations.** No ground-truth implicit vocabulary; low recall; Llama-only; English
  only; relies on trained probes (6–8 h each on A6000).
- **Code/probes.** github.com/sfeucht/footprints; probes on HF `sfeucht/footprints`.

#### ★ From Tokens to Words: On the Inner Lexicon of LLMs — Kaplan, Oren, Reif, Schwartz (ICLR 2025, arXiv:2410.05864)
- **Contribution.** LLMs run an intrinsic **detokenization** process forming whole-word
  representations at the last sub-word token, in early–middle layers; a latent "inner
  lexicon" exists beyond the tokenizer. Enables finetuning-free vocabulary expansion.
- **Method.** (a) Word-vs-nonword k-NN probe on last-token hidden states (89% peak,
  layer 13). (b) For artificially-split single-token words: **logit lens against the
  INPUT embedding matrix `E`** (not `W_U`!) → "rate of retrieval" of the original word.
  (c) For genuine multi-token words (no `E` row): **Patchscopes** prompt
  *"Repeat this word twice: 1) X 2)"*, patching the last-token hidden state. (d) FFN
  output projected via logit lens shows word concept written by FFN *before* it appears
  in the residual; ablating word-carrying FFN updates drops retrieval 85%→18%.
- **Results.** Single-token split words retrieved with >80% peak (layer 15), 93.2% in
  ≥1 layer; multi-token words 64% at layers 5–7 (77.4% in ≥1 layer); **22.6% of
  multi-token words never decode** → inner lexicon is incomplete.
- **Code.** github.com/schwartz-lab-NLP/Tokens2Words (cloned; ships a `ReverseLogitLens`
  that projects hidden states onto `E` with logits/cosine/euclidean metrics).

### 2.2 Logit-lens family & vocabulary-space projection (the toolkit to extend)

| Paper | Key idea for an implicit-token lens |
|---|---|
| **Tuned Lens** (Belrose 2023, 2303.08112) | Learn a per-layer affine *translator* `(A_ℓ,b_ℓ)` correcting basis drift, then reuse frozen `W_U`. Train by KL distillation to final-layer logits; validate causally (CBE). Cheaper & better than learning a per-layer `|V|×d` head. **→ keep a shared (augmented) unembedding, learn a `d×d` translator.** Code: AlignmentResearch/tuned-lens. |
| **Patchscopes** (Ghandeharioun 2024, 2401.06102) | Vocabulary projection is the special case mapping any layer→last layer. Replace the `W_U` multiply with the model's *own generation* on a target prompt (Token Identity: `tok→tok; …; X→?`). Reads multi-token entities and beats logit/tuned lens from layer ~10. **→ the training-free way to verbalize implicit items.** |
| **Geva FFN concepts** (Geva 2022, 2203.14680) | FFN value vectors `v^ℓ_i` projected via `E` promote human-interpretable concepts (55% of WikiLM sub-updates). **→ implicit lexical items can be read from FFN parameters, not just hidden states** (consistent with Inner Lexicon's FFN-retrieval finding). Code: aviclu/ffn-values. |
| **Analyzing Transformers in Embedding Space** (Dar 2022, 2209.02535) | Formalizes logit lens as `×E`; a right-inverse `E'` (with `E E'≈I`) lets you project arbitrary weights into vocab and back. **→ theoretical basis for adding implicit-item rows and projecting back.** Code: guyd1995/embedding-space. |
| **Jump to Conclusions / "mat"** (Din 2023, 2303.09435) | A single learned linear map from layer `ℓ` to a later layer before unembedding lifts Precision@1 by 15–40%. **→ cheap correction to make early-layer implicit items readable.** Code: sashayd/mat. |
| **Backward Lens** (Katz 2024, 2402.12865) | Any direction in `R^d` (even gradients) can be projected through the unembedding. **→ reinforces that vocab projection is a generic readout of directions.** |
| **Towards Unifying Interpretability and Control** (2411.04430) | Casts logit lens, tuned lens, SAEs, probes as one encoder–decoder; lens-based methods give the most reliable interventions. **→ evaluation framework (intervention success).** |

### 2.3 Mechanism: where/how implicit items form

- **Stages of Inference** (Lad 2024, 2406.19384): four universal stages, first =
  **detokenization** (local-attention "subjoiner" heads assemble subwords onto the final
  token). Layer drop/swap preserves 72–95% top-1 → middle layers robust. **→ tells us
  which layers to read (early–middle) for implicit items.**
- **Finding Neurons in a Haystack** (Gurnee 2023, 2305.01610): sparse probing finds
  multi-token features ("social security", "Har"+"vard") built in early MLP layers as
  *superposed* sparse directions, not single neurons. **→ implicit items are
  distributed; a single linear row may be insufficient.** Code: wesg52/sparse-probing-paper.
- **Frame Representation Hypothesis** (2412.07334): model a multi-token word as a
  **frame** = ordered sequence of (linearly independent) unembedding vectors; >99% of
  words are full-rank frames. **→ a principled multi-token generalization of the single
  vector the logit lens assumes.** Code: phvv-me/frame-representation-hypothesis.
- **Dual-Route Model of Induction** (2504.03022, COLM 2025): discovers **concept
  induction heads** that copy whole multi-token lexical units as single semantic units,
  and a **"concept lens"** reading the implicit concept from the final-token state.
  **→ arguably a direct blueprint for the proposed lens.** dualroute.baulab.info.

### 2.4 Logit-lens applications (templates & cautions)

- **Do Llamas Work in English?** (Wendler 2024, 2402.10588) & **Do Multilingual LLMs
  Think in English?** (2502.15603): canonical training-free logit-lens setups reading the
  latent "pivot" language — but both read **single tokens only**, the exact limitation we
  remove. Code: epfl-dlab/llm-latent-language.
- **Semantic Hub Hypothesis** (2411.04986, ICLR 2025): shared cross-lingual/modality
  semantic space; logit lens again restricted to single BPE tokens. Code: ZhaofengWu/semantic-hub.
- **VISIT** (2305.13417), **VLM hallucination/visual-info** (2410.02762, 2410.07149):
  logit lens generalized to attention flow and to vision tokens (which, like implicit
  items, lack vocabulary rows) — useful precedent for non-vocabulary readout.

### 2.5 Surveys
- Mechanistic Interpretability for AI Safety (2404.14082) and A Practical Review (2407.02646)
  contextualize logit lens within probing/SAE/causal-tracing methods.

---

## 3. Common Methodologies

1. **Vocabulary projection of the residual stream** — `softmax(W_U · norm(h^ℓ))`; the
   logit lens and all its refinements.
2. **Learned correction before unembedding** — affine translator (tuned lens) or linear
   map (mat) to counter basis drift.
3. **Input-embedding projection** — project `h^ℓ` onto `E` (input embeddings) to recover
   the *current* word rather than the next (Inner Lexicon).
4. **Patching / Patchscopes** — let the model verbalize a patched hidden state; the only
   method shown to read genuine multi-token items training-free.
5. **Probing** — linear/k-NN/sparse probes over hidden states or neurons to localize and
   score lexical information (Token Erasure, Inner Lexicon, Haystack).
6. **Parameter projection** — project FFN value vectors / attention matrices through `E`
   to read concepts directly from weights.

---

## 4. Standard Baselines

- **Logit lens** (raw `W_U` projection) — the primary baseline to beat.
- **Tuned lens** (learned affine translator) — strong learned baseline.
- **Patchscopes / Token Identity** — strong training-free multi-token readout.
- **Input-embedding logit lens** (Inner Lexicon) — baseline for reading the *current*
  (implicit) word.
- **Linear shortcut "mat"** — cheap learned-map baseline.
- **Erasure-score read-out** (Algorithm 1, Token Erasure) — baseline for *enumerating*
  implicit vocabulary; compare precision/recall vs. multi-token words & spaCy entities.

---

## 5. Evaluation Metrics

- **Rate of retrieval / Precision@1 / Precision@k** — does the lens surface the correct
  (multi-token) word, in a layer or in ≥1 layer.
- **Precision & recall vs. MTW / MTE** — for implicit-vocabulary *enumeration*
  (Token Erasure Table 2).
- **Perplexity / bits-per-byte / KL to final-layer** — lens faithfulness (tuned lens).
- **Surprisal, RougeL / Sentence-BERT** — for generated multi-token descriptions
  (Patchscopes).
- **Causal validation** — ablation / intervention success, CBE correlation (does the
  read direction actually matter to the model).
- **Cosine similarity** of hidden state to candidate (implicit) item embedding.

---

## 6. Datasets in the Literature

| Dataset | Used by | Role |
|---|---|---|
| **CounterFact** (expanded) | Token Erasure | factual subjects with erasure footprint |
| **Wikipedia** (500/1000) | Token Erasure | multi-token words + spaCy entities source |
| **The Pile** (tiny) | Token Erasure, Patchscopes, Tuned Lens | probe train/test, natural text |
| **WikiText-103** | Inner Lexicon | source of split single-/multi-token words |
| **Gutenberg / ARC nonwords** | Inner Lexicon | word-vs-nonword probing |
| **PopQA, Wikidata triplets** | Patchscopes | entity resolution / attributes |
| **OMW (Open Multilingual WordNet)** | Frame Rep. Hypothesis | multi-token word frames |

All of CounterFact-expanded, Wikipedia, and Pile-tiny are **already present** in this
workspace (`datasets/footprints_data/`, mirrored from `code/footprints/data/`).

---

## 7. Gaps and Opportunities

1. **No general implicit-token logit lens.** Existing lenses read single tokens
   (Wendler, Semantic Hub) or fall back to Patchscopes' slow generation for multi-token
   items. A *direct* lens producing a distribution over implicit lexical items is missing.
2. **Representation choice for implicit items.** Should an implicit item be a single
   averaged vector, an *ordered frame* (Frame Hypothesis), or a learned new row? This is
   open and directly testable.
3. **Incompleteness.** ~22.6% of multi-token words never decode (Inner Lexicon); recall
   of erasure read-out is low (Token Erasure). What governs coverage?
4. **Distributed encoding.** Implicit items are superposed (Haystack), so a single linear
   readout may be insufficient — sparse/frame readouts may be required.
5. **Causal grounding.** Most read-outs are correlational; few verify the read direction
   is causally used (tuned-lens CBE, dual-route ablations are exceptions).
6. **Llama-centric.** Both pillars use Llama; generalization to other families is untested.

---

## 8. Recommendations for Our Experiment

**Primary models.** Llama-2-7b and Llama-3-8b (match both pillars; pretrained probes
exist for Token Erasure; |V| contrast 32k vs 128k is informative). Optionally Mistral-7B
(Inner Lexicon uses it).

**Recommended datasets.**
- CounterFact-expanded (subject erasure), Wikipedia-test-500 (MTW + MTE ground truth),
  Pile-tiny (probe train/test) — all bundled.
- Add WikiText-103 for the Inner-Lexicon-style split-word experiments.

**Recommended approach (build the implicit-token lens).**
1. **Construct an implicit-item readout matrix `E_impl`.** For each candidate multi-token
   lexical item, derive a target vector — try (a) mean of its sub-token input embeddings,
   (b) a **frame** of ordered unembedding vectors (Frame Hypothesis), and (c) the
   detokenized last-token hidden state from a clean context (Inner Lexicon). Append these
   as new rows to a generalized unembedding.
2. **Apply a tuned-lens-style translator.** Learn `(A_ℓ, b_ℓ)` (or a single linear "mat"
   map) so early–middle-layer states project cleanly onto `E_impl`; train by KL/contrastive
   distillation. Read out at layers ~1–15 (detokenization/feature-engineering stages).
3. **Score & verify.** Use the erasure score (Algorithm 1) to *propose* implicit items,
   then the lens to *name* them; verify with Patchscopes (Token Identity / "repeat this
   word") and with **causal ablation** (does removing the read direction drop the model's
   use of that item, as in dual-route / Inner-Lexicon FFN ablation).

**Recommended baselines.** raw logit lens, tuned lens, input-embedding logit lens,
Patchscopes Token Identity, and the erasure-score read-out.

**Recommended metrics.** rate-of-retrieval / Precision@1 / @k for naming; precision &
recall vs. MTW & spaCy MTE for enumeration; KL-to-final and ablation-based causal success
for faithfulness.

**Code to reuse.** `code/footprints` (erasure score, Algorithm 1, probes) and
`code/Tokens2Words` (`logit_lens.py` `ReverseLogitLens`/`Reembed`, `word_retriever.py`,
`representation_translator.py` Procrustes alignment, `run_patchscopes.py`). Tuned-lens and
Patchscopes reference implementations are linked in `resources.md`.

**Methodological cautions.** Hidden states drift across layers (correct before
projecting); implicit items are distributed/superposed (prefer frame or sparse readouts);
always include a causal check to avoid probe artifacts; keep evaluation English/Llama-aware.
