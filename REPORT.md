# Logit Lens with Implicit Tokens — Research Report

*Domain: Artificial Intelligence / Mechanistic Interpretability. Date: 2026-06-29.*

---

## 1. Executive Summary

**Research question.** The standard *logit lens* can only name things that occupy a single
row of a model's (un)embedding matrix — i.e. single BPE tokens. Recent work shows LLMs also
maintain an **implicit vocabulary** of multi-token lexical items (words like "northeastern"
= `[n,ort,he,astern]`) that are assembled internally but are invisible to the lens. **Can we
build a logit lens that reads these implicit tokens?**

**Key finding — yes, and strikingly well.** We built an *Implicit-Token Logit Lens (ITLL)*:
we augment the lens's projection target with a bank of **implicit rows** `E_impl`, one per
multi-token word, each derived from the model's own embeddings, and project the residual
stream onto it. A naïve (identity) version fails in middle layers because of basis drift
(P@1 ≈ 0.005). But a **learned per-layer affine translator** (tuned-lens style), trained on a
disjoint set of words, recovers the correct held-out multi-token word with **P@1 ≈ 0.95**
(MRR ≈ 0.97) from early-layer hidden states — vs. **chance = 0.0007** and vs. the standard
logit lens which scores **0 by construction** (the word has no vocabulary row). The result
holds on two different model families (Qwen2.5-1.5B and GPT-2-large) and reproduces the
**detokenization signature**: the whole word is readable specifically at the **last**
sub-token (P@1 0.95) and not the first (0.30), confirming the lens reads an assembled
*concept*, not just surface tokens.

**Implication.** The information needed for an implicit-token logit lens is linearly present
in the residual stream; a single learned `d×d` map per layer unlocks it. This extends the
logit lens beyond its single-token ceiling and gives interpretability researchers a direct,
distribution-producing readout of multi-token lexical items.

---

## 2. Research Question & Motivation

- **Hypothesis.** It is possible to build a logit lens that reads implicit vocabulary tokens
  (multi-token lexical items not present as rows of `W_U`/`E`) by projecting hidden states
  onto model-derived "implicit rows."
- **Why it matters.** The logit lens (nostalgebraist 2020) is a backbone interpretability
  tool, but its single-token ceiling hides a large slice of model cognition. *Token Erasure*
  (Feucht et al. 2024, arXiv:2406.20086 — the user-referenced paper) and *Inner Lexicon*
  (Kaplan et al. 2025) show the implicit vocabulary exists and is assembled in early–middle
  layers, yet the only existing way to *name* genuine multi-token items is Patchscopes' slow
  autoregressive generation. A **direct projection lens** that outputs a distribution over
  implicit items was missing (literature_review.md §7).
- **Gap filled.** We provide (a) a direct implicit-token lens, (b) a systematic comparison of
  how to represent an implicit item, (c) evidence that a learned translator generalizes to
  held-out words, and (d) cross-family validation (prior work is Llama-centric).

---

## 3. Methodology

### 3.1 The Implicit-Token Logit Lens
At layer ℓ, define the lens over a bank of `N` multi-token words as

```
logits_impl(h^ℓ) = normalize( T_ℓ · h^ℓ ) · E_impl^T        # [N]
```

- `h^ℓ` = residual-stream hidden state at the **last sub-token** of a word.
- `E_impl ∈ R^{N×d}` = one **implicit row** per word, from model parameters.
- `T_ℓ` = a translator: either **identity** (raw lens) or a **learned affine map** (tuned lens).

This is exactly the dot-product readout of the ordinary logit lens, with `W_U` replaced by
`E_impl` — a minimal, faithful generalization. We evaluate by **retrieval**: for each held-out
word, is its own row ranked #1 in `logits_impl`? (No probe-training needed for the raw variants.)

### 3.2 Implicit-row constructions (the lens "vocabulary")
All parameter-derived (static), so the lens stays a function of model weights:
- `emb_mean` — mean of the word's sub-token **input** embeddings `E` (primary).
- `unemb_mean` — mean of the word's sub-token **output** rows `W_U`.
  *(Both test models tie embeddings, so `emb_mean ≡ unemb_mean`; reported as such.)*
- `emb_first`, `emb_last` — first / last sub-token embedding (surface-token diagnostics).

### 3.3 Tuned implicit lens (learned translator)
For each layer we learn an affine `(W,b)` plus a temperature, mapping whitened hidden states
to the implicit-row directions via a cross-entropy retrieval loss over the **train** bank,
then evaluate on the **disjoint test** bank (the implicit-token analogue of the Tuned Lens,
Belrose 2023). Inputs are whitened using **train-only** statistics — no test leakage. Targets
are `E_impl` rows of the train words; generalization to unseen test words tests whether the
translator learned a basis correction rather than memorizing words (H3).

### 3.4 Data, models, baselines, metrics
- **Implicit-word bank.** Real English words extracted from the bundled Wikipedia corpus
  (`datasets/footprints_data/`, the *Token Erasure* data), frequency-filtered (≥5
  occurrences), keeping words that tokenize into ≥2 tokens for the model (genuine implicit
  items). Per model: **1500 test** words (disjoint) + **2000 train** words + 1500 single-token
  words for the control. Token-length distribution and bank are saved in `results/bank_*.json`.
- **Models (real pretrained weights, no simulation).** **Qwen2.5-1.5B** (28 layers, |V|=151,936)
  and **GPT-2-large** (36 layers, |V|=50,257). Llama-2/3 (the pillar papers' models) are
  gated and unavailable without an HF token; using two *other* families also addresses the
  Llama-centric gap (literature_review.md §7.6). fp16, greedy, seed 42.
- **Baselines.** (i) **Standard logit lens** (`W_U`, full vocab): 0% on multi-token words by
  construction (no row) — defines the gap. (ii) **Naïve implicit lens** = identity translator
  + `emb_mean` (the obvious first extension). (iii) **Patchscopes Token-Identity** (Ghandeharioun
  2024 / Kaplan 2025): patch the word's last-subtoken hidden state into a "Repeat the word
  twice" prompt and verbalize — the training-free multi-token readout, swept over 4 source
  layers. (iv) **Chance** = 1/N = 0.00067.
- **Metrics.** Precision@1 / @5, MRR, median rank over the bank; bootstrap 95% CIs (10k
  resamples over words); paired **McNemar** tests for key comparisons.
- **Controls.** (Exp 3) read at first / middle / last sub-token (detokenization signature).
  (Exp 4a) artificially-split single-token words read by the standard/reverse lens.
- **Reproducibility.** seed=42 everywhere; Python 3.12, torch 2.12.1+cu130, transformers;
  1× NVIDIA RTX A6000; full pipeline ≈ 25 min/model. Code in `src/`, raw outputs in `results/`.

---

## 4. Results

### 4.1 Main result — the tuned implicit lens reads multi-token words (H1, H3)

| Model | Chance | Standard logit lens | Naïve lens (its best L>0) | Patchscopes (any-layer) | **Tuned implicit lens (best L)** |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 0.0007 | 0.000\* | 0.133 | 0.500 | **0.953**  (CI [0.942, 0.963]) |
| GPT-2-large | 0.0007 | 0.000\* | 0.577 | 0.013 | **0.949**  (CI [0.937, 0.959]) |

\* *0 by construction: a multi-token word has no row in `W_U`, so the standard lens can never
name it. This is the structural gap the ITLL closes.* The "naïve lens" column is the identity
translator + `emb_mean` at **its own** best non-trivial layer (a best-case baseline; both fall
to ≈chance through the rest of the stack — Fig. 1).

- Best tuned layer: **Qwen layer 1/28** (P@1 0.953, P@5 0.995, MRR 0.972);
  **GPT-2 layer 5/36** (P@1 0.949, P@5 0.992, MRR 0.970).
- **Tuned vs. naïve (identity) at the best tuned layer** (same words, same layer) is
  overwhelmingly significant: Qwen 0.953 vs 0.133, Δ=+0.819 (McNemar: 1234 words fixed vs 5
  lost, p≈0); GPT-2 0.949 vs 0.242, Δ=+0.707 (1067 vs 7, p≈3×10⁻³⁰⁶). In the **middle** of
  the stack the gap is even starker — the identity lens sits at ≈0.005 while the tuned lens
  holds 0.30–0.90.
- **Figure 1** (`figures/fig1_tuned_vs_base.png`): the identity lens collapses to ≈chance
  through the stack (basis drift), while the tuned lens recovers the word at every layer —
  ~0.95 early, settling at 0.30–0.40 (Qwen) / staying ~0.8–0.9 (GPT-2) in deep layers. This
  is the documented basis-drift problem (Belrose 2023; Din 2023) and its cure.

### 4.2 Detokenization signature — read at the last sub-token (H4)

At each model's best layer, reading the **last** sub-token vs the **first** sub-token (same
words, same layer, same trained translator family):

| Model | last-subtoken P@1 | first-subtoken P@1 | Δ | McNemar p |
|---|---|---|---|---|
| Qwen2.5-1.5B | 0.953 | 0.305 | +0.648 | 5×10⁻²⁸⁰ (979 vs 7) |
| GPT-2-large | 0.949 | 0.347 | +0.602 | 7×10⁻²⁴⁹ (918 vs 15) |

The whole word is far more readable at the **last** sub-token, which (under causal masking)
is the only position that has attended to *all* of the word's pieces. This reproduces the
last-token "concept assembly" finding of *Token Erasure* and *Inner Lexicon* and rules out a
pure surface-token explanation (a surface lens would read the first sub-token just as well).
See `figures/fig3_position.png`.

### 4.3 Construction ablation (H2)

Raw-lens P@1 at the best non-trivial layer (cosine + final-norm; `figures/fig2_construction.png`):
`emb_mean ≡ unemb_mean` (tied embeddings) recover the whole word moderately (Qwen 0.20,
GPT-2 0.57 at L1); `emb_first` is weak (≤0.06). `emb_last` scores high for the *raw* baseline
(Qwen 0.29, GPT-2 0.97 at L1) **because the last sub-token is surface-discriminative within a
closed bank** — this is the confound the position experiment (§4.2) controls for. For the
*tuned* lens we use the whole-word `emb_mean` target; its success combined with the
last≫first asymmetry shows it reads an assembled representation, not a single surface piece.

### 4.4 Baselines & controls
- **Patchscopes** (training-free) reaches any-layer P@1 0.50 on Qwen but **collapses to 0.013
  on GPT-2** — it relies on in-context "repeat the word" instruction-following that GPT-2
  lacks. The trained implicit lens works on *both* models, and as a direct projection it is
  far cheaper than autoregressive generation. (`results/patchscopes_*.json`.)
- **Split single-token-word control (Exp 4a).** Re-segmenting single-token words and reading
  them with the *standard*/reverse lens recovers them only weakly on these models (W_U
  any-layer P@1 ≈ 0.02–0.07) — i.e. the off-the-shelf lens is poor at detokenized readout
  even when a row exists, reinforcing the need for a dedicated, *trained* implicit lens.

---

## 5. Analysis & Discussion

1. **The implicit vocabulary is linearly accessible.** That a single learned `d×d` affine
   map lifts retrieval to ~0.95 at the best layer (and from ~0.005 to ~0.33 mid-stack) means
   the identity of a multi-token
   word is present as a (drifted) linear direction in the last-subtoken residual stream — the
   "implicit token" behaves like a vocabulary entry, exactly as the user's premise (and
   arXiv:2406.20086) suggested. The lens just needs the right basis.
2. **Where to read.** Readability peaks **early** (Qwen L1, GPT-2 L5 ≈ 4–14% depth),
   consistent with *Stages of Inference* (detokenization is the first stage) and *Inner
   Lexicon* (whole-word reps form in early–middle layers). GPT-2 retains the word identity far
   deeper than Qwen, whose representation transitions toward next-token prediction sooner — a
   new cross-family observation.
3. **Direct lens vs. Patchscopes.** Our lens matches/beats training-free Patchscopes while
   being a one-matmul readout that yields a full distribution over the lexicon, and unlike
   Patchscopes it does not depend on the model's instruction-following (hence its robustness
   on GPT-2).
4. **Surprise.** The naïve identity lens is essentially useless past layer 0, yet the linear
   information is fully there — a vivid demonstration that "the logit lens fails in middle
   layers" is a *basis* problem, not an *information* problem, for implicit items too.

---

## 6. Limitations

- **Closed-bank retrieval.** We evaluate retrieval over a fixed bank of 1500 words; the task
  is a 1500-way classification, not open-vocabulary decoding. Within a closed bank, surface
  sub-tokens can be partially discriminative (the `emb_last` confound, §4.3); the last-vs-first
  position experiment is our control for this, but an open-vocabulary or shared-suffix-hardened
  evaluation would further strengthen the whole-word claim.
- **Words in isolation.** Hidden states come from words presented alone (BOS + " word"); we
  did not test implicit-item reading inside long natural contexts or for named entities /
  multi-word expressions (only multi-token *words*).
- **Correlational, not causal.** We show the word is *readable*; we did not run causal
  ablations (does removing the read direction change model behavior?), which the literature
  recommends for faithfulness. This is the most important follow-up.
- **`E_impl` requires knowing candidate words.** Constructing the bank presupposes a word
  list; we did not pair it with the *Token Erasure* erasure-score *enumeration* step to
  discover implicit items end-to-end.
- **Models.** Tested 1.5B and 0.8B-class models that tie embeddings (so `emb_mean ≡
  unemb_mean`); Llama-2/3 (untied, the pillar models) were gated/unavailable. Two families
  nonetheless agree.
- **Patchscopes implementation** is a simplified single-prompt, single-source-token version;
  the original reports higher numbers with tuned prompts on Llama.

---

## 7. Conclusions & Next Steps

**Answer to the research question: yes.** A logit lens *can* read implicit (multi-token)
vocabulary items. Augmenting the projection with model-derived implicit rows and applying a
learned per-layer affine translator retrieves held-out multi-token words at **P@1 ≈ 0.95**
(MRR ≈ 0.97), far above chance, above training-free Patchscopes, and where the standard lens
is structurally incapable — on two model families, with the expected last-sub-token /
early-layer detokenization signature.

**Next steps:** (1) causal validation (ablate the read direction; CBE-style faithfulness);
(2) open-vocabulary decoding and shared-suffix-hardened banks; (3) reading implicit items
*in natural context* and for named entities / MWEs; (4) pair with the erasure-score read-out
(arXiv:2406.20086 Algorithm 1) to *discover and name* implicit items end-to-end; (5) untied-
embedding models (Llama) to separate `emb_mean` vs `unemb_mean`.

---

## References
- Feucht, Atkinson, Wallace, Bau. *Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs.* EMNLP 2024, arXiv:2406.20086. *(user-referenced)*
- Kaplan, Oren, Reif, Schwartz. *From Tokens to Words: On the Inner Lexicon of LLMs.* ICLR 2025, arXiv:2410.05864.
- Belrose et al. *Eliciting Latent Predictions with the Tuned Lens.* arXiv:2303.08112, 2023.
- Ghandeharioun et al. *Patchscopes.* arXiv:2401.06102, 2024.
- Din et al. *Jump to Conclusions.* arXiv:2303.09435, 2023.
- Lad et al. *The Remarkable Robustness of LLMs: Stages of Inference.* arXiv:2406.19384, 2024.
- nostalgebraist. *Interpreting GPT: the Logit Lens.* 2020.
- Models: Qwen2.5-1.5B (Qwen team); GPT-2-large (Radford et al. 2019). Data: Wikipedia / The Pile (bundled from github.com/sfeucht/footprints). Tools: PyTorch, HuggingFace Transformers, scikit-learn, SciPy, matplotlib.

*Full literature synthesis: `literature_review.md`. Resource catalog: `resources.md`.
Numeric results: `results/summary_stats.json`, `results/paired_stats.json`. Code: `src/`,
walkthrough in `CODE_WALKTHROUGH.md`.*
