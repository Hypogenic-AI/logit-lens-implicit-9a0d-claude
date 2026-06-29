# Planning: Logit Lens with Implicit Tokens

## Motivation & Novelty Assessment

### Why This Research Matters
The **logit lens** (nostalgebraist 2020) is one of the most widely used interpretability
tools: it projects intermediate hidden states through the unembedding `W_U` to read what a
model is "thinking" at each layer. But it has a hard structural ceiling — it can only name
things that occupy a *single row* of `W_U`, i.e. single BPE tokens. Recent work
(Feucht et al. 2024 *Token Erasure*, arXiv:2406.20086; Kaplan et al. 2025 *Inner Lexicon*)
shows LLMs maintain an **implicit vocabulary** of multi-token lexical items (words like
"northeastern" = `[n,ort,he,astern]`, named entities, multi-word expressions) that are
assembled in early–middle layers and behave like vocabulary entries — yet are invisible to
the standard lens. If we could read these implicit items directly, the logit lens would
recover a large slice of model cognition it currently cannot see.

### Gap in Existing Work
From `literature_review.md` §7: **no general implicit-token logit lens exists.** Prior lenses
read single tokens only (Wendler 2024; Semantic Hub). The one method that reads genuine
multi-token items — Patchscopes (Ghandeharioun 2024) — does so via slow autoregressive
*generation*, not a direct projection, and gives no distribution over a lexicon. *Inner
Lexicon* reads split single-token words via a reverse lens onto the **input embeddings** `E`
(which only works because a row exists), and falls back to Patchscopes for true multi-token
words. The open questions: (1) can a *direct* projection lens name multi-token items, and
(2) what vector should represent an implicit item (mean embedding? unembedding? a learned
"concept" vector?).

### Our Novel Contribution
We build and evaluate an **Implicit-Token Logit Lens (ITLL)**: we augment the lens's
projection target with a bank of *implicit rows* `E_impl`, one per multi-token lexical item,
each derived from the model's own parameters. The lens then reads a distribution over
implicit items by the same dot-product operation the ordinary logit lens uses. We
systematically compare **four parameter-free constructions** of `E_impl` and a **learned
"tuned" translator** (tuned-lens-style affine map), evaluate retrieval across all layers,
and validate against the detokenization signature (last-subtoken concept assembly) from the
two pillar papers. This directly answers the user's question: *"Can we make a logit lens that
uses these implicit tokens?"*

### Experiment Justification
- **Exp 1 — Multi-token word retrieval (core).** Build `E_impl` for a held-out bank of
  genuine multi-token words; at the last sub-token of each word, project the hidden state and
  measure whether the correct word is retrieved (P@1, P@5, MRR) per layer. *Tests H1: implicit
  items are readable by a direct lens.* The standard logit lens is incapable here (no `W_U`
  row), giving a 0%-by-construction baseline that defines the gap we close.
- **Exp 2 — Construction ablation.** Compare `E_impl` built from mean input-embeddings,
  mean unembeddings, first/last sub-token embedding, and a learned translator. *Tests H2:
  which representation of an implicit token works, and H3: does a learned affine map help.*
- **Exp 3 — Detokenization / position signature.** Read the lens at first / middle / last
  sub-token positions and across layers. *Internal-validity check:* the implicit word should
  be readable specifically at the **last** sub-token in **middle** layers, reproducing the
  erasure/detokenization finding of the pillar papers (and ruling out a trivial bag-of-
  subtokens explanation).
- **Exp 4 — Split single-token control + cross-model generalization.** (a) Split words that
  *are* single tokens and confirm the reverse lens onto `E` retrieves them (anchors pipeline
  correctness to prior work; standard lens *can* do this because a row exists). (b) Repeat the
  core experiment on a second model family (GPT-2-large) to address the Llama/Qwen-centric
  gap (#6).

## Research Question
Can a logit lens be extended to read **implicit vocabulary tokens** — multi-token lexical
items absent from `W_U`/`E` — by augmenting the projection with model-derived "implicit
rows," and what construction of those rows yields the most faithful readout?

## Hypothesis Decomposition
- **H1 (readability):** A direct projection lens with implicit rows retrieves the correct
  multi-token word far above chance (chance = 1/|bank|), where the standard logit lens scores 0.
- **H2 (representation):** Construction of the implicit row matters; some
  parameter-derived vectors (e.g. mean input-embedding) substantially beat others.
- **H3 (learned correction):** A learned per-layer affine translator (tuned-lens style),
  trained on a disjoint word set, improves retrieval on **held-out** words and generalizes.
- **H4 (mechanism):** Retrieval peaks at the **last** sub-token in **middle** layers,
  consistent with detokenization (Inner Lexicon, Stages of Inference, Token Erasure).

Independent variables: `E_impl` construction, lens layer, sub-token position, translator
(on/off), model. Dependent variables: P@1, P@5, MRR over the implicit-word bank.

## Proposed Methodology

### Approach
Define the implicit-token lens at layer ℓ as `logits_impl = norm(T_ℓ h^ℓ) · E_impl^T`, where
`E_impl ∈ R^{N×d}` holds one row per implicit (multi-token) word and `T_ℓ` is either identity
(raw lens) or a learned affine translator. This is the exact dot-product readout of the
ordinary logit lens, with `W_U` replaced/augmented by `E_impl` — a minimal, faithful
generalization. We evaluate by **retrieval** over the bank (clean ground truth, no probe
training needed for the parameter-free variants).

### Experimental Steps
1. **Build the implicit-word bank.** Extract candidate words from the bundled Wikipedia
   corpus (+ a frequency-filtered English wordlist). Keep words that tokenize into ≥2 tokens
   for the chosen model (these are *genuine implicit items*, no `W_U` row). Hold out a test
   bank (e.g. 1500 words) and a disjoint train bank (for the translator).
2. **Construct `E_impl` variants** (parameter-derived, static):
   `emb_mean`, `unemb_mean`, `emb_first`, `emb_last`. Each row = a function of the word's
   sub-token vectors.
3. **Extract hidden states.** For each word, run the model on the word in a light context
   (BOS + leading space + word), capture `h^ℓ` at every layer at the last sub-token (and at
   first/middle for Exp 3).
4. **Score retrieval.** For each layer × construction, compute `argmax`/rank of the true word
   in `norm(h^ℓ)·E_impl^T`. Report P@1, P@5, MRR. Sweep distance metric (dot / cosine).
5. **Learned translator (Exp 2/3).** Train `T_ℓ` (d×d affine) on the train bank with a
   contrastive/cross-entropy retrieval loss to map `h^ℓ → E_impl[word]`; evaluate on the held-
   out test bank.
6. **Position & layer signature (Exp 3).** Repeat at first/middle/last sub-token.
7. **Controls (Exp 4).** Split-single-token-word retrieval onto `E`; rerun core on GPT-2-large.

### Baselines
- **Standard logit lens** (`W_U`): cannot name multi-token words → 0% P@1 by construction
  (reported as the gap). For split single-token words it *can* (Exp 4 anchor).
- **Naive implicit lens** = identity translator + `emb_mean`/`unemb_mean` (the obvious
  first extension; this is itself a contribution baseline).
- **Patchscopes Token-Identity** (training-free generation readout) on a sample, as an
  upper-reference for multi-token naming (uses the same local model's generation).
- **Chance** = 1/|bank|.

### Evaluation Metrics
- **Precision@1 / @5** and **MRR** over the implicit-word bank (rank of the true word) —
  primary, matches "rate of retrieval" in the literature.
- **Best-layer** and **any-layer** retrieval (retrieved in ≥1 layer), per Inner Lexicon.
- 95% CIs via bootstrap over words; paired tests across constructions/layers.

### Statistical Analysis Plan
- Bootstrap 95% CIs (10k resamples over words) for every P@1/MRR point estimate.
- Paired comparisons across constructions / layers via **McNemar's test** (paired binary
  retrieval outcomes on the same words) and bootstrap difference CIs; report effect sizes
  (accuracy deltas). Significance α=0.05, Holm correction across the construction family.

## Expected Outcomes
- H1 supported if best construction ≫ chance and ≫ 0 (standard lens). Expect mid-layer P@1
  well above chance (Inner Lexicon reports ~64% any-layer for multi-token words via Patchscopes;
  a direct lens may be lower but should clearly beat chance/standard lens).
- H4 supported if retrieval peaks at last sub-token, middle layers.

## Timeline and Milestones
1. Env + model load + data build (Phase 2) — ~20 min.
2. Lens implementation + bank construction (Phase 3) — ~40 min.
3. Run Exp 1–4 (Phase 4) — ~60 min.
4. Analysis + figures (Phase 5) — ~30 min.
5. REPORT.md + README.md (Phase 6) — ~25 min.
20–30% buffer for debugging.

## Potential Challenges
- **Gated weights.** Llama is gated and no HF token is set → use open **Qwen2.5-1.5B**
  (primary) and **GPT-2-large** (secondary). Both are real pretrained models (not simulated)
  and exhibit detokenization; this also broadens beyond the Llama-centric prior work.
- **Circularity.** Parameter-free `E_impl` and the learned translator (train/test word split)
  avoid using test-word activations to build the readout target.
- **Big vocab → fewer multi-token common words.** Mitigate by drawing from a large wordlist
  and using rarer/longer words; report bank size and token-length distribution.
- **Distance metric / norm choice** confounds — sweep dot vs cosine, with/without final norm.

## Success Criteria
- A working ITLL that retrieves held-out multi-token words at P@1 ≫ chance with tight CIs,
  a clear winner among constructions, evidence the learned translator generalizes, and the
  last-subtoken/middle-layer signature — all documented in REPORT.md with figures and stats.
