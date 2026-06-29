# Resources Catalog — Logit Lens with Implicit Tokens

## Summary
Resources gathered to investigate the hypothesis that a **logit lens** can be built to
read **implicit vocabulary tokens** (multi-token lexical items not present as rows of the
embedding/unembedding matrices). 21 papers, 3 datasets (7 CSV splits, all bundled), and
2 official code repositories (plus 7 additional reference implementations linked below).

---

## Papers
Total downloaded: **21** (all in `papers/`, validated, all relevance-3 from paper-finder
or directly-cited foundations). Two read in full (★). See `papers/README.md`.

| Title | Authors | Year | File | Key Info |
|---|---|---|---|---|
| ★ Token Erasure (implicit vocabulary) | Feucht, Atkinson, Wallace, Bau | 2024 | `2406.20086_*` | **Reference paper**; erasure score ψ, Algorithm 1 read-out |
| ★ From Tokens to Words (Inner Lexicon) | Kaplan, Oren, Reif, Schwartz | 2025 | `2410.05864_*` | detokenization; input-embedding logit lens + Patchscopes |
| Tuned Lens | Belrose et al. | 2023 | `2303.08112_*` | learned affine translator over logit lens |
| Patchscopes | Ghandeharioun et al. | 2024 | `2401.06102_*` | verbalize hidden states via the model itself |
| Geva FFN concepts in vocab space | Geva et al. | 2022 | `2203.14680_*` | FFN value vectors → concepts via E |
| Analyzing Transformers in Embedding Space | Dar et al. | 2022 | `2209.02535_*` | logit-lens theory, right-inverse E' |
| Jump to Conclusions (mat) | Din et al. | 2023 | `2303.09435_*` | linear shortcut before unembedding |
| Backward Lens | Katz et al. | 2024 | `2402.12865_*` | gradients projected to vocab space |
| Unifying Interpretability & Control | Bhalla et al. | 2024 | `2411.04430_*` | lenses/SAEs/probes as encoder-decoder |
| Stages of Inference | Lad et al. | 2024 | `2406.19384_*` | detokenization stage; layer robustness |
| Finding Neurons in a Haystack | Gurnee et al. | 2023 | `2305.01610_*` | sparse probing; multi-token features |
| Frame Representation Hypothesis | Valois et al. | 2024 | `2412.07334_*` | multi-token word = ordered vector frame |
| Dual-Route Model of Induction | Feucht et al. | 2025 | `2504.03022_*` | concept induction heads; "concept lens" |
| Do Llamas Work in English? | Wendler et al. | 2024 | `2402.10588_*` | logit-lens latent language (single-token) |
| Do Multilingual LLMs Think in English? | — | 2025 | `2502.15603_*` | logit-lens latent language |
| Semantic Hub Hypothesis | Wu et al. | 2024 | `2411.04986_*` | shared semantic space (single-token lens) |
| VISIT | Katz & Belinkov | 2023 | `2305.13417_*` | visualize semantic info flow |
| Interpreting/Editing VLM reps | Jiang et al. | 2024 | `2410.02762_*` | logit lens on vision tokens |
| Interpreting Visual Info in VLMs | Neo et al. | 2024 | `2410.07149_*` | logit lens on vision tokens |
| Mech Interp for AI Safety (review) | Bereska & Gavves | 2024 | `2404.14082_*` | survey |
| Practical Review of Mech Interp | Rai et al. | 2024 | `2407.02646_*` | survey |

Structured machine-extracted notes (12 papers) are in
`paper_search_results/workflow_notes.json`; search results in
`paper_search_results/all_papers.json` and `all_papers2.json`.

## Datasets
Total: **3 datasets / 7 CSV splits**, all bundled in `datasets/footprints_data/` (mirror
of `code/footprints/data/`). Not committed to git (`datasets/.gitignore`); samples in
`datasets/footprints_data/samples/`. See `datasets/README.md`.

| Name | Source | Size | Task | Location | Notes |
|---|---|---|---|---|---|
| CounterFact (expanded) | ROME/Meng 2022 | 54,464 rows | factual recall / subject erasure | `datasets/footprints_data/counterfact_expanded.csv` | per-model correctness + subject length cols |
| Pile (tiny) | EleutherAI | 500–1000 docs ×3 | probe train/val/test | `*/train_tiny_1000.csv`, `val_tiny_500.csv`, `test_tiny_500.csv` | natural text |
| Wikipedia | Wikimedia 2022 | 500–1000 articles ×3 | MTW + spaCy MTE source | `*/wikipedia_{test_500,val_500,train_1000}.csv` | test split used in paper |
| WikiText-103 | Salesforce/HF | ~500 MB | split-word detokenization | *download on demand* | needed for Inner-Lexicon experiments |

## Code Repositories
Total cloned: **2** (in `code/`). See `code/README.md`.

| Name | URL | Purpose | Location |
|---|---|---|---|
| footprints | github.com/sfeucht/footprints | erasure score, Algorithm 1, linear probes (★ reference paper) | `code/footprints/` |
| Tokens2Words | github.com/schwartz-lab-NLP/Tokens2Words | input-embedding logit lens, Patchscopes, vocab expansion, Procrustes | `code/Tokens2Words/` |

### Additional reference implementations (not cloned — links for the experiment runner)
- Tuned Lens — github.com/AlignmentResearch/tuned-lens
- Patchscopes — pair-code.github.io/interpretability/patchscopes
- Geva FFN values — github.com/aviclu/ffn-values
- Embedding-space analysis — github.com/guyd1995/embedding-space
- Linear shortcut "mat" — github.com/sashayd/mat
- Sparse probing — github.com/wesg52/sparse-probing-paper
- Frame Representation Hypothesis — github.com/phvv-me/frame-representation-hypothesis
- Dual-Route / concept lens — dualroute.baulab.info
- Latent language — github.com/epfl-dlab/llm-latent-language
- Semantic hub — github.com/ZhaofengWu/semantic-hub
- Pretrained erasure probes — huggingface.co/sfeucht/footprints

---

## Resource Gathering Notes

### Search strategy
1. Downloaded the user-specified reference (arXiv:2406.20086) first and read it in full.
2. Ran the paper-finder service (`--mode diligent`) twice: once on "logit lens
   interpretability vocabulary tokens", once on "implicit vocabulary detokenization
   multi-token words" — the second surfaced the critical companion paper (Inner Lexicon)
   and the multi-token-interpretability cluster.
3. Resolved arXiv IDs (S2 API + arxiv API title search) and downloaded all relevance-3
   papers plus directly-cited foundations (Geva FFN, embedding-space, mat, Haystack).
4. Cloned the two official code repos; extracted structured notes from 12 papers in
   parallel via a workflow.

### Selection criteria
Relevance-3 from paper-finder, plus foundational logit-lens / vocabulary-projection and
detokenization papers cited by the two pillars. Prioritized work that (a) reads hidden
states into vocabulary space, (b) addresses multi-token / implicit items, or (c) provides
reusable code.

### Challenges encountered
- paper-finder needed `httpx`; one streamed result file was truncated (recovered 16
  complete records by incremental JSON parsing; second search recovered 130).
- Semantic Scholar API rate-limited ID resolution; fell back to the arXiv API and known
  IDs (all downloads title-verified against the arXiv abstract page).
- No GPU / gated Llama weights in this environment, so the repos were inspected, not run.

### Gaps and workarounds
- WikiText-103 not bundled → documented `load_dataset("wikitext","wikitext-103-raw-v1")`.
- Ground-truth implicit vocabulary does not exist → evaluate via MTW/MTE proxies +
  causal ablation (per the literature).

---

## Recommendations for Experiment Design
1. **Primary models**: Llama-2-7b & Llama-3-8b (pretrained erasure probes available;
   |V| contrast). Optionally Mistral-7B.
2. **Primary datasets**: CounterFact-expanded, Wikipedia-test-500 (MTW/MTE ground truth),
   Pile-tiny; add WikiText-103.
3. **Baselines**: raw logit lens, tuned lens, input-embedding logit lens, Patchscopes
   Token Identity, erasure-score read-out.
4. **Metrics**: rate-of-retrieval / P@1 / P@k (naming); precision & recall vs MTW & MTE
   (enumeration); KL-to-final + ablation success (faithfulness).
5. **Code to reuse**: `footprints` (proposal/scoring) + `Tokens2Words/logit_lens.py`
   (`ReverseLogitLens`) extended with a tuned-lens translator; verify with Patchscopes.

Full method synthesis and the step-by-step proposed approach are in `literature_review.md`
(§8).

---

## Experiment Outcome (research run, 2026-06-29)

The hypothesis was **confirmed**. We built an *Implicit-Token Logit Lens*: project the
residual stream onto a bank of model-derived implicit rows `E_impl` (one per multi-token
word), through a learned per-layer affine translator. On **Qwen2.5-1.5B** and **GPT-2-large**
it retrieves held-out multi-token words at **P@1 ≈ 0.95** (chance 0.0007; standard logit lens
0 by construction; training-free Patchscopes 0.50/0.013). The implicit word is most readable
at the **last** sub-token in **early** layers (detokenization signature). See `REPORT.md`,
`figures/`, `results/summary_stats.json`, `results/paired_stats.json`. Code in `src/`.
Note: Llama-2/3 were gated (no HF token), so we used Qwen2.5 + GPT-2 — which also broadens
beyond the Llama-centric prior work.
