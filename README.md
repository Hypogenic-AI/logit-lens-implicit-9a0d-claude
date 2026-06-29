# Logit Lens with Implicit Tokens

A **logit lens that reads multi-token "implicit vocabulary" items** — words like
`northeastern` = `[n,ort,he,astern]` that have no single row in a model's (un)embedding
matrix and are invisible to the standard logit lens. We build an *Implicit-Token Logit
Lens (ITLL)*: project the residual stream onto a bank of model-derived **implicit rows**
`E_impl`, optionally through a learned per-layer affine translator (tuned-lens style).

## Key findings

- **You can read implicit tokens.** A learned per-layer translator retrieves held-out
  multi-token words from the residual stream at **P@1 ≈ 0.95** (MRR ≈ 0.97), vs. **chance =
  0.0007** and vs. the standard logit lens which scores **0 by construction** (no vocab row).
- **It's a basis problem, not an information problem.** The naïve (identity) lens collapses
  to ≈chance in middle layers (basis drift); a single learned `d×d` map lifts Qwen2.5-1.5B
  from P@1 0.13 → 0.95 at its best layer (and from ~0.005 → ~0.33 mid-stack); McNemar at the
  best layer: 1234 words fixed vs 5 lost, p≈0.
- **Detokenization signature.** The whole word is readable at the **last** sub-token
  (P@1 0.95) but not the first (0.30) — it reads an assembled concept, not surface tokens.
- **Generalizes across families.** Holds on both **Qwen2.5-1.5B** and **GPT-2-large**, and
  matches/beats training-free **Patchscopes** (which collapses on GPT-2).

![main result](figures/fig1_tuned_vs_base.png)

## Reproduce

```bash
uv venv && source .venv/bin/activate          # env already set up in this workspace
# 1. build the implicit-word banks (extracts real words from bundled Wikipedia)
python src/build_bank.py --model qwen2.5-1.5b
python src/build_bank.py --model gpt2-large
# 2. full pipeline per model (retrieval sweep + tuned lens + controls)
CUDA_VISIBLE_DEVICES=0 bash src/run_all.sh qwen2.5-1.5b
CUDA_VISIBLE_DEVICES=0 bash src/run_all.sh gpt2-large
# 3. paired stats + figures
python src/paired_stats.py
python src/make_figures.py
```
Requires a CUDA GPU (~3 GB), seed=42, ~25 min/model. Models download from HuggingFace
(open, ungated). No API keys needed — this is mechanistic interpretability on real weights.

## Files

```
src/
  common.py            model loading, seeding, hidden-state extraction
  build_bank.py        builds train/test/single word banks from Wikipedia
  lens.py              E_impl constructions + retrieval metrics + bootstrap CI
  train_translator.py  the tuned implicit lens (learned affine translator)
  run_retrieval.py     Exp 1/2/3: raw-lens retrieval sweep (all layers/positions/constructions)
  run_controls.py      Exp 4: split-word control + Patchscopes baseline
  paired_stats.py      McNemar paired significance tests
  make_figures.py      figures + results/summary_stats.json
results/   raw outputs (CSV/JSON), banks, summary + paired stats
figures/   fig1 tuned-vs-base · fig2 construction · fig3 position · fig4 summary
REPORT.md  full report   |   planning.md  design & motivation   |   CODE_WALKTHROUGH.md
```

See **[REPORT.md](REPORT.md)** for the full methodology, statistics, and discussion.
