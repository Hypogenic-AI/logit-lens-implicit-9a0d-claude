# Downloaded Papers

21 papers relevant to **Logit Lens with Implicit Tokens**. The two deeply-read,
most central papers are marked ★ (read in full via the PDF chunker).

## Core: implicit vocabulary & detokenization

1. ★ **Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs**
   — `2406.20086_token_erasure_implicit_vocabulary.pdf`
   - Feucht, Atkinson, Wallace, Bau (Northeastern), EMNLP 2024. arXiv:2406.20086
   - **The user-specified reference paper.** Introduces the *implicit vocabulary*:
     LLMs map arbitrary token groups → lexical items. Last tokens of multi-token
     words/entities show an "erasure" effect (early-layer forgetting of token-level
     info). Proposes an erasure score ψ + Algorithm 1 to "read out" a model's implicit
     vocabulary. Code/data: footprints.baulab.info (cloned in `code/footprints`).

2. ★ **From Tokens to Words: On the Inner Lexicon of LLMs**
   — `2410.05864_from_tokens_to_words_inner_lexicon.pdf`
   - Kaplan, Oren, Reif, Schwartz (HUJI), ICLR 2025. arXiv:2410.05864
   - Detokenization = token aggregation (attention, layers 1–2) + word retrieval (FFN,
     layers 3–5). Uses **logit lens against the INPUT embedding matrix** for split
     single-token words and **Patchscopes** ("Repeat this word twice…") for true
     multi-token words. ~93% single-token / 77% multi-token retrieval in ≥1 layer.
     Application: finetuning-free vocabulary expansion. Code in `code/Tokens2Words`.

3. **The Remarkable Robustness of LLMs: Stages of Inference?**
   — `2406.19384_remarkable_robustness_stages_of_inference.pdf` — arXiv:2406.19384
4. **Finding Neurons in a Haystack: Case Studies with Sparse Probing**
   — `2305.01610_finding_neurons_in_a_haystack.pdf` — arXiv:2305.01610 (detokenization neurons)
5. **Frame Representation Hypothesis: Multi-Token LLM Interpretability**
   — `2412.07334_frame_representation_hypothesis.pdf` — arXiv:2412.07334
6. **The Dual-Route Model of Induction** — `2504.03022_dual_route_model_of_induction.pdf` — arXiv:2504.03022

## Logit lens family & vocabulary-space projection

7. **Eliciting Latent Predictions from Transformers with the Tuned Lens**
   — `2303.08112_tuned_lens.pdf` — Belrose et al. 2023, arXiv:2303.08112
   - The standard learned refinement of the logit lens (affine probe per layer).
8. **Analyzing Transformers in Embedding Space**
   — `2209.02535_analyzing_transformers_in_embedding_space.pdf` — Dar et al. 2022, arXiv:2209.02535
9. **Jump to Conclusions: Short-Cutting Transformers with Linear Transformations**
   — `2303.09435_jump_to_conclusions_shortcutting_transformers.pdf` — Din et al. 2023, arXiv:2303.09435
10. **Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space**
    — `2203.14680_geva_ffn_concepts_vocab_space.pdf` — Geva et al. 2022, arXiv:2203.14680
11. **Backward Lens: Projecting LM Gradients into the Vocabulary Space**
    — `2402.12865_backward_lens_gradients_vocab.pdf` — Katz et al. 2024, arXiv:2402.12865
12. **Patchscopes: A Unifying Framework for Inspecting Hidden Representations of LMs**
    — `2401.06102_patchscopes.pdf` — Ghandeharioun et al. 2024, arXiv:2401.06102
13. **Towards Unifying Interpretability and Control: Evaluation via Intervention**
    — `2411.04430_unifying_interpretability_control_intervention.pdf` — arXiv:2411.04430
    - Unifies SAEs, logit lens, tuned lens, probing into an encoder-decoder framework.

## Latent language / shared semantic space (logit-lens applications)

14. **Do Llamas Work in English? On the Latent Language of Multilingual Transformers**
    — `2402.10588_do_llamas_work_in_english_latent_language.pdf` — Wendler et al. 2024, arXiv:2402.10588
15. **Do Multilingual LLMs Think In English?**
    — `2502.15603_do_multilingual_llms_think_in_english.pdf` — arXiv:2502.15603
16. **The Semantic Hub Hypothesis: LMs Share Semantic Representations Across Languages and Modalities**
    — `2411.04986_semantic_hub_hypothesis.pdf` — arXiv:2411.04986

## Vision-language logit lens (generalization of the technique)

17. **Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations**
    — `2410.02762_interpreting_editing_vlm_hallucination.pdf` — arXiv:2410.02762
18. **Towards Interpreting Visual Information Processing in Vision-Language Models**
    — `2410.07149_interpreting_visual_info_processing_vlm.pdf` — arXiv:2410.07149
19. **VISIT: Visualizing and Interpreting the Semantic Information Flow of Transformers**
    — `2305.13417_visit_semantic_info_flow.pdf` — Katz & Belinkov 2023, arXiv:2305.13417

## Surveys

20. **Mechanistic Interpretability for AI Safety — A Review**
    — `2404.14082_mech_interp_for_ai_safety_review.pdf` — arXiv:2404.14082
21. **A Practical Review of Mechanistic Interpretability for Transformer-Based LMs**
    — `2407.02646_practical_review_mech_interp.pdf` — arXiv:2407.02646

---

`pages/` contains PDF chunks produced by the chunker for the deeply-read papers (#1, #2).
Structured per-paper notes are synthesized in `../literature_review.md`.
