# Datasets

Datasets for the **Logit Lens with Implicit Tokens** project. Data files are **not**
committed to git (see `.gitignore`); small sample files live under
`footprints_data/samples/`. Most data ships inside the cloned repo
`code/footprints/data/` and is mirrored here under `footprints_data/` for convenience.

The research goal is to build a logit lens that reads **implicit vocabulary tokens** —
multi-token lexical items (multi-token words, named entities, multi-word expressions)
that are *not* rows of the embedding/unembedding matrices but behave like vocabulary
entries. The datasets below provide (a) text to extract multi-token sequences from and
(b) labeled factual probes whose subject tokens exhibit the "erasure" footprint.

---

## Dataset 1: CounterFact (expanded)

- **Source**: Meng et al. 2022 (ROME), https://rome.baulab.info/ ; expanded version
  shipped in the footprints repo.
- **File**: `footprints_data/counterfact_expanded.csv`
- **Size**: 54,464 rows, ~6.7 MB
- **Format**: CSV
- **Columns**: `prompt`, `subject`, `target_false`, `target_true`, `text`,
  `llama-2-7b_correct`, `llama-2-7b_n_subject`, `llama-3-8b_correct`, `llama-3-8b_n_subject`
- **Task**: factual-recall prompts ("The mother tongue of {} is"). Used to test
  probes / lenses on the **last subject token**, where token-level info is erased.
- **Why relevant**: the canonical dataset where multi-token entity subjects show the
  erasure footprint; `*_correct` / `*_n_subject` columns let you filter to prompts the
  model answers correctly and locate subject-token spans per model.

## Dataset 2: The Pile (tiny subsamples)

- **Source**: Gao et al. 2020, https://pile.eleuther.ai/
- **Files**: `footprints_data/train_tiny_1000.csv` (probe training),
  `val_tiny_500.csv` (hyperparameter validation), `test_tiny_500.csv` (Pile test)
- **Size**: 500–1000 documents each, ~0.6–1.5 MB
- **Format**: CSV with columns `pile`, `doc`, `text`
- **Task**: in-distribution natural text for training/testing token-prediction probes
  and for "reading out" the implicit vocabulary via document segmentation.

## Dataset 3: Wikipedia (500/1000 article splits)

- **Source**: Wikimedia Foundation 2022,
  https://huggingface.co/datasets/legacy-datasets/wikipedia (20220301.en)
- **Files**: `footprints_data/wikipedia_test_500.csv` (used in paper),
  `wikipedia_val_500.csv`, `wikipedia_train_1000.csv` (included for completeness)
- **Size**: 500–1000 articles, ~1.4–2.9 MB
- **Format**: CSV with columns `id`, `url`, `title`, `text`
- **Task**: source of multi-token words and spaCy named entities for evaluating the
  implicit-vocabulary read-out (precision/recall vs. MTW and MTE).

## Misc text samples

- `footprints_data/monk.txt`, `footprints_data/solitude.txt` — single short documents
  used by `segment.py` for qualitative segmentation demos.

---

## How the data is already available

All CSVs above are present in this repo at both:
- `code/footprints/data/` (original, as cloned), and
- `datasets/footprints_data/` (mirror).

No download step is required for these. The script `download.sh` below re-fetches them
from the source repo if the mirror is ever removed.

## Additional dataset needed for the Inner-Lexicon line of experiments

The companion approach (Kaplan et al. 2025, "From Tokens to Words", code in
`code/Tokens2Words`) uses **WikiText-103** and the **Gutenberg / ARC nonword** lists.
WikiText-103 is *not* bundled; download on demand:

```python
from datasets import load_dataset
wikitext = load_dataset("wikitext", "wikitext-103-raw-v1")  # ~500 MB
wikitext.save_to_disk("datasets/wikitext103")
```

The Tokens2Words repo also ships word lists at
`code/Tokens2Words/word_lists/` (English handled via WikiText; Hebrew/Arabic top-5k
lists included) for the vocabulary-expansion experiments.

---

## Loading examples

```python
import pandas as pd
cf   = pd.read_csv("datasets/footprints_data/counterfact_expanded.csv")
wiki = pd.read_csv("datasets/footprints_data/wikipedia_test_500.csv")
pile = pd.read_csv("datasets/footprints_data/test_tiny_500.csv")

# prompts Llama-2-7b answers correctly, with multi-token subjects
cf_correct = cf[(cf["llama-2-7b_correct"] == True) & (cf["llama-2-7b_n_subject"] > 1)]
```

Sample records (first 3 rows of each) are in `footprints_data/samples/`.

## Notes

- These are research datasets in English only (matching the reference papers' scope).
- The probe checkpoints used to score sequences are on HuggingFace `sfeucht/footprints`
  (see `code/README.md`), not in these dataset files.
