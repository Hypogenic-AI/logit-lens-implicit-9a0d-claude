#!/bin/bash
set -e
MODEL=$1
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
echo "=== [$MODEL] retrieval sweep (all layers/positions/constructions) ==="
$PY src/run_retrieval.py --model $MODEL --n_words 1500 --positions last,first,middle
echo "=== [$MODEL] tuned implicit lens: last position (all layers) ==="
$PY src/train_translator.py --model $MODEL --position last --tag _last
echo "=== [$MODEL] tuned implicit lens: first position ==="
$PY src/train_translator.py --model $MODEL --position first --tag _first
echo "=== [$MODEL] tuned implicit lens: middle position ==="
$PY src/train_translator.py --model $MODEL --position middle --tag _middle
echo "=== [$MODEL] controls: split-word + patchscopes ==="
$PY src/run_controls.py --model $MODEL --which split,patchscopes --n_split 600 --n_pscope 300
echo "=== [$MODEL] DONE ==="
