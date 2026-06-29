"""Common utilities: seeding, model loading, hidden-state extraction.

Used across all experiments for the Implicit-Token Logit Lens (ITLL) project.
All models are REAL pretrained HuggingFace checkpoints (no simulation).
"""
import os
import random
import numpy as np
import torch

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model registry. d = hidden size, n_layers = number of transformer blocks.
MODELS = {
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
    "gpt2-large": "gpt2-large",
}


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(name: str, dtype=torch.float16):
    """Load a real pretrained causal LM + tokenizer onto GPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf = MODELS.get(name, name)
    tok = AutoTokenizer.from_pretrained(hf)
    model = AutoModelForCausalLM.from_pretrained(
        hf, torch_dtype=dtype, output_hidden_states=True
    ).to(DEVICE)
    model.eval()
    return model, tok


def get_unembed_matrix(model) -> torch.Tensor:
    """W_U : [vocab, d] output (unembedding) rows."""
    W = model.get_output_embeddings().weight.data  # [V, d]
    return W.float()


def get_embed_matrix(model) -> torch.Tensor:
    """E : [vocab, d] input embedding rows."""
    E = model.get_input_embeddings().weight.data  # [V, d]
    return E.float()


def get_final_norm(model):
    """Return the model's final pre-unembedding norm (LayerNorm / RMSNorm)."""
    base = model.base_model
    for attr in ("norm", "ln_f", "final_layer_norm"):
        if hasattr(base, attr):
            return getattr(base, attr)
    raise NotImplementedError(f"final norm not found for {type(base)}")


@torch.no_grad()
def hidden_states_for_ids(model, input_ids):
    """Run the model on a single sequence of token ids, return hidden states.

    Returns tensor [n_layers+1, seq_len, d] (layer 0 = embeddings, ... last = final).
    """
    ids = torch.tensor([input_ids], device=DEVICE)
    out = model(ids, output_hidden_states=True)
    hs = torch.stack(out.hidden_states, dim=0).squeeze(1)  # [L+1, seq, d]
    return hs.float()


def apply_final_norm(model, h: torch.Tensor) -> torch.Tensor:
    """Apply the model's final norm to hidden state(s) h [..., d]."""
    norm = get_final_norm(model)
    with torch.no_grad():
        dtype = next(model.parameters()).dtype
        return norm(h.to(dtype)).float()
