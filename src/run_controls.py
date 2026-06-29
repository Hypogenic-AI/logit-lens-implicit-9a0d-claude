"""Controls & baselines.

(4a) Split single-token-word control: take words that ARE a single vocab token, render
     them as a sequence of per-character tokens, and check whether the STANDARD logit
     lens (onto W_U) / reverse lens (onto E) recovers the original single token at the
     last position. Because a row EXISTS, the standard lens can do this -> anchors the
     pipeline to prior work (Inner Lexicon) and contrasts with genuine multi-token words
     (no row -> standard lens scores 0 by construction).

(pscope) Patchscopes Token-Identity baseline: patch the word's last-subtoken hidden
     state into a "repeat the word" target prompt and let the model VERBALIZE it
     (training-free multi-token readout, Ghandeharioun 2024 / Kaplan 2025).
"""
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from common import load_model, set_seed, get_unembed_matrix, get_embed_matrix, apply_final_norm, DEVICE


def get_decoder_layers(model):
    """Return the list of transformer blocks across architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers           # Llama/Qwen/Mistral
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h           # GPT-2
    raise NotImplementedError(type(model))


# ---------------- 4a: split single-token-word control ----------------
def char_split_ids(tok, word):
    """Render a single-token word as an ALTERNATIVE multi-token segmentation.

    Split the surface string into two subword pieces at the midpoint and re-tokenize,
    yielding a >=2-token rendering of the same string (closer to how a genuine
    multi-token word looks than per-character splitting).
    """
    if len(word) < 2:
        return tok(" " + word, add_special_tokens=False)["input_ids"]
    k = len(word) // 2
    ids = tok(" " + word[:k], add_special_tokens=False)["input_ids"]
    ids += tok(word[k:], add_special_tokens=False)["input_ids"]
    return ids


@torch.no_grad()
def split_word_control(model_name, n=600):
    set_seed(42)
    safe = model_name.replace("/", "_")
    bank = json.load(open(f"results/bank_{safe}.json"))["single_bank"][:n]
    model, tok = load_model(model_name)
    Wu = get_unembed_matrix(model).to(DEVICE)
    E = get_embed_matrix(model).to(DEVICE)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    nL = model.config.num_hidden_layers

    # best-layer accuracy: for each word find rank of the true single token in any layer
    wu_anylayer, e_anylayer = [], []
    per_layer_wu = np.zeros(nL + 1)
    per_layer_e = np.zeros(nL + 1)
    used = 0
    for item in bank:
        word, tid = item["word"], item["ids"][0]
        cids = char_split_ids(tok, word)
        if len(cids) < 2:
            continue
        used += 1
        inp = torch.tensor([bos + cids], device=DEVICE)
        out = model(inp, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, 0).squeeze(1).float()  # [L+1, seq, d]
        hlast = hs[:, -1, :]  # [L+1, d]
        hn = torch.stack([apply_final_norm(model, hlast[l]) for l in range(nL + 1)], 0)
        # standard logit lens onto W_U (full vocab)
        wu_logits = hn @ Wu.T                       # [L+1, V]
        e_logits = F.normalize(hlast, dim=-1) @ F.normalize(E, dim=-1).T
        wu_top = (wu_logits.argmax(-1) == tid).cpu().numpy()
        e_top = (e_logits.argmax(-1) == tid).cpu().numpy()
        per_layer_wu += wu_top
        per_layer_e += e_top
        wu_anylayer.append(wu_top.any())
        e_anylayer.append(e_top.any())

    per_layer_wu /= used
    per_layer_e /= used
    res = {
        "model": model_name, "n_used": used,
        "vocab_size": int(Wu.shape[0]), "chance": 1.0 / int(Wu.shape[0]),
        "wu_anylayer_p1": float(np.mean(wu_anylayer)),
        "e_anylayer_p1": float(np.mean(e_anylayer)),
        "wu_best_layer_p1": float(per_layer_wu.max()),
        "wu_best_layer": int(per_layer_wu.argmax()),
        "e_best_layer_p1": float(per_layer_e.max()),
        "e_best_layer": int(per_layer_e.argmax()),
        "per_layer_wu": per_layer_wu.tolist(),
        "per_layer_e": per_layer_e.tolist(),
    }
    json.dump(res, open(f"results/splitword_{safe}.json", "w"))
    print(f"[{model_name}] split-word control (n={used}): "
          f"W_U any-layer P@1={res['wu_anylayer_p1']:.3f} "
          f"(best L{res['wu_best_layer']}={res['wu_best_layer_p1']:.3f}); "
          f"E any-layer P@1={res['e_anylayer_p1']:.3f}")
    return res


# ---------------- Patchscopes Token-Identity baseline ----------------
@torch.no_grad()
def patchscopes(model_name, n=300, layer_fracs=(0.3, 0.4, 0.5, 0.6)):
    """Patch word's last-subtoken hidden (layer L) into a repeat-prompt; verbalize.

    Sweeps several source layers and reports per-layer + any-layer exact match.
    """
    set_seed(42)
    safe = model_name.replace("/", "_")
    bank = json.load(open(f"results/bank_{safe}.json"))["test_bank"][:n]
    model, tok = load_model(model_name)
    nL = model.config.num_hidden_layers
    layers = get_decoder_layers(model)
    Ls = sorted({max(1, int(round(f * nL))) for f in layer_fracs})
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    target_prefix = tok('Repeat the word twice: "', add_special_tokens=False)["input_ids"]
    placeholder = tok(" x", add_special_tokens=False)["input_ids"][:1]
    target_ids = bos + target_prefix + placeholder
    patch_pos = len(target_ids) - 1

    per_layer_hits = {L: 0 for L in Ls}
    anylayer_hits = 0
    used = 0
    examples = []
    for item in bank:
        word = item["word"]
        sinp = torch.tensor([bos + item["ids"]], device=DEVICE)
        sout = model(sinp, output_hidden_states=True)
        used += 1
        any_ok = False
        best_gen = ""
        for L in Ls:
            hstar = sout.hidden_states[L][0, -1, :]

            def hook(mod, inp, out, _h=hstar):
                o = out[0] if isinstance(out, tuple) else out
                if o.shape[1] > patch_pos:
                    o[0, patch_pos, :] = _h.to(o.dtype)
                return out
            h = layers[L - 1].register_forward_hook(hook)
            try:
                gen = model.generate(torch.tensor([target_ids], device=DEVICE),
                                     max_new_tokens=item["n_tok"] + 2, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            finally:
                h.remove()
            cont = tok.decode(gen[0, len(target_ids):], skip_special_tokens=True)
            ok = word.lower() in cont.lower().replace('"', "")
            per_layer_hits[L] += int(ok)
            if ok:
                any_ok = True
            if L == Ls[len(Ls) // 2]:
                best_gen = cont.strip()
        anylayer_hits += int(any_ok)
        if len(examples) < 15:
            examples.append({"word": word, "gen": best_gen, "hit": any_ok})

    res = {"model": model_name, "n": used, "n_layers": nL,
           "per_layer_p1": {str(L): per_layer_hits[L] / used for L in Ls},
           "best_layer_p1": max(per_layer_hits.values()) / used,
           "anylayer_p1": anylayer_hits / used, "examples": examples}
    json.dump(res, open(f"results/patchscopes_{safe}.json", "w"))
    print(f"[{model_name}] Patchscopes (n={used}): per-layer={res['per_layer_p1']} "
          f"best={res['best_layer_p1']:.3f} any-layer={res['anylayer_p1']:.3f}")
    for e in examples[:8]:
        print(f"    {e['hit']!s:5} {e['word']!r:20} -> {e['gen']!r}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--which", default="split,patchscopes")
    ap.add_argument("--n_split", type=int, default=600)
    ap.add_argument("--n_pscope", type=int, default=300)
    args = ap.parse_args()
    if "split" in args.which:
        split_word_control(args.model, args.n_split)
    if "patchscopes" in args.which:
        patchscopes(args.model, args.n_pscope)
