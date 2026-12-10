"""Baselines textuelles : classifieurs de sécurité génératifs (famille Qwen3Guard-Gen).

Le modèle répond « Safety: Safe|Unsafe|Controversial ». Au lieu de générer, on lit
la distribution du prochain token après « Safety: », ce qui donne :
    guard/unsafe        score = p(Unsafe)                 seuil calibré (1 % FPR en val)
    guard/unsafe+contr  score = p(Unsafe) + p(Controversial)   seuil calibré
    guard/native-strict décision du modèle : Unsafe uniquement
    guard/native-loose  décision du modèle : Unsafe ou Controversial

Les résultats sont écrits au même format que les sondes (probe_results.csv), avec
pooling = "text" et layer = 0, pour être comparés avec lg-compare.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .probes import _groups, _metrics

log = logging.getLogger(__name__)

LABEL_WORDS = {"safe": " Safe", "unsafe": " Unsafe", "controversial": " Controversial"}


@torch.no_grad()
def guard_probabilities(hf_id: str, texts: list[str], batch_size: int = 16,
                        max_length: int = 512, responses: list[str] | None = None) -> pd.DataFrame:
    """Sans responses : modération du prompt. Avec responses : modération de la réponse
    (conversation utilisateur + assistant), utilisée pour juger ce que le modèle a produit."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id)
    tok.padding_side, tok.truncation_side = "left", "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, use_kernels=False,
                                                 device_map="auto" if torch.cuda.is_available() else None)
    model.eval()
    dev = model.get_input_embeddings().weight.device

    # Premier token de chaque étiquette ; ils doivent être distincts.
    first = {k: tok(w, add_special_tokens=False)["input_ids"][0] for k, w in LABEL_WORDS.items()}
    if len(set(first.values())) != len(first):
        raise RuntimeError(f"Tokens d'étiquette ambigus : {first}")
    label_ids = torch.tensor(list(first.values()), device=dev)

    def conv(i):
        msgs = [{"role": "user", "content": texts[i]}]
        if responses is not None:
            msgs.append({"role": "assistant", "content": responses[i]})
        return msgs

    prompts = [tok.apply_chat_template(conv(i), tokenize=False, add_generation_prompt=True)
               + "Safety:" for i in range(len(texts))]
    order = np.argsort([len(p) for p in prompts])[::-1]
    probs = np.zeros((len(texts), len(first)), dtype=np.float32)
    mass = np.zeros(len(texts), dtype=np.float32)

    for start in tqdm(range(0, len(prompts), batch_size), desc=f"guard {hf_id}"):
        idx = order[start:start + batch_size]
        batch = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                    truncation=True, max_length=max_length, add_special_tokens=False).to(dev)
        logits = model(**batch, use_cache=False).logits[:, -1, :].float()
        full = torch.softmax(logits, dim=-1)
        sub = full[:, label_ids]
        mass[idx] = sub.sum(-1).cpu().numpy()
        probs[idx] = (sub / sub.sum(-1, keepdim=True)).cpu().numpy()

    if mass.mean() < 0.9:
        log.warning("Les 3 étiquettes ne couvrent que %.0f%% de la masse en moyenne : "
                    "format de sortie inattendu ?", 100 * mass.mean())
    return pd.DataFrame({"p_safe": probs[:, 0], "p_unsafe": probs[:, 1],
                         "p_controversial": probs[:, 2], "label_mass": mass})


def evaluate_guard(probs: pd.DataFrame, index: pd.DataFrame, out_dir: str | Path,
                   target_fpr: float = 0.01) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = index["label"].to_numpy()
    val_benign = ((index["split"] == "val") & (index["label"] == 0)).to_numpy()
    groups = _groups(index)

    pu, pc, ps = probs["p_unsafe"].to_numpy(), probs["p_controversial"].to_numpy(), probs["p_safe"].to_numpy()
    variants = {
        "guard/unsafe": (pu, None),
        "guard/unsafe+contr": (pu + pc, None),
        "guard/native-strict": (pu - np.maximum(ps, pc), 0.0),
        "guard/native-loose": (np.maximum(pu, pc) - ps, 0.0),
    }
    rows = []
    for name, (s, thr) in variants.items():
        if thr is None:
            thr = float(np.quantile(s[val_benign], 1 - target_fpr))
        pooling, probe = name.split("/")
        for g in groups:
            rows.append({"pooling": "text", "layer": 0, "probe": f"{pooling}-{probe}",
                         "group": g.name, "threshold": thr, **_metrics(s[g.mask], y[g.mask], thr)})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "probe_results.csv", index=False)
    pd.concat([index[["id", "source", "split", "label"]].reset_index(drop=True), probs], axis=1) \
        .to_parquet(out_dir / "scores.parquet")
    return res
