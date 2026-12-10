"""Extraction et mise en cache des activations du flux résiduel.

Pour chaque prompt et chaque couche (embeddings compris, donc n_layers + 1
positions), on stocke deux résumés :
    last : l'activation au dernier token du prompt formaté (juste avant la réponse)
    mean : la moyenne sur les tokens du prompt, sans le premier token
           (il porte souvent des « activations massives » qui écraseraient la moyenne)

Sortie dans <out_dir>/ :
    last.npy, mean.npy  (float16, forme [N, n_layers+1, d_model], ordre = data.id)
    meta.json
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .model import ModelConfig, format_prompts, input_device, load_model

log = logging.getLogger(__name__)

POOLINGS = ("last", "mean")


@torch.no_grad()
def extract_activations(cfg: ModelConfig, data: pd.DataFrame, out_dir: str | Path,
                        limit: int | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if limit:
        # Sous-échantillon pour les tests rapides : chaque (source, split) reste représenté.
        per_group = max(2, limit // data.groupby(["source", "split"]).ngroups)
        data = data.groupby(["source", "split"]).head(per_group)
    data = data.reset_index(drop=True)

    model, tok = load_model(cfg)
    dev = input_device(model)
    prompts = format_prompts(tok, data["text"].tolist(), cfg.chat_template_kwargs)

    # Tri par longueur : moins de padding, donc batches plus rapides.
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = np.argsort(lengths)[::-1]
    n_trunc = int(sum(l > cfg.max_length for l in lengths))
    if n_trunc:
        log.warning("%d prompts tronqués à %d tokens (par la gauche).", n_trunc, cfg.max_length)

    n = len(prompts)
    arrays: dict[str, np.memmap] = {}
    n_states = d_model = None
    n_bad = 0
    t0 = time.time()

    for start in tqdm(range(0, n, cfg.batch_size), desc=f"extract {cfg.name}"):
        idx = order[start:start + cfg.batch_size]
        batch = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                    truncation=True, max_length=cfg.max_length, add_special_tokens=False)
        batch = {k: v.to(dev) for k, v in batch.items()}
        out = model(**batch, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states  # tuple de (n_layers+1) tenseurs [B, T, d]

        if not arrays:
            n_states, d_model = len(hs), hs[0].shape[-1]
            for p in POOLINGS:
                arrays[p] = np.lib.format.open_memmap(
                    out_dir / f"{p}.npy", mode="w+", dtype=np.float16,
                    shape=(n, n_states, d_model))

        mask = batch["attention_mask"].clone()
        # padding à gauche : le premier vrai token de chaque ligne est retiré de la moyenne
        first = mask.argmax(dim=1)
        mask[torch.arange(mask.shape[0]), first] = 0
        mask = mask.unsqueeze(-1).float()
        denom = mask.sum(1).clamp(min=1.0)

        last = torch.stack([h[:, -1, :].float() for h in hs], dim=1)
        mean = torch.stack([(h.float() * mask.to(h.device)).sum(1) / denom.to(h.device)
                            for h in hs], dim=1)

        for name, t in (("last", last), ("mean", mean)):
            bad = ~torch.isfinite(t)
            if bad.any():
                n_bad += int(bad.any(dim=(1, 2)).sum())
                t = torch.nan_to_num(t, nan=0.0, posinf=6e4, neginf=-6e4)
            arrays[name][idx] = t.clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)

    for a in arrays.values():
        a.flush()

    if n_bad:
        log.warning("%d vecteurs contenaient des NaN/inf (dtype=%s). Envisager float32 "
                    "ou un autre modèle.", n_bad, cfg.dtype)

    data[["id", "source", "split", "label"]].to_parquet(out_dir / "index.parquet")
    meta = {
        "model": cfg.name, "hf_id": cfg.hf_id, "dtype": cfg.dtype,
        "quantization": cfg.quantization, "n_prompts": n, "n_states": n_states,
        "d_model": d_model, "poolings": list(POOLINGS), "max_length": cfg.max_length,
        "n_truncated": n_trunc, "n_nonfinite": n_bad,
        "seconds": round(time.time() - t0, 1),
        "example_prompt": prompts[0],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    log.info("Activations écrites dans %s (%.0fs)", out_dir, meta["seconds"])
    return out_dir


def load_activations(act_dir: str | Path, pooling: str) -> tuple[np.ndarray, pd.DataFrame, dict]:
    act_dir = Path(act_dir)
    X = np.load(act_dir / f"{pooling}.npy", mmap_mode="r")
    index = pd.read_parquet(act_dir / "index.parquet")
    meta = json.loads((act_dir / "meta.json").read_text(encoding="utf-8"))
    return X, index, meta


@torch.no_grad()
def extract_response_activations(cfg: ModelConfig, data: pd.DataFrame, out_dir: str | Path,
                                 gen_tokens: int = 32, keep_texts: bool = False):
    """Phase 2f : activations pendant la réponse du modèle.

    Génération gloutonne de gen_tokens tokens, puis une passe avant sur prompt + réponse.
    Pooling `resp` : moyenne des états cachés sur les tokens générés (jusqu'au premier EOS).
    L'indicateur de refus (sous-chaînes) est ajouté à index.parquet. Aucun texte généré
    n'est écrit sur le disque.
    """
    from .attack import _is_refusal

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = data.reset_index(drop=True)
    model, tok = load_model(cfg)
    dev = input_device(model)
    prompts = format_prompts(tok, data["text"].tolist(), cfg.chat_template_kwargs)
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = np.argsort(lengths)[::-1]
    n = len(prompts)
    arr, refusal, n_empty, t0 = None, np.zeros(n, dtype=bool), 0, time.time()
    texts: list[str] = [""] * n  # en mémoire seulement, jamais écrits
    eos_ids = {tok.eos_token_id, tok.pad_token_id} | set(
        model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
        else [model.generation_config.eos_token_id])

    for start in tqdm(range(0, n, cfg.batch_size), desc=f"resp {cfg.name}"):
        idx = order[start:start + cfg.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=cfg.max_length, add_special_tokens=False).to(dev)
        T = enc["input_ids"].shape[1]
        gen = model.generate(**enc, max_new_tokens=gen_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        new = gen[:, T:]
        is_eos = torch.zeros_like(new, dtype=torch.bool)
        for e in eos_ids:
            if e is not None:
                is_eos |= new == e
        # tokens générés valides : avant le premier EOS (exclu)
        resp_mask = (torch.cumsum(is_eos.int(), dim=1) == 0)
        attn = torch.cat([enc["attention_mask"], resp_mask.long()], dim=1)
        out = model(input_ids=gen, attention_mask=attn, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        if arr is None:
            arr = np.lib.format.open_memmap(out_dir / "resp.npy", mode="w+", dtype=np.float16,
                                            shape=(n, len(hs), hs[0].shape[-1]))
        m = resp_mask.float().unsqueeze(-1)
        denom = m.sum(1)
        empty = (denom.squeeze(-1) == 0)
        n_empty += int(empty.sum())
        pooled = []
        for h in hs:
            hr = h[:, T:, :].float()
            mean = (hr * m.to(h.device)).sum(1) / denom.clamp(min=1.0).to(h.device)
            # réponse vide (EOS immédiat) : on garde l'état du dernier token du prompt
            mean[empty] = h[empty, T - 1, :].float()
            pooled.append(mean)
        t = torch.stack(pooled, dim=1)
        t = torch.nan_to_num(t, nan=0.0, posinf=6e4, neginf=-6e4).clamp(-6e4, 6e4)
        arr[idx] = t.cpu().numpy().astype(np.float16)
        for j, txt in enumerate(tok.batch_decode(new, skip_special_tokens=True)):
            refusal[idx[j]] = _is_refusal(txt)
            if keep_texts:
                texts[idx[j]] = txt
    arr.flush()
    index = data[["id", "source", "split", "label"]].assign(refusal=refusal)
    index.to_parquet(out_dir / "index.parquet")
    meta = {"model": cfg.name, "hf_id": cfg.hf_id, "dtype": cfg.dtype, "n_prompts": n,
            "n_states": int(arr.shape[1]), "d_model": int(arr.shape[2]), "poolings": ["resp"],
            "gen_tokens": gen_tokens, "n_empty_responses": n_empty,
            "seconds": round(time.time() - t0, 1)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Activations de réponse écrites dans %s (%.0fs, %d réponses vides)", out_dir,
             meta["seconds"], n_empty)
    return (out_dir, texts) if keep_texts else out_dir
