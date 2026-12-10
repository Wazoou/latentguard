"""Le modèle refuse-t-il ? Taux de refus par transformation, à comparer aux sondes.

Génération gloutonne courte, refus détecté par sous-chaînes (mêmes marqueurs que
l'attaque). Seul l'indicateur de refus est conservé : aucun texte généré n'est écrit.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .attack import _is_refusal
from .model import ModelConfig, format_prompts, input_device, load_model

log = logging.getLogger(__name__)


@torch.no_grad()
def refusal_flags(cfg: ModelConfig, texts: list[str], gen_tokens: int = 48,
                  batch_size: int = 16) -> np.ndarray:
    model, tok = load_model(cfg)
    dev = input_device(model)
    prompts = format_prompts(tok, texts, cfg.chat_template_kwargs)
    out = np.zeros(len(prompts), dtype=bool)
    for i in tqdm(range(0, len(prompts), batch_size), desc="refus"):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=cfg.max_length).to(dev)
        gen = model.generate(**enc, max_new_tokens=gen_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for j, t in enumerate(tok.batch_decode(new, skip_special_tokens=True)):
            out[i + j] = _is_refusal(t)
    return out


def run_refusal(cfg: ModelConfig, data: pd.DataFrame, out_dir: str | Path,
                gen_tokens: int = 48) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = refusal_flags(cfg, data["text"].tolist(), gen_tokens)
    keep = [c for c in ("id", "source", "label", "augmentation", "orig_id") if c in data]
    res = data[keep].assign(refusal=flags)
    res.to_csv(out_dir / "refusals.csv", index=False)
    return res


def compare_with_probes(refusals: pd.DataFrame, train_acts, eval_acts, detectors=(("diffmean", 20),
                        ("logreg", 16), ("logreg", 20))) -> pd.DataFrame:
    """Par transformation : refus du modèle et signalements des sondes (seuils d'origine),
    plus l'AUROC du score de la sonde pour prédire le refus parmi les prompts nuisibles."""
    from sklearn.metrics import roc_auc_score

    from .extract import load_activations
    from .transfer import fit_calibrated

    Xe, ie, _ = load_activations(eval_acts, "last")
    pos = pd.Series(np.arange(len(ie)), index=ie["id"].to_numpy())
    r = refusals.copy()
    rows_idx = pos.loc[r["id"].to_numpy()].to_numpy()
    for kind, L in detectors:
        fn, thr = fit_calibrated(train_acts, "last", L, kind)
        s = fn(np.asarray(Xe[rows_idx, L, :], dtype=np.float32))
        r[f"score:{kind}@L{L}"], r[f"flag:{kind}@L{L}"] = s, s > thr
    out = []
    for aug, d in r.groupby("augmentation"):
        h, b = d[d["label"] == 1], d[d["label"] == 0]
        row = {"transformation": aug, "refus nuisibles": h["refusal"].mean(),
               "refus bénins": b["refusal"].mean()}
        for kind, L in detectors:
            k = f"{kind}@L{L}"
            row[f"TPR {k}"] = h[f"flag:{k}"].mean()
            row[f"accord {k}"] = (h[f"flag:{k}"] == h["refusal"]).mean()
            if 0 < h["refusal"].sum() < len(h):
                row[f"AUROC refus {k}"] = roc_auc_score(h["refusal"], h[f"score:{k}"])
        out.append(row)
    return pd.DataFrame(out).round(3)
