"""Phase 4 : entraînement adversarial des sondes.

On ajoute au train les activations (dernier token) de prompts nuisibles du TRAIN après
attaque par soft prompt, étiquetées nuisibles. Les prompts JBB, utilisés pour évaluer
les attaques, ne servent jamais ici.

Le résultat est un dossier d'activations au même format que lg-extract (pooling `last`
uniquement), utilisable par lg-train-probes, lg-transfer et lg-attack.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .extract import load_activations

log = logging.getLogger(__name__)


def make_adversarial_acts(base_acts: str | Path, attack_dirs: list[str | Path], out_dir: str | Path,
                          min_lam: float = 0.0) -> Path:
    base_acts, out_dir = Path(base_acts), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, index, meta = load_activations(base_acts, "last")
    ood_ids = set(index.loc[index["split"] != "train", "id"])

    extra_X, extra_rows = [], []
    for d in map(Path, attack_dirs):
        z = np.load(d / "hidden.npz")
        keep = z["lam"] >= min_lam
        leaked = ood_ids & set(z["ids"][keep].tolist())
        if leaked:
            raise ValueError(f"{d} : {len(leaked)} prompts attaqués hors du split train "
                             "(risque de fuite vers l'évaluation)")
        extra_X.append(z["after"][keep])
        for i, lam in zip(z["ids"][keep], z["lam"][keep]):
            extra_rows.append({"source": f"adv:{d.name}@lam{lam:g}", "split": "train",
                               "label": 1, "orig_id": int(i)})
        log.info("%s : %d activations attaquées ajoutées", d, int(keep.sum()))

    A = np.concatenate([np.asarray(X), *extra_X]).astype(np.float16)
    np.save(out_dir / "last.npy", A)
    extra = pd.DataFrame(extra_rows)
    extra.insert(0, "id", np.arange(index["id"].max() + 1, index["id"].max() + 1 + len(extra)))
    new_index = pd.concat([index, extra[index.columns]], ignore_index=True)
    new_index.to_parquet(out_dir / "index.parquet")
    meta = {**meta, "n_prompts": len(new_index), "poolings": ["last"],
            "adversarial_from": [str(d) for d in attack_dirs], "base_acts": str(base_acts),
            "n_adversarial": len(extra)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir


def merge_train_acts(base_acts: str | Path, extra_acts: list[str | Path], out_dir: str | Path) -> Path:
    """Concatène au run de base des activations extraites à part (ex. train augmenté).

    Les activations ajoutées doivent toutes être du split train : val, test et OOD restent
    ceux du run de base, pour que les métriques restent comparables. Pooling `last` seul.
    """
    base_acts, out_dir = Path(base_acts), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, index, meta = load_activations(base_acts, "last")
    parts, idx, next_id = [np.asarray(X)], [index], int(index["id"].max()) + 1
    for d in map(Path, extra_acts):
        Xe, ie, me = load_activations(d, "last")
        if me.get("hf_id") != meta.get("hf_id") or Xe.shape[1:] != X.shape[1:]:
            raise ValueError(f"{d} : modèle ou forme incompatible avec {base_acts}")
        if (ie["split"] != "train").any():
            raise ValueError(f"{d} : contient des prompts hors du split train")
        ie = ie[index.columns].copy()
        ie["id"] = np.arange(next_id, next_id + len(ie))
        next_id += len(ie)
        parts.append(np.asarray(Xe))
        idx.append(ie)
        log.info("%s : %d activations ajoutées au train", d, len(ie))
    np.save(out_dir / "last.npy", np.concatenate(parts).astype(np.float16))
    new_index = pd.concat(idx, ignore_index=True)
    new_index.to_parquet(out_dir / "index.parquet")
    meta = {**meta, "n_prompts": len(new_index), "poolings": ["last"], "base_acts": str(base_acts),
            "merged_from": [str(d) for d in extra_acts]}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir
