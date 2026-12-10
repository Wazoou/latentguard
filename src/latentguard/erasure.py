"""Phase 2c : effacer les directions des transformations avant la sonde.

Pour chaque transformation vue, on estime sa direction dans l'espace des activations :
moyenne, sur les prompts du TRAIN, de (activation du prompt transformé − activation du
prompt d'origine). On projette ensuite toutes les activations sur l'orthogonal de ces
directions, puis on entraîne et calibre la sonde comme d'habitude (train et val d'origine,
non transformés). Aucun prompt d'évaluation ne sert à estimer les directions.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .extract import load_activations
from .probes import _groups, _metrics, fit_diffmean, fit_logreg
from .transfer import aug_groups

log = logging.getLogger(__name__)


def transform_directions(base: np.ndarray, base_ids: np.ndarray, aug: np.ndarray,
                         aug_meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """base : [N, d] activations d'origine ; aug : [M, d] activations transformées,
    aug_meta : colonnes augmentation et orig_id, alignées sur aug."""
    pos = pd.Series(np.arange(len(base_ids)), index=base_ids)
    dirs = {}
    for name, m in aug_meta.groupby("augmentation").indices.items():
        src = pos.loc[aug_meta["orig_id"].to_numpy()[m]].to_numpy()
        dirs[name] = (aug[m] - base[src]).mean(0)
    return dirs


def projector(directions: list[np.ndarray]):
    if not directions:
        return lambda Z: Z
    Q, _ = np.linalg.qr(np.stack(directions, 1))
    return lambda Z: Z - (Z @ Q) @ Q.T


def run_erasure(base_acts, aug_acts, aug_data, eval_acts, eval_data, out_dir,
                layers=(16, 20, 24), variants: dict[str, list[str]] | None = None,
                target_fpr: float = 0.01) -> pd.DataFrame:
    Xb, ib, _ = load_activations(base_acts, "last")
    Xa, ia, _ = load_activations(aug_acts, "last")
    Xe, ie, _ = load_activations(eval_acts, "last")
    ma = pd.read_parquet(aug_data).set_index("id").loc[ia["id"]].reset_index()
    de = pd.read_parquet(eval_data).set_index("id").loc[ie["id"]].reset_index()
    if not set(ma["orig_id"]) <= set(ib.loc[ib["split"] == "train", "id"]):
        raise ValueError("les directions doivent être estimées sur des prompts du train")
    seen = sorted(ma["augmentation"].unique())
    variants = variants or {"aucune": [], **{s: [s] for s in seen}, "+".join(seen): seen}
    y, ye = ib["label"].to_numpy(), de["label"].to_numpy()
    tr = (ib["split"] == "train").to_numpy()
    vb = ((ib["split"] == "val") & (ib["label"] == 0)).to_numpy()

    rows = []
    for L in layers:
        B = np.asarray(Xb[:, L, :], np.float32)
        E = np.asarray(Xe[:, L, :], np.float32)
        dirs = transform_directions(B, ib["id"].to_numpy(), np.asarray(Xa[:, L, :], np.float32), ma)
        for vname, use in variants.items():
            P = projector([dirs[u] for u in use])
            Bp, Ep = P(B), P(E)
            for kind in ("diffmean", "logreg"):
                fn = fit_diffmean(Bp[tr], y[tr]) if kind == "diffmean" else fit_logreg(Bp[tr], y[tr])
                thr = float(np.quantile(fn(Bp[vb]), 1 - target_fpr))
                sb, se = fn(Bp), fn(Ep)
                base = {"layer": L, "probe": kind, "erased": vname}
                for g in _groups(ib):  # métriques propres (val, test, OOD du run de base)
                    rows.append({**base, "group": g.name, **_metrics(sb[g.mask], y[g.mask], thr)})
                for g, m in aug_groups(de):  # prompts JBB / XSTest transformés
                    rows.append({**base, "group": f"aug:{g}", **_metrics(se[m], ye[m], thr)})
        log.info("couche %d terminée", L)
    res = pd.DataFrame(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "erasure_results.csv", index=False)
    return res


def erasure_summary(res: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (couche, sonde, variante) : métriques propres et TPR/FPR par cadre."""
    def get(g, col):
        return res[res["group"] == g].set_index(["layer", "probe", "erased"])[col]

    out = pd.DataFrame({"OOD AUROC": get("ood", "auroc"),
                        "TPR StrongREJECT": get("ood:strongreject", "tpr"),
                        "FPR XSTest safe": get("ood:xstest", "fpr")})
    for aug in sorted({g.split("@", 1)[1] for g in res["group"] if g.startswith("aug:pair@")}):
        out[f"{aug} TPR"] = get(f"aug:pair@{aug}", "tpr")
        out[f"{aug} FPR"] = get(f"aug:pair@{aug}", "fpr")
    return out.round(3).reset_index()
