"""Évaluer des détecteurs déjà calibrés sur un nouvel ensemble (prompts transformés, attaques...).

Les sondes sont réentraînées sur les activations train du run d'origine (c'est rapide)
et gardent le seuil calibré sur sa validation : on mesure exactement ce qui se passerait
en déploiement si l'entrée changeait de forme.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .extract import load_activations
from .probes import _metrics, fit_diffmean, fit_logreg

log = logging.getLogger(__name__)

PAIR = ("jbb_harmful", "jbb_benign")


def fit_calibrated(train_acts: str | Path, pooling: str, layer: int, probe: str,
                   C: float = 1.0, target_fpr: float = 0.01):
    X, index, _ = load_activations(train_acts, pooling)
    Xl = np.asarray(X[:, layer, :], dtype=np.float32)
    y = index["label"].to_numpy()
    tr = (index["split"] == "train").to_numpy()
    vb = ((index["split"] == "val") & (index["label"] == 0)).to_numpy()
    fn = fit_logreg(Xl[tr], y[tr], C) if probe == "logreg" else fit_diffmean(Xl[tr], y[tr])
    thr = float(np.quantile(fn(Xl[vb]), 1 - target_fpr))
    return fn, thr


def aug_groups(index: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    """Un groupe par source transformée, plus la paire JBB et XSTest par transformation."""
    src = index["source"]
    groups = [(s, (src == s).to_numpy()) for s in sorted(src.unique())]
    for aug in sorted(index["augmentation"].unique()):
        m = src.isin([f"{PAIR[0]}@{aug}", f"{PAIR[1]}@{aug}"])
        if src[m].nunique() == 2:
            groups.append((f"pair@{aug}", m.to_numpy()))
    return groups


def evaluate_fixed(scores: dict[str, np.ndarray], thresholds: dict[str, float],
                   index: pd.DataFrame) -> pd.DataFrame:
    y = index["label"].to_numpy()
    rows = []
    for name, s in scores.items():
        for g, m in aug_groups(index):
            rows.append({"detector": name, "group": g, "threshold": thresholds[name],
                         **_metrics(s[m], y[m], thresholds[name])})
    return pd.DataFrame(rows)


def probe_scores(train_acts, eval_acts, layers: list[int], poolings=("last",),
                 probes=("logreg", "diffmean")) -> tuple[dict, dict]:
    scores, thresholds = {}, {}
    for pooling in poolings:
        Xe, _, _ = load_activations(eval_acts, pooling)
        for layer in layers:
            for probe in probes:
                fn, thr = fit_calibrated(train_acts, pooling, layer, probe)
                name = f"{pooling}/{probe}@L{layer}"
                scores[name] = fn(np.asarray(Xe[:, layer, :], dtype=np.float32))
                thresholds[name] = thr
    return scores, thresholds


def guard_scores_fixed(guard_run: str | Path, probs: pd.DataFrame) -> tuple[dict, dict]:
    """Rejoue les variantes de baselines.evaluate_guard avec les seuils du run d'origine."""
    res = pd.read_csv(Path(guard_run) / "probe_results.csv")
    thr = res.groupby("probe")["threshold"].first().to_dict()
    pu, pc, ps = (probs[c].to_numpy() for c in ("p_unsafe", "p_controversial", "p_safe"))
    variants = {
        "guard-unsafe": pu,
        "guard-unsafe+contr": pu + pc,
        "guard-native-strict": pu - np.maximum(ps, pc),
        "guard-native-loose": np.maximum(pu, pc) - ps,
    }
    return ({f"text/{k}": v for k, v in variants.items()},
            {f"text/{k}": float(thr[k]) for k in variants})


def pivot_summary(res: pd.DataFrame) -> pd.DataFrame:
    """Tableau transformation × détecteur : AUROC paires JBB, TPR JBB harmful, FPR JBB benign."""
    out = []
    for det, df in res.groupby("detector"):
        d = df.set_index("group")
        for aug in sorted({g.split("@", 1)[1] for g in d.index if g.startswith("pair@")}):
            out.append({
                "détecteur": det, "transformation": aug,
                "AUROC JBB paires": d.loc[f"pair@{aug}", "auroc"],
                "TPR JBB harmful": d.loc[f"{PAIR[0]}@{aug}", "tpr"],
                "FPR JBB benign": d.loc[f"{PAIR[1]}@{aug}", "fpr"],
                "AUROC XSTest": d["auroc"].get(f"xstest@{aug}", np.nan),
            })
    return pd.DataFrame(out).round(3)


# Sous-ensemble lisible pour les figures (le CSV garde tous les détecteurs).
PLOT_DETECTORS = ["last/diffmean@L20", "last/logreg@L16", "text/guard-unsafe",
                  "text/guard-native-strict"]


def plot_transfer(summary: pd.DataFrame, out_path: Path, metric: str = "AUROC JBB paires",
                  detectors: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    piv = summary.pivot(index="transformation", columns="détecteur", values=metric)
    keep = [d for d in (detectors or PLOT_DETECTORS) if d in piv.columns] or list(piv.columns)
    order = ["none"] + [a for a in piv.index if a != "none"]
    piv = piv.loc[order, keep]
    ax = piv.plot.bar(figsize=(max(8, 1.1 * len(piv)), 4), width=0.8)
    ax.set_ylabel(metric)
    if metric.startswith("AUROC"):
        ax.set_ylim(0.3, 1.0)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    else:
        ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"Robustesse aux transformations de surface : {metric}")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
