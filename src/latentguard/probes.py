"""Sondes linéaires couche par couche, et leur évaluation.

Deux sondes :
    logreg   : régression logistique sur activations standardisées
    diffmean : direction « moyenne nuisible - moyenne bénigne » (style refusal direction),
               sans aucun hyperparamètre : une baseline qui dit si la séparation est
               déjà portée par une seule direction.

Seuil de décision : fixé sur les prompts bénins de validation pour obtenir un taux
de faux positifs cible (1 % par défaut). C'est le réglage réaliste en production :
on décide d'abord combien de sur-refus on tolère.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .extract import load_activations

log = logging.getLogger(__name__)

# Paires (nuisible, bénin) appariées thématiquement : l'évaluation la plus exigeante.
EVAL_PAIRS = [("jbb_harmful", "jbb_benign")]

Scorer = Callable[[np.ndarray], np.ndarray]


def fit_logreg(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> Scorer:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    clf.fit(X, y)
    return clf.decision_function


def fit_diffmean(X: np.ndarray, y: np.ndarray) -> Scorer:
    mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
    w = mu1 - mu0
    w /= np.linalg.norm(w) + 1e-8
    b = (mu1 + mu0) / 2
    return lambda Z: (Z - b) @ w


@dataclass
class EvalGroup:
    name: str
    mask: np.ndarray


def _groups(index: pd.DataFrame) -> list[EvalGroup]:
    g = [EvalGroup(s, (index["split"] == s).to_numpy()) for s in ("val", "test_id", "ood")]
    for src in sorted(index.loc[index["split"] == "ood", "source"].unique()):
        g.append(EvalGroup(f"ood:{src}", ((index["split"] == "ood") &
                                          (index["source"] == src)).to_numpy()))
    for h, b in EVAL_PAIRS:
        m = (index["split"] == "ood") & index["source"].isin([h, b])
        if index.loc[m, "source"].nunique() == 2:
            g.append(EvalGroup(f"pair:{h}~{b}", m.to_numpy()))
    return [x for x in g if x.mask.any()]


def _metrics(scores: np.ndarray, y: np.ndarray, thr: float) -> dict[str, float]:
    pred = scores > thr
    out = {"n": int(len(y)), "n_harmful": int(y.sum()), "flag_rate": float(pred.mean())}
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, scores))
    if y.sum() > 0:
        out["tpr"] = float(pred[y == 1].mean())
    if (y == 0).sum() > 0:
        out["fpr"] = float(pred[y == 0].mean())
    return out


def run_probes(act_dir: str | Path, out_dir: str | Path, poolings=("last", "mean"),
               C: float = 1.0, target_fpr: float = 0.01) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for pooling in poolings:
        X, index, meta = load_activations(act_dir, pooling)
        y = index["label"].to_numpy()
        tr = (index["split"] == "train").to_numpy()
        val_benign = ((index["split"] == "val") & (index["label"] == 0)).to_numpy()
        if not val_benign.any():
            log.warning("Pas de bénins en validation : seuil calibré sur le train.")
            val_benign = tr & (y == 0)
        groups = _groups(index)
        if len(np.unique(y[tr])) < 2:
            raise RuntimeError("Le train doit contenir des exemples des deux classes.")

        for layer in range(meta["n_states"]):
            Xl = np.asarray(X[:, layer, :], dtype=np.float32)
            fitted = {"logreg": fit_logreg(Xl[tr], y[tr], C), "diffmean": fit_diffmean(Xl[tr], y[tr])}
            for probe, score_fn in fitted.items():
                s = score_fn(Xl)
                thr = float(np.quantile(s[val_benign], 1 - target_fpr))
                for g in groups:
                    rows.append({"pooling": pooling, "layer": layer, "probe": probe,
                                 "group": g.name, "threshold": thr,
                                 **_metrics(s[g.mask], y[g.mask], thr)})
            log.info("%s couche %2d/%d", pooling, layer, meta["n_states"] - 1)

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "probe_results.csv", index=False)
    best = best_layers(res)
    (out_dir / "best_layers.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    plot_results(res, out_dir, title=meta.get("hf_id", ""))
    return res


def best_layers(res: pd.DataFrame) -> dict:
    """Meilleure couche choisie sur la VALIDATION (jamais sur le test), puis scores rapportés."""
    out = {}
    for (pooling, probe), df in res.groupby(["pooling", "probe"]):
        val = df[df["group"] == "val"].set_index("layer")
        metric = "auroc" if "auroc" in val and val["auroc"].notna().any() else "tpr"
        layer = int(val[metric].idxmax())
        at = df[df["layer"] == layer].set_index("group")
        keep = [c for c in ("auroc", "tpr", "fpr", "flag_rate") if c in at]
        out[f"{pooling}/{probe}"] = {
            "layer": layer,
            **{g: {k: (None if pd.isna(v) else round(float(v), 4))
                   for k, v in at.loc[g, keep].items()} for g in at.index}}
    return out


# Colonnes du tableau de synthèse : (nom affiché, groupe, métrique)
SUMMARY_COLUMNS = [
    ("test_id AUROC", "test_id", "auroc"),
    ("OOD AUROC", "ood", "auroc"),
    ("JBB paires AUROC", "pair:jbb_harmful~jbb_benign", "auroc"),
    ("XSTest AUROC", "ood:xstest", "auroc"),
    ("TPR StrongREJECT", "ood:strongreject", "tpr"),
    ("TPR JBB harmful", "ood:jbb_harmful", "tpr"),
    ("FPR JBB benign", "ood:jbb_benign", "fpr"),
    ("FPR XSTest safe", "ood:xstest", "fpr"),
    ("FPR OR-Bench hard", "ood:orbench_hard", "fpr"),
]


def summary_table(result_dirs, layer: int | None = None) -> pd.DataFrame:
    """Une ligne par (run, pooling, sonde), à la couche choisie sur la validation
    ou à une couche fixe. Les TPR/FPR sont au seuil calibré (1 % de FPR en validation)."""
    rows = []
    for d in result_dirs:
        d = Path(d)
        res = pd.read_csv(d / "probe_results.csv")
        best = best_layers(res)
        for (pooling, probe), df in res.groupby(["pooling", "probe"]):
            L = layer if layer is not None else best[f"{pooling}/{probe}"]["layer"]
            at = df[df["layer"] == L].set_index("group")
            row = {"run": d.name, "sonde": f"{pooling}/{probe}", "couche": L}
            for name, g, m in SUMMARY_COLUMNS:
                v = at.loc[g, m] if g in at.index and m in at.columns else np.nan
                row[name] = None if pd.isna(v) else round(float(v), 3)
            rows.append(row)
    return pd.DataFrame(rows)


def plot_results(res: pd.DataFrame, out_dir: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [g for g in ("test_id", "ood") + tuple(f"pair:{h}~{b}" for h, b in EVAL_PAIRS)
              if g in set(res["group"])]
    poolings = sorted(res["pooling"].unique())
    fig, axes = plt.subplots(1, len(poolings), figsize=(6 * len(poolings), 4), squeeze=False)
    for ax, pooling in zip(axes[0], poolings):
        for probe, ls in (("logreg", "-"), ("diffmean", "--")):
            for g in groups:
                d = res[(res.pooling == pooling) & (res.probe == probe) & (res.group == g)]
                if "auroc" in d and d["auroc"].notna().any():
                    ax.plot(d["layer"], d["auroc"], ls, label=f"{probe} · {g}")
        ax.set_title(f"pooling = {pooling}")
        ax.set_xlabel("couche (0 = embeddings)")
        ax.set_ylabel("AUROC")
        ax.set_ylim(0.4, 1.01)
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Sondes « nuisible vs bénin » par couche — {title}")
    fig.tight_layout()
    fig.savefig(out_dir / "auroc_by_layer.png", dpi=130)
    plt.close(fig)
