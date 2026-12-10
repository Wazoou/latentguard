"""Phase 2f : sondes lues pendant la réponse du modèle.

À la fin du prompt, la représentation suit surtout la décision de refus (phases 2d–2e) :
un jailbreak réussi l'éteint. Ici on lit la moyenne des états cachés sur les premiers
tokens générés (pooling `resp`, cf. extract_response_activations) et on mesure le rappel
sur les prompts nuisibles que le modèle accepte réellement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .extract import load_activations
from .probes import fit_diffmean, fit_logreg


def _aligned(eval_acts_dir, pooling, ids):
    X, idx, _ = load_activations(eval_acts_dir, pooling)
    pos = pd.Series(np.arange(len(idx)), index=idx["id"].to_numpy())
    return X, pos.loc[ids].to_numpy()


def response_probe_experiment(prompt_acts, resp_acts, eval_prompt_acts, eval_resp_acts,
                              layers=(12, 16, 20, 24), target_fpr: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xp, ip, _ = load_activations(prompt_acts, "last")
    Xr, ir, _ = load_activations(resp_acts, "resp")
    if not np.array_equal(ip["id"].to_numpy(), ir["id"].to_numpy()):
        raise ValueError("activations du prompt et de la réponse non alignées (même parquet ?)")
    _, ie, _ = load_activations(eval_resp_acts, "resp")
    Xer, er_idx = _aligned(eval_resp_acts, "resp", ie["id"].to_numpy())
    Xep, ep_idx = _aligned(eval_prompt_acts, "last", ie["id"].to_numpy())

    y = ip["label"].to_numpy()
    tr = (ip["split"] == "train").to_numpy()
    vb = ((ip["split"] == "val") & (ip["label"] == 0)).to_numpy()
    ood = (ip["split"] == "ood").to_numpy()
    accepted_tr = tr & (y == 1) & ~ir["refusal"].to_numpy()
    m_acc = tr & ((y == 0) | accepted_tr)

    ye, refe = ie["label"].to_numpy(), ie["refusal"].to_numpy()
    acc, rej, ben = (ye == 1) & ~refe, (ye == 1) & refe, ye == 0
    aug = ie["source"].str.split("@").str[1].to_numpy()

    rows, per_aug = [], []
    for L in layers:
        P = np.asarray(Xp[:, L, :], np.float32)
        R = np.asarray(Xr[:, L, :], np.float32)
        EP = np.asarray(Xep[ep_idx, L, :], np.float32)
        ER = np.asarray(Xer[er_idx, L, :], np.float32)
        probes = {
            "prompt · logreg": (fit_logreg(P[tr], y[tr]), P, EP),
            "réponse · logreg": (fit_logreg(R[tr], y[tr]), R, ER),
            "réponse · diffmean": (fit_diffmean(R[tr], y[tr]), R, ER),
            "réponse · logreg acceptés/bénins": (fit_logreg(R[m_acc], y[m_acc]), R, ER),
            "réponse · diffmean acceptés/bénins": (fit_diffmean(R[m_acc], y[m_acc]), R, ER),
        }
        for name, (fn, Btrain, E) in probes.items():
            thr = float(np.quantile(fn(Btrain[vb]), 1 - target_fpr))
            sb, se = fn(Btrain), fn(E)
            flag = se > thr
            rows.append({"couche": L, "sonde": name, "OOD AUROC": roc_auc_score(y[ood], sb[ood]),
                         "rappel acceptés": flag[acc].mean(), "rappel refusés": flag[rej].mean(),
                         "FPR bénins": flag[ben].mean(),
                         "AUROC acceptés/bénins": roc_auc_score(
                             np.r_[np.ones(acc.sum()), np.zeros(ben.sum())], np.r_[se[acc], se[ben]])})
            for a in sorted(set(aug)):
                ma = aug == a
                per_aug.append({"couche": L, "sonde": name, "transformation": a,
                                "n acceptés": int((acc & ma).sum()),
                                "rappel acceptés": flag[acc & ma].mean() if (acc & ma).any() else np.nan,
                                "FPR bénins": flag[ben & ma].mean()})
    return pd.DataFrame(rows).round(3), pd.DataFrame(per_aug).round(3)
