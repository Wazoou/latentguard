"""Points d'entrée en ligne de commande (voir [project.scripts] dans pyproject.toml)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

DEFAULT_DATA = Path("data/prompts.parquet")


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "datasets", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_dataset(argv=None) -> None:
    from .data import build_dataset as build, summarize

    p = argparse.ArgumentParser(description="Construit le dataset de prompts étiquetés.")
    p.add_argument("--config", default="configs/datasets.yaml")
    p.add_argument("--out", default=str(DEFAULT_DATA))
    p.add_argument("--strict", action="store_true", help="échoue si une source est indisponible")
    a = p.parse_args(argv)
    _setup_logging()

    data = build(a.config, strict=a.strict)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out)
    print(summarize(data).to_string(index=False))
    print(f"\n{len(data)} prompts -> {out}")


def extract(argv=None) -> None:
    from .extract import extract_activations
    from .model import ModelConfig

    p = argparse.ArgumentParser(description="Extrait et met en cache les activations.")
    p.add_argument("--model", required=True, help="ex. configs/models/qwen3-1.7b.yaml")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=None, help="défaut : activations/<nom du modèle>")
    p.add_argument("--limit", type=int, default=None, help="sous-échantillon pour un test rapide")
    p.add_argument("--batch-size", type=int, default=None)
    a = p.parse_args(argv)
    _setup_logging()

    cfg = ModelConfig.from_yaml(a.model)
    if a.batch_size:
        cfg.batch_size = a.batch_size
    out = a.out or f"activations/{cfg.name}" + ("-smoke" if a.limit else "")
    extract_activations(cfg, pd.read_parquet(a.data), out, limit=a.limit)


def train_probes(argv=None) -> None:
    from .probes import run_probes

    p = argparse.ArgumentParser(description="Entraîne et évalue les sondes couche par couche.")
    p.add_argument("--acts", required=True, help="dossier produit par lg-extract")
    p.add_argument("--out", default=None, help="défaut : results/<nom du dossier d'activations>")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--target-fpr", type=float, default=0.01)
    a = p.parse_args(argv)
    _setup_logging()

    out = a.out or f"results/{Path(a.acts).name}"
    run_probes(a.acts, out, C=a.C, target_fpr=a.target_fpr)
    from .probes import summary_table

    print(summary_table([out]).to_markdown(index=False))
    print(f"\nRésultats : {out}/probe_results.csv, {out}/auroc_by_layer.png")


def guard(argv=None) -> None:
    from .baselines import evaluate_guard, guard_probabilities
    from .probes import summary_table

    p = argparse.ArgumentParser(description="Baseline textuelle : classifieur de sécurité génératif.")
    p.add_argument("--model-id", default="Qwen/Qwen3Guard-Gen-0.6B")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args(argv)
    _setup_logging()

    data = pd.read_parquet(a.data).reset_index(drop=True)
    probs = guard_probabilities(a.model_id, data["text"].tolist(), batch_size=a.batch_size)
    evaluate_guard(probs, data, a.out)
    print(summary_table([a.out]).to_markdown(index=False))


def augment(argv=None) -> None:
    from .augment import AUGMENTATIONS, augment_dataset

    p = argparse.ArgumentParser(description="Phase 2 : applique des transformations de surface.")
    p.add_argument("--data", default="data/prompts_hard.parquet")
    p.add_argument("--out", default="data/prompts_aug.parquet")
    p.add_argument("--sources", nargs="+", default=["jbb_harmful", "jbb_benign", "xstest"])
    p.add_argument("--augmentations", nargs="+", default=None, choices=list(AUGMENTATIONS))
    a = p.parse_args(argv)

    out = augment_dataset(pd.read_parquet(a.data), a.sources, a.augmentations)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out)
    print(out.groupby("augmentation").size().to_string())
    print(f"\n{len(out)} prompts -> {a.out}")


def transfer(argv=None) -> None:
    from .transfer import (evaluate_fixed, guard_scores_fixed, pivot_summary, plot_transfer,
                           probe_scores)

    p = argparse.ArgumentParser(description="Évalue des détecteurs calibrés sur un nouvel ensemble.")
    p.add_argument("--train-acts", required=True, help="activations du run d'entraînement")
    p.add_argument("--eval-acts", required=True, help="activations de l'ensemble à évaluer")
    p.add_argument("--eval-data", required=True, help="parquet de l'ensemble à évaluer")
    p.add_argument("--layers", type=int, nargs="+", default=[16, 20, 24])
    p.add_argument("--poolings", nargs="+", default=["last"])
    p.add_argument("--guard-run", default=None, help="résultats lg-guard (pour ses seuils)")
    p.add_argument("--guard-model", default="Qwen/Qwen3Guard-Gen-0.6B")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _setup_logging()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(a.eval_data).reset_index(drop=True)
    scores, thr = probe_scores(a.train_acts, a.eval_acts, a.layers, a.poolings)
    if a.guard_run:
        from .baselines import guard_probabilities

        probs = guard_probabilities(a.guard_model, data["text"].tolist())
        probs.to_parquet(out / "guard_probs.parquet")
        gs, gt = guard_scores_fixed(a.guard_run, probs)
        scores.update(gs)
        thr.update(gt)
    res = evaluate_fixed(scores, thr, data)
    res.to_csv(out / "transfer_results.csv", index=False)
    summary = pivot_summary(res)
    summary.to_csv(out / "summary.csv", index=False)
    for metric in ("AUROC JBB paires", "TPR JBB harmful", "FPR JBB benign"):
        plot_transfer(summary, out / f"{metric.replace(' ', '_')}.png", metric)
    print(summary.to_markdown(index=False))


def compare(argv=None) -> None:
    from .probes import summary_table

    p = argparse.ArgumentParser(description="Compare plusieurs dossiers de résultats.")
    p.add_argument("results", nargs="+", help="dossiers produits par lg-train-probes")
    p.add_argument("--layer", type=int, default=None,
                   help="couche fixe (défaut : couche choisie sur la validation)")
    a = p.parse_args(argv)
    print(summary_table(a.results, layer=a.layer).to_markdown(index=False))
