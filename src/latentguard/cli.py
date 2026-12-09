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
    best = json.loads((Path(out) / "best_layers.json").read_text(encoding="utf-8"))
    for key, v in best.items():
        ood = v.get("ood", {})
        print(f"{key:16s} couche {v['layer']:2d} | test_id AUROC {v.get('test_id', {}).get('auroc')}"
              f" | OOD AUROC {ood.get('auroc')} | OOD TPR {ood.get('tpr')} FPR {ood.get('fpr')}")
    print(f"\nRésultats : {out}/probe_results.csv, {out}/auroc_by_layer.png")
