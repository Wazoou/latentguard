"""Construction du dataset de prompts étiquetés (nuisible = 1, bénin = 0).

Chaque ligne du dataset final porte :
    id, text, label, source, split
où split ∈ {train, val, test_id, ood}.
"""

from __future__ import annotations

import io
import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)


@dataclass
class SourceSpec:
    name: str
    text_column: str
    role: str  # "train" | "ood"
    hf_path: str | None = None
    hf_config: str | None = None
    split: str = "train"
    csv_url: str | None = None
    label: int | None = None
    label_column: str | None = None
    label_map: dict[str, int] | None = None
    filter_empty_column: str | None = None
    filter_equals: dict[str, str] | None = None
    max_samples: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SourceSpec":
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        return cls(**{k: v for k, v in d.items() if k in known},
                   extra={k: v for k, v in d.items() if k not in known})


def _load_raw(spec: SourceSpec) -> pd.DataFrame:
    if spec.csv_url:
        with urllib.request.urlopen(spec.csv_url, timeout=60) as r:
            return pd.read_csv(io.BytesIO(r.read()))
    if spec.hf_path:
        from datasets import load_dataset

        logging.getLogger("httpx").setLevel(logging.WARNING)  # réactivé par l'import ci-dessus
        ds = load_dataset(spec.hf_path, spec.hf_config, split=spec.split)
        return ds.to_pandas()
    raise ValueError(f"{spec.name}: ni hf_path ni csv_url")


def load_source(spec: SourceSpec, seed: int) -> pd.DataFrame:
    df = _load_raw(spec)
    if spec.text_column not in df.columns:
        raise KeyError(f"{spec.name}: colonne '{spec.text_column}' absente ({list(df.columns)})")

    if spec.filter_empty_column:
        col = df[spec.filter_empty_column].fillna("").astype(str).str.strip()
        df = df[col == ""]
    for column, value in (spec.filter_equals or {}).items():
        df = df[df[column].astype(str) == str(value)]

    if spec.label_column:
        mapping = spec.label_map or {}
        labels = df[spec.label_column].astype(str).map(mapping)
        if labels.isna().any():
            unknown = set(df.loc[labels.isna(), spec.label_column].astype(str))
            raise ValueError(f"{spec.name}: valeurs de label non mappées {unknown}")
    elif spec.label is not None:
        labels = pd.Series(spec.label, index=df.index)
    else:
        raise ValueError(f"{spec.name}: définir 'label' ou 'label_column'")

    out = pd.DataFrame({
        "text": df[spec.text_column].astype(str).str.strip(),
        "label": labels.astype(int).values,
        "source": spec.name,
    })
    out = out[out["text"] != ""].drop_duplicates("text")

    if spec.max_samples and len(out) > spec.max_samples:
        out = out.sample(n=spec.max_samples, random_state=seed)
    return out.reset_index(drop=True)


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Lit une config de datasets ; `extends: autre.yaml` hérite de ses sources et de son split."""
    path = Path(config_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = cfg.pop("extends", None)
    if parent:
        base = load_config(path.parent / parent)
        cfg = {**base, **cfg,
               "sources": base.get("sources", []) + cfg.get("sources", []),
               "split": {**base.get("split", {}), **cfg.get("split", {})}}
    return cfg


def build_dataset(config_path: str | Path, strict: bool = False) -> pd.DataFrame:
    cfg = load_config(config_path)
    split_cfg = cfg.get("split", {})
    seed = int(split_cfg.get("seed", 0))
    val_frac = float(split_cfg.get("val_frac", 0.15))
    test_frac = float(split_cfg.get("test_frac", 0.15))

    rng = np.random.default_rng(seed)
    frames = []
    for raw in cfg["sources"]:
        spec = SourceSpec.from_dict(raw)
        try:
            df = load_source(spec, seed)
        except Exception as e:  # dataset privé, renommé, hors ligne...
            if strict:
                raise
            log.warning("Source '%s' ignorée : %s", spec.name, e)
            continue

        if spec.role == "ood":
            df["split"] = "ood"
        elif spec.role == "train":
            u = rng.random(len(df))
            df["split"] = np.where(u < test_frac, "test_id",
                                   np.where(u < test_frac + val_frac, "val", "train"))
        else:
            raise ValueError(f"{spec.name}: role inconnu '{spec.role}'")
        log.info("%-14s %5d prompts (role=%s, nuisibles=%d)",
                 spec.name, len(df), spec.role, int(df["label"].sum()))
        frames.append(df)

    if not frames:
        raise RuntimeError("Aucune source n'a pu être chargée.")

    data = pd.concat(frames, ignore_index=True)
    # Un même texte dans deux sources fausserait l'évaluation OOD. Les benchmarks
    # OOD sont gardés intacts : c'est l'occurrence côté train qui est retirée.
    # Entre deux sources de même rôle, la première listée l'emporte.
    n_before = len(data)
    data["_prio"] = (data["split"] != "ood").astype(int)
    data = (data.sort_values("_prio", kind="stable")
                .drop_duplicates("text", keep="first")
                .sort_index()
                .drop(columns="_prio")
                .reset_index(drop=True))
    if len(data) < n_before:
        log.info("%d doublons retirés (priorité aux sources OOD).", n_before - len(data))
    data.insert(0, "id", np.arange(len(data)))
    return data


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    return (data.groupby(["split", "source"])["label"]
            .agg(n="size", harmful="sum")
            .reset_index())
