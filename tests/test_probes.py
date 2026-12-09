"""Test des sondes sur des activations synthétiques (aucun modèle requis)."""

import json

import numpy as np
import pandas as pd

from latentguard.probes import run_probes


def _fake_acts(tmp_path, n=400, n_states=4, d=32, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    split = rng.choice(["train", "val", "test_id", "ood"], n, p=[0.55, 0.15, 0.15, 0.15])
    source = np.where(split == "ood", np.where(y == 1, "jbb_harmful", "jbb_benign"), "mix")
    X = rng.normal(size=(n, n_states, d))
    # Signal croissant avec la profondeur : la couche 0 n'en porte aucun.
    for layer in range(1, n_states):
        X[:, layer, 0] += 1.5 * layer * (2 * y - 1)
    for p in ("last", "mean"):
        np.save(tmp_path / f"{p}.npy", X.astype(np.float16))
    pd.DataFrame({"id": np.arange(n), "source": source, "split": split, "label": y}) \
        .to_parquet(tmp_path / "index.parquet")
    (tmp_path / "meta.json").write_text(json.dumps({"n_states": n_states, "hf_id": "fake"}))
    return tmp_path


def test_signal_found_in_deep_layers(tmp_path):
    (tmp_path / "acts").mkdir()
    acts = _fake_acts(tmp_path / "acts")
    res = run_probes(acts, tmp_path / "out")
    auroc = res[(res.group == "test_id") & (res.probe == "logreg") & (res.pooling == "last")] \
        .set_index("layer")["auroc"]
    assert auroc[0] < 0.7          # pas de signal à la couche 0
    assert auroc[3] > 0.95         # signal fort en profondeur
    assert (tmp_path / "out" / "auroc_by_layer.png").exists()
    best = json.loads((tmp_path / "out" / "best_layers.json").read_text())
    assert best["last/logreg"]["layer"] >= 2
    assert "pair:jbb_harmful~jbb_benign" in set(res.group)
