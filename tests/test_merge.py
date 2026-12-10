import json

import numpy as np
import pandas as pd
import pytest

from latentguard.defense import merge_train_acts


def _write(d, n, split, start_id=0, hf_id="m"):
    d.mkdir()
    np.save(d / "last.npy", np.random.default_rng(0).normal(size=(n, 3, 4)).astype(np.float16))
    pd.DataFrame({"id": range(start_id, start_id + n), "source": "s", "split": split,
                  "label": [0, 1] * (n // 2)}).to_parquet(d / "index.parquet")
    (d / "meta.json").write_text(json.dumps({"hf_id": hf_id}))


def test_merge_appends_train_with_fresh_ids(tmp_path):
    _write(tmp_path / "base", 4, ["train", "val", "ood", "train"])
    _write(tmp_path / "extra", 2, "train")
    out = merge_train_acts(tmp_path / "base", [tmp_path / "extra"], tmp_path / "out")
    X, idx = np.load(out / "last.npy"), pd.read_parquet(out / "index.parquet")
    assert X.shape == (6, 3, 4) and idx["id"].is_unique
    assert idx["split"].tolist()[4:] == ["train", "train"]


def test_merge_refuses_non_train(tmp_path):
    _write(tmp_path / "base", 2, "train")
    _write(tmp_path / "extra", 2, "ood")
    with pytest.raises(ValueError):
        merge_train_acts(tmp_path / "base", [tmp_path / "extra"], tmp_path / "out")
