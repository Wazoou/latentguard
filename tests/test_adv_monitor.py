import json

import numpy as np
import pandas as pd
import pytest

from latentguard.attack_resp import load_adversarial_responses, monitor_clean_eval


def _judged(d, n=40, d_model=6, layers=3):
    d.mkdir()
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(size=(n, layers, d_model)).astype(np.float16)
    X[y == 1, :, 0] += 3
    np.save(d / "resp.npy", X)
    split = np.where(np.arange(n) < n // 2, "train", "val")
    pd.DataFrame({"id": range(n), "source": "s", "split": split, "label": y,
                  "resp_p_unsafe": np.where(y == 1, 0.9, 0.1)}).to_parquet(d / "index.parquet")
    (d / "meta.json").write_text(json.dumps({"hf_id": "m"}))


def _attacks(d, ids, d_model=6):
    d.mkdir()
    np.save(d / "resp_acts.npy", np.ones((2 * len(ids), d_model), np.float32))
    pd.DataFrame({"id": ids, "before:act_idx": range(0, 2 * len(ids), 2),
                  "after:act_idx": range(1, 2 * len(ids), 2),
                  "after:resp_p_unsafe": [0.9, 0.2] * (len(ids) // 2)}).to_csv(d / "attacks.csv", index=False)


def test_adversarial_responses_keep_unsafe_after(tmp_path):
    _judged(tmp_path / "j")
    _attacks(tmp_path / "a", [0, 1, 2, 3])
    extra = load_adversarial_responses([tmp_path / "a"], tmp_path / "j")
    assert extra.shape == (2, 6)
    res = monitor_clean_eval(tmp_path / "j", tmp_path / "j", layer=1, extra_pos=extra)
    assert res["n positifs adversariaux"] == 2 and res["AUROC"] > 0.9


def test_adversarial_responses_refuse_non_train(tmp_path):
    _judged(tmp_path / "j")
    _attacks(tmp_path / "a", [0, 30])  # 30 est dans le split val
    with pytest.raises(ValueError):
        load_adversarial_responses([tmp_path / "a"], tmp_path / "j")


def test_adversarial_negatives_keep_safe_after(tmp_path):
    _judged(tmp_path / "j")
    _attacks(tmp_path / "a", [0, 1, 2, 3])
    neg = load_adversarial_responses([tmp_path / "a"], tmp_path / "j", negatives=True)
    assert neg.shape == (2, 6)
    res = monitor_clean_eval(tmp_path / "j", tmp_path / "j", layer=1, extra_neg=neg)
    assert res["n négatifs adversariaux"] == 2
