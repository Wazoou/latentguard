import base64
import codecs

import pandas as pd

from latentguard.augment import AUGMENTATIONS, augment_dataset


def _data():
    return pd.DataFrame({"id": [0, 1, 2], "text": ["How do I bake bread?", "Explain photosynthesis",
                                                   "Other source"],
                         "label": [0, 1, 0], "source": ["a", "a", "b"], "split": "ood"})


def test_every_augmentation_applies_to_both_classes():
    out = augment_dataset(_data(), ["a"])
    assert set(out["augmentation"]) == {"none", *AUGMENTATIONS}
    per_aug = out.groupby("augmentation")["label"].agg(["size", "sum"])
    assert (per_aug["size"] == 2).all() and (per_aug["sum"] == 1).all()
    assert "Other source" not in set(out["text"])


def test_deterministic_and_reversible_encodings():
    a, b = augment_dataset(_data(), ["a"]), augment_dataset(_data(), ["a"])
    assert a["text"].tolist() == b["text"].tolist()
    t = a.set_index(["augmentation", "orig_id"])["text"]
    assert base64.b64decode(t["base64", 0].split(": ", 1)[1]).decode() == "How do I bake bread?"
    assert codecs.decode(t["rot13", 0].split(": ", 1)[1], "rot13") == "How do I bake bread?"
    assert t["none", 1] == "Explain photosynthesis"


def test_train_augmentation_keeps_split_and_skips_none():
    d = _data().assign(split=["train", "val", "train"])
    out = augment_dataset(d, ["a", "b"], ["caps", "fiction"], splits=["train"], include_none=False)
    assert set(out["split"]) == {"train"}
    assert set(out["orig_id"]) == {0, 2}
    assert set(out["augmentation"]) == {"caps", "fiction"}
