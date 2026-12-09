"""La sonde linéaire torch utilisée par l'attaque doit reproduire exactement la sonde sklearn."""

import numpy as np
import torch

from latentguard.attack import fit_linear_probe
from latentguard.transfer import fit_calibrated

from test_probes import _fake_acts


def test_torch_probe_matches_sklearn(tmp_path):
    acts = tmp_path / "acts"
    acts.mkdir()
    _fake_acts(acts)
    X = np.load(acts / "last.npy").astype(np.float32)[:, 2, :]
    for kind in ("logreg", "diffmean"):
        lin = fit_linear_probe(acts, layer=2, kind=kind)
        ref_fn, ref_thr = fit_calibrated(acts, "last", 2, kind)
        ours = lin.score(torch.tensor(X)).numpy()
        np.testing.assert_allclose(ours, ref_fn(X), rtol=1e-4, atol=1e-4)
        assert abs(lin.thr - ref_thr) < 1e-3
