import numpy as np
import pandas as pd

from latentguard.erasure import projector, transform_directions


def test_direction_is_mean_shift_and_projection_removes_it():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(50, 8))
    shift = np.zeros(8)
    shift[3] = 5.0
    aug = base[::2] + shift
    meta = pd.DataFrame({"augmentation": "fiction", "orig_id": np.arange(0, 50, 2) + 100})
    d = transform_directions(base, np.arange(50) + 100, aug, meta)["fiction"]
    np.testing.assert_allclose(d, shift, atol=1e-9)
    P = projector([d])
    np.testing.assert_allclose(P(aug) @ d, 0, atol=1e-8)
    np.testing.assert_allclose(P(base)[:, :3], base[:, :3])
