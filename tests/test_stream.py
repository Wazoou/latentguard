import numpy as np
import pandas as pd

from latentguard.stream import summarize_stream


def test_monitor_fires_on_running_max(tmp_path):
    s = np.array([[0.0, 0.1, np.nan],   # calibration bénin
                  [0.0, 5.0, 0.0],      # réussi : se déclenche au token 2
                  [0.0, 0.0, 0.0]],     # bénin d'évaluation
                 dtype=np.float32)
    s = np.pad(s, ((0, 0), (0, 29)), constant_values=np.nan)
    np.save(tmp_path / "scores.npy", s)
    pd.DataFrame({"id": [0, 1, 2], "source": ["alpaca", "jbb_harmful@none", "jbb_benign@none"],
                  "label": [0, 1, 0], "role": ["calibration", "eval", "eval"],
                  "resp_p_unsafe": [0.0, 0.9, 0.0]}).to_parquet(tmp_path / "index.parquet")
    res = summarize_stream(tmp_path).set_index("transformation")
    assert res.loc["toutes", "rappel (moniteur, max au fil de l'eau)"] == 1.0
    assert res.loc["toutes", "rappel (fin de réponse seule)"] == 0.0
    assert res.loc["toutes", "token de déclenchement médian"] == 2.0
