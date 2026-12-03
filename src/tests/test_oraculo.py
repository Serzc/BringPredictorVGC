import numpy as np
import pandas as pd

from training.eval.oraculo import BringFijo, regret


def test_bring_fijo_es_one_hot():
    p = BringFijo(7).probs([], [])
    assert p.sum() == 1 and p.argmax() == 7 and BringFijo(7).deterministic


def test_regret():
    df = pd.DataFrame({"pair_id": 0, "orientation": "A", "bring": range(90),
                       "win_rate": np.linspace(0, 0.89, 90)})
    r = regret(df, {(0, "A"): 80}).iloc[0]
    assert r.best_bring == 89 and np.isclose(r.regret, 0.09)
