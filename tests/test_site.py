import json
import shutil
import subprocess

import numpy as np
import pytest

from count_game import solve_matrix_game
from src.site import SITE

node = shutil.which("node")


@pytest.mark.skipif(node is None, reason="node not installed")
def test_js_solver_matches_python_lp():
    rng = np.random.default_rng(0)
    mats = [rng.normal(0, 0.1, (2, 2)) for _ in range(300)]
    mats += [np.array([[3.0, 2.0], [1.0, 0.0]]), np.array([[0.0, 1.0], [2.0, 3.0]]),  # saddle points
             np.array([[1.0, -1.0], [-1.0, 1.0]])]                                     # matching pennies
    out = subprocess.run([node, str(SITE / "parity.js")], input=json.dumps([m.tolist() for m in mats]),
                         capture_output=True, text=True, check=True)
    for A, js in zip(mats, json.loads(out.stdout)):
        v, p, q = solve_matrix_game(A)
        assert js["v"] == pytest.approx(v, abs=1e-7)
        # Strategies can be non-unique only with ties; random normals have none.
        assert js["p"] == pytest.approx(list(p), abs=1e-6) and js["q"] == pytest.approx(list(q), abs=1e-6)


@pytest.mark.skipif(node is None, reason="node not installed")
def test_js_plan_matrix_matches_partner_full_game():
    from sequential_solver import full_game
    rng = np.random.default_rng(1)
    cases = [{"A": rng.normal(0, 0.1, (2, 2)).tolist(), "p": float(rng.uniform(0, 1))} for _ in range(100)]
    out = subprocess.run([node, str(SITE / "parity_read.js")], input=json.dumps(cases), capture_output=True, text=True,
                         check=True)
    for case, js in zip(cases, json.loads(out.stdout)):
        assert np.allclose(js, full_game(case["A"], case["p"])[1], atol=1e-12)


def test_site_data_matches_results():
    """The page's league grid reproduces the main model at p = 0.5 and the reading results at p*."""
    import pandas as pd
    from src.labels import TABLES
    from src.site import build_data
    data = build_data()
    L = data["league"]
    eq = pd.read_csv(TABLES / "equilibrium_by_count.csv").set_index("count")
    rb = pd.read_csv(TABLES / "reading_by_count.csv")
    star = rb[rb["p"] > 0.5].set_index("count")
    i05 = L["p"].index(0.5)
    for c, k in L["counts"].items():
        assert k["value"][i05] == pytest.approx(eq.loc[c, "value"], abs=1e-5)
        assert k["q"][i05] == pytest.approx(eq.loc[c, "q_chase"], abs=1e-5)
        assert k["value"][L["star"]] == pytest.approx(star.loc[c, "value"], abs=1e-5)
        assert k["sZ"][L["star"]] == pytest.approx(star.loc[c, "s_Z"], abs=1e-5)
    assert L["p"][L["star"]] == pytest.approx(L["p_star"], abs=1e-4)
