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
