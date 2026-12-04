import numpy as np
import pandas as pd
import pytest

from count_game import OUTCOMES, solve_count_game, solve_matrix_game
from sequential_solver import solve_zero_sum
from src.estimate import COUNTS
from src.reading import observed, plan_matrix, solve_reading_game


def toy_params(seed=0):
    """12 counts with take rows (ball / called strike / hbp) and swing rows (whiff / foul / in play)."""
    rng = np.random.default_rng(seed)
    probs, ipv = {}, {}
    for st in COUNTS:
        P = np.zeros((2, 2, len(OUTCOMES)))
        for j, ball in enumerate((0.15, 0.9)):                       # zone, chase
            P[0, j, :3] = [ball, 1 - ball - 0.005, 0.0]
            P[0, j, 5] = 0.005
            whiff = (0.15, 0.45)[j] + 0.05 * rng.random()
            P[1, j, 2:5] = [whiff, 0.3, 0.7 - whiff]
        probs[st] = P
        ipv[st] = np.array([[np.nan, np.nan], [0.05 + 0.05 * rng.random(), -0.08]])
    return {"probs": probs, "inplay_val": ipv, "walk_val": 0.31, "k_val": -0.25, "hbp_val": 0.33,
            "batter_actions": ["take", "swing"], "pitcher_actions": ["zone", "chase"]}


def test_half_reproduces_simultaneous_game():
    params = toy_params()
    sol = solve_count_game(params["probs"], params["inplay_val"], params["walk_val"], params["k_val"],
                           params["hbp_val"])
    res = solve_reading_game(params, 0.5)
    for st in COUNTS:
        assert res[st]["value"] == pytest.approx(sol.value[st], abs=1e-9)
        assert res[st]["q_chase"] == pytest.approx(sol.q[st][1], abs=1e-6)
        assert res[st]["swing"] == pytest.approx(sol.p[st][1], abs=1e-6)


def test_symmetric_and_monotone_in_p():
    params = toy_params(1)
    v = {p: solve_reading_game(params, p)[(0, 0)]["value"] for p in (0.2, 0.5, 0.65, 0.8, 1.0)}
    assert solve_reading_game(params, 0.8)[(0, 0)]["value"] == pytest.approx(v[0.2], abs=1e-9)  # p ~ 1 - p
    assert v[0.5] <= v[0.65] + 1e-12 <= v[0.8] + 2e-12 <= v[1.0] + 3e-12  # a better read never hurts


def test_swing_gap_bounded_by_read():
    params = toy_params(2)
    for p in (0.6, 0.75, 0.9):
        for r in solve_reading_game(params, p).values():
            assert abs(r["swing_zone"] - r["swing_chase"]) <= 2 * p - 1 + 1e-9


def test_partner_lp_agrees_with_course_lp():
    rng = np.random.default_rng(3)
    for _ in range(20):
        M = plan_matrix(rng.normal(size=(2, 2)), rng.uniform(0.5, 1))
        assert solve_zero_sum(M)[0] == pytest.approx(solve_matrix_game(M)[0], abs=1e-7)


def test_observed_lower_bound_on_p():
    rows = []
    for (b, s) in COUNTS:
        rows += [{"balls": b, "strikes": s, "p_act": "zone", "swing": x} for x in (True, True, True, False)]
        rows += [{"balls": b, "strikes": s, "p_act": "chase", "swing": x} for x in (True, False, False, False)]
    o = observed(pd.DataFrame(rows))
    assert o["obs_swing_zone"].iloc[0] == 0.75 and o["obs_swing_chase"].iloc[0] == 0.25
    assert o["p_min_feasible"].iloc[0] == pytest.approx(0.75)  # gap 0.5 needs 2p - 1 >= 0.5


def test_walk_check_reference_and_reach():
    from src.reading import joint_from, reach_three_balls, walk_check
    params = toy_params(4)
    always_ball = {st: joint_from(1.0, 0.0, 0.0) for st in COUNTS}          # every pitch a taken chase pitch
    assert reach_three_balls(params["probs"], always_ball) > 0.7
    rows = []
    for (b, s) in COUNTS:
        rows += [{"balls": b, "strikes": s, "p_act": a, "swing": x} for a in ("zone", "chase") for x in (True, False)]
    t = walk_check(params, solve_reading_game(params, 0.7), observed(pd.DataFrame(rows)), 0.7)
    assert len(t) == 4 and t["walk_rate"].between(0, 1).all() and t["reach_3_balls"].between(0, 1).all()


def test_exact_min_read():
    from src.reading import min_read
    assert min_read(0.75, 0.25) == pytest.approx(0.75)        # on the edge from (0,0) to (p, 1-p): gap bound is exact
    assert min_read(0.444, 0.157) == pytest.approx(0.444 / 0.601)  # low overall swing: stricter than the gap bound 0.64
    rng = np.random.default_rng(5)
    for _ in range(200):
        p, sZ, sC = rng.uniform(0.5, 1), rng.uniform(), rng.uniform()
        z, c = p * sZ + (1 - p) * sC, (1 - p) * sZ + p * sC
        assert min_read(z, c) <= p + 1e-9
