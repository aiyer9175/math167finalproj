"""Tests for count_game.py.  Run:  python -m pytest -q test_count_game.py"""
import math

import numpy as np

from count_game import (OUTCOMES, all_equilibria_table, exploitability, optimal_strategy_ranges,
                        saddle_points, solve_count_game, solve_matrix_game, solve_self_loop,
                        solved_count_game_is_consistent)


def test_rock_paper_scissors():
    v, p, q = solve_matrix_game([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    assert abs(v) < 1e-9 and np.allclose(p, 1 / 3) and np.allclose(q, 1 / 3)


def test_two_by_two_formula():
    # Reduced Blotto game from class: [[1, 1/3], [1/3, 4/3]] -> V = 11/15, alpha = beta = (3/5, 2/5)
    v, p, q = solve_matrix_game([[1, 1 / 3], [1 / 3, 4 / 3]])
    assert abs(v - 11 / 15) < 1e-9 and np.allclose(p, [0.6, 0.4]) and np.allclose(q, [0.6, 0.4])


def test_ferguson_example_8():
    # Ferguson Part II, Sec. 12.5, Example 8: v = (5/2) sqrt 2,
    # p = (sqrt2 - 1, 2 - sqrt2), q = (1 - sqrt2/2, sqrt2/2)
    A0 = [[1, 3], [1, 2]]
    F = [[3 / 5, 1 / 5], [4 / 5, 2 / 5]]
    v, p, q, _ = solve_self_loop(A0, F)
    r2 = math.sqrt(2)
    assert abs(v - 2.5 * r2) < 1e-8
    assert np.allclose(p, [r2 - 1, 2 - r2], atol=1e-7)
    assert np.allclose(q, [1 - r2 / 2, r2 / 2], atol=1e-7)


def _toy():
    """Mini at-bat: 1 ball = walk, 2 strikes = strikeout. Batter (swing, take) x pitcher (zone, chase)."""
    o = {k: i for i, k in enumerate(OUTCOMES)}
    P = np.zeros((2, 2, 6))
    P[0, 0, [o["inplay"], o["foul"], o["whiff"]]] = [0.5, 0.3, 0.2]   # swing vs zone
    P[0, 1, [o["inplay"], o["foul"], o["whiff"]]] = [0.3, 0.2, 0.5]   # swing vs chase
    P[1, 0, o["cstrike"]] = 1.0                                       # take vs zone
    P[1, 1, o["ball"]] = 1.0                                          # take vs chase
    ipv = np.array([[0.12, -0.10], [0.0, 0.0]])
    probs = {(0, 0): P, (0, 1): P}
    inplay = {(0, 0): ipv, (0, 1): ipv}
    return solve_count_game(probs, inplay, walk_val=0.30, k_val=-0.30,
                            batter_actions=["swing", "take"], pitcher_actions=["zone", "chase"],
                            max_balls=1, max_strikes=2)


def test_toy_at_bat_matches_hand_solution():
    sol = _toy()
    # One strike: 0.1 v^2 + 0.63 v + 0.054 = 0  ->  v = -0.086913
    assert abs(sol.value[(0, 1)] - (-0.63 + math.sqrt(0.63 ** 2 - 4 * 0.1 * 0.054)) / 0.2) < 1e-8
    assert np.allclose(sol.p[(0, 1)], [0.777899, 0.222101], atol=1e-5)
    assert np.allclose(sol.q[(0, 1)], [0.644856, 0.355144], atol=1e-5)
    # No strikes: v = -0.005932, swing 0.782756, zone 0.790699
    assert abs(sol.value[(0, 0)] - (-0.005932)) < 1e-5
    assert np.allclose(sol.p[(0, 0)], [0.782756, 0.217244], atol=1e-5)
    assert np.allclose(sol.q[(0, 0)], [0.790699, 0.209301], atol=1e-5)
    assert solved_count_game_is_consistent(sol)


def test_full_12_count_random_game_is_consistent():
    rng = np.random.default_rng(0)
    nB, nP = 3, 4
    probs, inplay = {}, {}
    for b in range(4):
        for s in range(3):
            P = rng.dirichlet(np.ones(6), size=(nB, nP))
            P[0] = 0
            P[0, :, 0], P[0, :, 1] = 0.5, 0.5          # row 0 = take: only ball / called strike
            probs[(b, s)] = P
            inplay[(b, s)] = rng.normal(0, 0.3, size=(nB, nP))
    sol = solve_count_game(probs, inplay, walk_val=0.3, k_val=-0.27,
                           batter_actions=["take", "controlled", "max"],
                           pitcher_actions=["FB_zone", "BR_zone", "OS_zone", "chase"])
    assert len(sol.value) == 12
    assert solved_count_game_is_consistent(sol)
    df = sol.table()
    assert np.allclose(df.filter(like="p_").sum(axis=1), 1)
    assert np.allclose(df.filter(like="q_").sum(axis=1), 1)


def test_exploitability_zero_at_equilibrium():
    sol = _toy()
    st = (0, 1)
    bg, pg = exploitability(sol.matrix[st], sol.value[st], sol.p[st], sol.q[st])
    assert abs(bg) < 1e-7 and abs(pg) < 1e-7
    bg, pg = exploitability(sol.matrix[st], sol.value[st], np.array([0.5, 0.5]), np.array([0.9, 0.1]))
    assert bg > 0 and pg > 0


# ---------------------------------------------------------------------------
# All-equilibria tests
# ---------------------------------------------------------------------------
# Full 10x6 Colonel Blotto from class (v=1, 3 posts, Blotto 3 soldiers, Kiji 2).
# Rows: 300 030 003 210 201 120 102 021 012 111 ; cols: 200 020 002 110 101 011.
BLOTTO_10x6 = np.array([
    [3, 0, 0, 1, 1, -1], [0, 3, 0, 1, -1, 1], [0, 0, 3, -1, 1, 1],
    [1, -1, 1, 2, 2, 0], [1, 1, -1, 2, 2, 0], [-1, 1, 1, 2, 0, 2],
    [-1, 1, 1, 0, 2, 2], [1, 1, -1, 2, 0, 2], [1, -1, 1, 0, 2, 2],
    [0, 0, 0, 1, 1, 1]], dtype=float)


def test_blotto_optimal_set_is_not_unique_for_blotto_but_unique_for_kiji():
    v, p, q = solve_matrix_game(BLOTTO_10x6)
    assert abs(v - 11 / 15) < 1e-9
    p_lo, p_hi, q_lo, q_hi = optimal_strategy_ranges(BLOTTO_10x6, v)
    # each 300-type allocation can carry anywhere from 1/9 to 1/3 in an optimal mix
    assert np.allclose(p_lo[:3], 1 / 9, atol=1e-6) and np.allclose(p_hi[:3], 1 / 3, atol=1e-6)
    assert p_hi[9] < 1e-6                                   # 111 is never used
    assert np.allclose(q_lo, q_hi, atol=1e-6)               # Kiji's optimal strategy is unique
    assert np.allclose(q_lo, [1 / 5] * 3 + [2 / 15] * 3, atol=1e-6)


def test_unique_equilibrium_ranges_collapse():
    v, p, q = solve_matrix_game([[1, 1 / 3], [1 / 3, 4 / 3]])
    p_lo, p_hi, q_lo, q_hi = optimal_strategy_ranges([[1, 1 / 3], [1 / 3, 4 / 3]], v)
    assert np.allclose(p_lo, p_hi, atol=1e-7) and np.allclose(q_lo, q_hi, atol=1e-7)
    assert np.allclose(p_lo, [0.6, 0.4], atol=1e-7)


def test_saddle_points():
    # Test-2 check problem: saddle at (U, R), value 2
    assert saddle_points([[4, 2], [3, 1]]) == [(0, 1)]
    assert saddle_points([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) == []    # RPS has none


def test_all_equilibria_table_on_toy():
    df = all_equilibria_table(_toy())
    assert len(df) == 2 * (2 + 2)                       # 2 counts x (2 batter + 2 pitcher actions)
    assert df.count_unique.all()
    assert np.allclose(df.lp_prob, df.min_prob, atol=1e-6) and np.allclose(df.lp_prob, df.max_prob, atol=1e-6)
