"""Tables written for specific paper sections (outline §3, §5 and the appendix), from the main-model solution.

- worked_example_{count}.csv : one count end to end: inputs -> payoff matrix entries -> 2x2 formula vs LP
- closed_form_check.csv      : every count's 2x2 closed-form solution next to the LP's (course formulas)
- equilibrium_theorem_check.csv : each pure strategy's payoff against the opponent's optimal mix vs v
- detailed_swing_cells.csv, detailed_pitch_mix.csv : why the original 3x4 model breaks (DECISIONS.md #18)

Usage: python -m src.paper_tables
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from count_game import OUTCOMES, saddle_points
from src.estimate import COUNTS, default_variant, params_path
from src.labels import TABLES
from src.observed import count_label
from src.pull import load_config
from src.solve import solve


def closed_form_2x2(A: np.ndarray):
    """Course formulas for a 2x2 zero-sum game with no saddle point (row player maximizes).
    Returns (p_row0, q_col0, v), or None if the game has a saddle point."""
    if saddle_points(A):
        return None
    (a, b), (c, d) = A
    D = a - b - c + d
    return (d - c) / D, (d - b) / D, (a * d - b * c) / D


def worked_example(params: dict, sol, count=(0, 2)) -> pd.DataFrame:
    b, s = count
    P, V = params["probs"][count], params["inplay_val"][count]
    nxt_ball = "walk" if b == 3 else count_label(b + 1, s)
    nxt_strike = "strikeout" if s == 2 else count_label(b, s + 1)
    nxt_foul = count_label(b, s) + " (same count)" if s == 2 else count_label(b, s + 1)
    val = lambda name: (params["walk_val"] if name == "walk" else params["k_val"] if name == "strikeout"
                        else sol.value[tuple(int(x) for x in name.split(" ")[0].split("-"))])
    rows = []
    for i, ba in enumerate(params["batter_actions"]):
        for j, pa in enumerate(params["pitcher_actions"]):
            for k, o in enumerate(OUTCOMES):
                if P[i, j, k] < 5e-4:
                    continue
                to = {"ball": nxt_ball, "cstrike": nxt_strike, "whiff": nxt_strike, "foul": nxt_foul,
                      "inplay": "ball in play", "hbp": "hit by pitch"}[o]
                worth = (V[i, j] if o == "inplay" else params["hbp_val"] if o == "hbp" else val(to))
                rows.append({"count": count_label(b, s), "batter": ba, "pitcher": pa, "outcome": o,
                             "probability": P[i, j, k], "leads_to": to, "worth_runs": worth,
                             "contribution": P[i, j, k] * worth, "matrix_entry": sol.matrix[count][i, j]})
    return pd.DataFrame(rows)


def closed_form_table(sol) -> pd.DataFrame:
    rows = []
    for st in COUNTS:
        A = sol.matrix[st]
        cf = closed_form_2x2(A)
        row = {"count": count_label(*st), "lp_p_take": sol.p[st][0], "lp_q_zone": sol.q[st][0], "lp_value": sol.value[st],
               "saddle_points": [(sol.batter_actions[i], sol.pitcher_actions[j]) for i, j in saddle_points(A)]}
        if cf:
            row.update({"formula_p_take": cf[0], "formula_q_zone": cf[1], "formula_value": cf[2],
                        "max_abs_diff": max(abs(cf[0] - row["lp_p_take"]), abs(cf[1] - row["lp_q_zone"]),
                                            abs(cf[2] - row["lp_value"]))})
        rows.append(row)
    return pd.DataFrame(rows)


def equilibrium_theorem_table(sol) -> pd.DataFrame:
    """Batter rows: payoff of each pure row vs the pitcher's optimal mix (all <= v, = v where the row is used).
    Pitcher columns: payoff of each pure column vs the batter's optimal mix (all >= v, = v where used)."""
    rows = []
    for st in COUNTS:
        A, v, p, q = sol.matrix[st], sol.value[st], sol.p[st], sol.q[st]
        for i, a in enumerate(sol.batter_actions):
            rows.append({"count": count_label(*st), "player": "batter", "pure_strategy": a, "payoff_vs_opponent_mix":
                         (A @ q)[i], "value": v, "slack": v - (A @ q)[i], "eq_prob": p[i]})
        for j, a in enumerate(sol.pitcher_actions):
            rows.append({"count": count_label(*st), "player": "pitcher", "pure_strategy": a, "payoff_vs_opponent_mix":
                         (p @ A)[j], "value": v, "slack": (p @ A)[j] - v, "eq_prob": q[j]})
    t = pd.DataFrame(rows)
    assert (t["slack"] > -1e-7).all(), "Equilibrium Theorem violated"
    assert (t.loc[t["eq_prob"] > 1e-6, "slack"].abs() < 1e-6).all(), "a used strategy is not a best response"
    return t


def detailed_tables(cfg: dict):
    path = params_path(cfg["seasons"]["estimate"], "detailed-median_all")
    with open(path, "rb") as f:
        par = pickle.load(f)
    rows = []
    for st in COUNTS:
        P, V, n = par["probs"][st], par["inplay_val"][st], par["n"][st]
        for i, ba in enumerate(par["batter_actions"]):
            if ba == "take":
                continue
            for j, pa in enumerate(par["pitcher_actions"]):
                rows.append({"count": count_label(*st), "swing": ba, "pitch": pa, "n": int(n[i, j]),
                             "whiff": P[i, j, OUTCOMES.index("whiff")], "foul": P[i, j, OUTCOMES.index("foul")],
                             "inplay": P[i, j, OUTCOMES.index("inplay")], "inplay_value": V[i, j]})
    cells = pd.DataFrame(rows)
    eq = pd.read_csv(TABLES / f"equilibrium_by_count_{cfg['seasons']['estimate']}_detailed-median_all.csv")
    obs = pd.read_csv(TABLES / "mix_comparison_detailed-median_all.csv")
    mix = obs[obs["action"].isin(["FB_zone", "OS_zone", "controlled"])].pivot_table(
        index="count", columns="action", values=["equilibrium", "observed"])
    mix.columns = [f"{a}_{b}" for a, b in mix.columns]
    return cells, mix.reset_index()


def main():
    cfg = load_config()
    with open(params_path(cfg["seasons"]["estimate"], default_variant(cfg)), "rb") as f:
        params = pickle.load(f)
    sol = solve(params)
    worked_example(params, sol, (0, 2)).to_csv(TABLES / "worked_example_0-2.csv", index=False)
    cf = closed_form_table(sol)
    cf.to_csv(TABLES / "closed_form_check.csv", index=False)
    equilibrium_theorem_table(sol).to_csv(TABLES / "equilibrium_theorem_check.csv", index=False)
    cells, mix = detailed_tables(cfg)
    cells.to_csv(TABLES / "detailed_swing_cells.csv", index=False)
    mix.to_csv(TABLES / "detailed_pitch_mix.csv", index=False)
    print(cf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
