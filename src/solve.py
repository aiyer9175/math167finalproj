"""§4.4 / §4.4b: solve the count game from estimated parameters and characterize all equilibria.

Usage: python -m src.solve --season 2025 [--variant simple_all]
Writes equilibrium_by_count.csv, all_equilibria.csv and payoff_matrix_{b}-{s}.csv (x12) to outputs/tables/
(with a _{season}_{variant} suffix for anything but the default run).
"""
from __future__ import annotations

import argparse
import pickle

import pandas as pd

from count_game import all_equilibria_table, solve_count_game, solved_count_game_is_consistent
from src.estimate import default_variant, params_path
from src.labels import TABLES
from src.pull import load_config


def solve(params: dict):
    sol = solve_count_game(params["probs"], params["inplay_val"], params["walk_val"], params["k_val"],
                           params["hbp_val"], batter_actions=params["batter_actions"],
                           pitcher_actions=params["pitcher_actions"])
    assert solved_count_game_is_consistent(sol), "Shapley / Equilibrium Theorem check failed"
    return sol


def check_ranges(eq: pd.DataFrame, tol: float = 1e-6):
    """§4.4b acceptance: the LP's probability lies inside the [min, max] range over all optimal mixes."""
    bad = eq[(eq["lp_prob"] < eq["min_prob"] - tol) | (eq["lp_prob"] > eq["max_prob"] + tol)]
    assert bad.empty, f"LP probability outside its optimal range:\n{bad}"


def save(sol, eq: pd.DataFrame, suffix: str = ""):
    TABLES.mkdir(parents=True, exist_ok=True)
    sol.table().to_csv(TABLES / f"equilibrium_by_count{suffix}.csv", index=False)
    eq.to_csv(TABLES / f"all_equilibria{suffix}.csv", index=False)
    for (b, s), A in sol.matrix.items():
        pd.DataFrame(A, index=sol.batter_actions, columns=sol.pitcher_actions).to_csv(
            TABLES / f"payoff_matrix_{b}-{s}{suffix}.csv")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int)
    ap.add_argument("--variant")
    args = ap.parse_args(argv)
    cfg = load_config()
    season = args.season or cfg["seasons"]["estimate"]
    variant = args.variant or default_variant(cfg)
    with open(params_path(season, variant), "rb") as f:
        params = pickle.load(f)
    sol = solve(params)
    eq = all_equilibria_table(sol)
    check_ranges(eq)
    default = season == cfg["seasons"]["estimate"] and variant == default_variant(cfg)
    save(sol, eq, "" if default else f"_{season}_{variant}")
    print(sol.table().round(3).to_string(index=False))
    u = eq.groupby("count")["count_unique"].first()
    print("unique equilibrium in", int(u.sum()), "of 12 counts; non-unique:", u[~u].index.tolist())
    sp = eq.groupby("count")["saddle_points"].first()
    print("saddle points:", {c: v for c, v in sp.items() if v})


if __name__ == "__main__":
    main()
