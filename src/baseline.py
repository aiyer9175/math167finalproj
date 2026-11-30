"""§4.7: pooled single-matrix game (all counts together), batter on rows.

Entry (i, j) = mean run value per pitch over all pitches with that action pair, where a pitch's run value is the
terminal value (§2 scale) of the plate appearance it belongs to (DECISIONS.md #20). A second version uses Statcast's
delta_run_exp as a sanity check only.

Usage: python -m src.baseline [--scheme simple]
Writes outputs/tables/baseline_pooled.csv and baseline_matrix_{version}.csv.
"""
from __future__ import annotations

import argparse

import pandas as pd

from count_game import solve_matrix_game
from src.estimate import load_actions
from src.labels import TABLES
from src.observed import PA_KEY, build_pa
from src.pull import load_config


def pooled_matrix(df: pd.DataFrame, b_acts, p_acts, value_col: str) -> pd.DataFrame:
    m = df.groupby(["b_act", "p_act"])[value_col].mean().unstack()
    return m.reindex(index=b_acts, columns=p_acts)


def solve_pooled(A: pd.DataFrame) -> dict:
    v, p, q = solve_matrix_game(A.to_numpy(float))
    out = {"value": v}
    out.update({f"p_{a}": x for a, x in zip(A.index, p)})
    out.update({f"q_{a}": x for a, x in zip(A.columns, q)})
    return out


def run(season: int, cfg: dict, scheme: str | None = None):
    df, b_acts, p_acts, _ = load_actions(season, cfg, scheme)
    pa, _ = build_pa(season, cfg)
    n0 = len(df)
    df = df.merge(pa[PA_KEY + ["value"]], on=PA_KEY, how="inner")  # pitches of PAs with a §2 terminal value
    rows, mats = [], {}
    for version, col in (("pa_terminal_value", "value"), ("delta_run_exp_check", "delta_run_exp")):
        A = pooled_matrix(df, b_acts, p_acts, col)
        mats[version] = A
        rows.append({"version": version, "n_pitches": len(df), "n_pitches_dropped": n0 - len(df),
                     "observed_chase": (df["p_act"] == "chase").mean(), **solve_pooled(A)})
    return pd.DataFrame(rows), mats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme")
    args = ap.parse_args(argv)
    cfg = load_config()
    scheme = args.scheme or cfg["actions"]
    res, mats = run(cfg["seasons"]["estimate"], cfg, scheme)
    suffix = "" if scheme == cfg["actions"] else f"_{scheme}"
    res.to_csv(TABLES / f"baseline_pooled{suffix}.csv", index=False)
    for version, A in mats.items():
        A.to_csv(TABLES / f"baseline_matrix_{version}{suffix}.csv")
        print(version); print(A.round(4).to_string())
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
