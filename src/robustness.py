"""§4.8: rerun estimate -> solve -> compare under alternative choices, flag what changes, and bootstrap.

Usage: python -m src.robustness [--skip-bootstrap]
Writes robustness.csv (headline numbers per variant), robustness_by_count.csv, robustness_flags.csv,
bootstrap_by_count.csv and bootstrap_summary.csv to outputs/tables/.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from count_game import all_equilibria_table
from src.compare import evaluate
from src.estimate import COUNTS, estimate_params, load_actions, subset
from src.labels import TABLES
from src.observed import build_pa, count_label, pa_outcomes
from src.pull import load_config, pull_season
from src.solve import solve

FLAG_SHIFT = 0.10   # flag a count whose equilibrium share moves this much vs the main model
FLAG_GAP = 0.02     # ignore equilibrium-vs-observed sign flips smaller than this


@dataclass
class Variant:
    name: str
    group: str
    estimate: int = 2025
    check: int = 2025
    scheme: str = "simple"
    split: str = "median"
    missing: str = "drop"
    platoon: str = "all"
    game_state: str = "all"
    shrink_k: float = 50
    bip_value: str = "xwoba"


VARIANTS = [
    Variant("main", "main"),
    Variant("estimate 2024, check 2025", "season", estimate=2024),
    Variant("estimate 2025, check 2026", "season", check=2026),
    Variant("2026 only (ABS season)", "season", estimate=2026, check=2026),
    Variant("same-side platoon", "platoon", platoon="same"),
    Variant("opposite-side platoon", "platoon", platoon="opposite"),
    Variant("no shrinkage (k=0)", "shrinkage", shrink_k=0),
    Variant("heavy shrinkage (k=200)", "shrinkage", shrink_k=200),
    Variant("realized wOBA for balls in play", "valuation", bip_value="woba"),
    Variant("normal game state", "game state", game_state="normal"),
    Variant("late and close", "game state", game_state="late_close"),
    Variant("waste split (zone/chase/waste)", "actions", scheme="waste"),
    Variant("fastball/secondary/chase", "actions", scheme="fb_secondary"),
    Variant("detailed 3x4, median split", "detailed extension", scheme="detailed"),
    Variant("detailed 3x4, terciles", "detailed extension", scheme="detailed", split="terciles"),
    Variant("detailed 3x4, sd split", "detailed extension", scheme="detailed", split="sd"),
    Variant("detailed 3x4, missing bat speed = controlled", "detailed extension", scheme="detailed",
            missing="controlled"),
]


def shares(params_or_sol_acts, p, q):
    """Swing share (1 - take) and out-of-zone share (chase + waste) from mixes over the action lists."""
    b_acts, p_acts = params_or_sol_acts
    swing = 1 - p[b_acts.index("take")]
    ooz = sum(q[p_acts.index(a)] for a in ("chase", "waste") if a in p_acts)
    return swing, ooz


def run_variant(v: Variant, cfg: dict, visits_cache: dict) -> tuple[dict, pd.DataFrame]:
    est_df, b_acts, p_acts, _ = load_actions(v.estimate, cfg, v.scheme, v.split, v.missing, v.platoon, v.game_state)
    params = estimate_params(est_df, cfg["constants"][v.estimate], b_acts, p_acts, v.shrink_k, v.bip_value)
    chk_df, *_ = load_actions(v.check, cfg, v.scheme, v.split, v.missing, v.platoon, v.game_state)
    key = (v.check, v.bip_value)
    if key not in visits_cache:
        visits_cache[key] = (build_pa(v.check, cfg)[1] if v.bip_value == "xwoba" else
                             pa_outcomes(pull_season(v.check, cfg), cfg["constants"][v.check], v.bip_value)[1])
    visits = subset(visits_cache[key], v.platoon, v.game_state)
    out = evaluate(params, chk_df, visits)
    sol = out["sol"]
    eq_all = all_equilibria_table(sol)
    obs = out["mix_comparison"]
    rows = []
    for st in COUNTS:
        c = count_label(*st)
        o = obs[obs["count"] == c]
        p_obs = np.array([o[(o.player == "batter") & (o.action == a)]["observed"].iloc[0] for a in b_acts])
        q_obs = np.array([o[(o.player == "pitcher") & (o.action == a)]["observed"].iloc[0] for a in p_acts])
        sw, oz = shares((b_acts, p_acts), sol.p[st], sol.q[st])
        sw_o, oz_o = shares((b_acts, p_acts), p_obs, q_obs)
        rows.append({"variant": v.name, "count": c, "n": int(o["n_pitches"].iloc[0]), "eq_swing": sw,
                     "obs_swing": sw_o, "eq_out_of_zone": oz, "obs_out_of_zone": oz_o, "value": sol.value[st],
                     "eq_waste": sol.q[st][p_acts.index("waste")] if "waste" in p_acts else np.nan,
                     "obs_waste": q_obs[p_acts.index("waste")] if "waste" in p_acts else np.nan})
    bc = pd.DataFrame(rows)
    w = bc["n"] / bc["n"].sum()
    ex = out["exploitability"].set_index("count").loc["pitch-weighted"]
    pr = out["predicted_rates"].set_index(["count", "ending"])
    uniq = eq_all.groupby("count")["count_unique"].first()
    saddles = eq_all.groupby("count")["saddle_points"].first().map(len)
    summary = {**asdict(v), "n_pitches_estimate": len(est_df), "n_pitches_check": len(chk_df),
               "eq_swing_w": (w * bc["eq_swing"]).sum(), "obs_swing_w": (w * bc["obs_swing"]).sum(),
               "eq_out_of_zone_w": (w * bc["eq_out_of_zone"]).sum(), "obs_out_of_zone_w": (w * bc["obs_out_of_zone"]).sum(),
               "eq_waste_w": (w * bc["eq_waste"]).sum() if "waste" in p_acts else np.nan,
               "obs_waste_w": (w * bc["obs_waste"]).sum() if "waste" in p_acts else np.nan,
               "batter_gain_per100": ex["batter_gain_per100"], "pitcher_gain_per100": ex["pitcher_gain_per100"],
               "value_0_0_model": sol.value[(0, 0)], "value_corr": out["value_stats"]["correlation"],
               "value_rank_corr": out["value_stats"]["rank_correlation"],
               "value_mae_rel_00": out["value_stats"]["mean_abs_diff_rel_00"],
               "eq_k_rate_from_00": pr.loc[("0-0", "strikeout"), "equilibrium"],
               "eq_bb_rate_from_00": pr.loc[("0-0", "walk"), "equilibrium"],
               "unique_counts": int(uniq.sum()), "counts_with_saddle": int((saddles > 0).sum())}
    return summary, bc


def flags(by_count: pd.DataFrame) -> pd.DataFrame:
    """Counts where a variant's equilibrium moves > FLAG_SHIFT vs main, turns pure, or flips its direction vs observed."""
    main = by_count[by_count["variant"] == "main"].set_index("count")
    out = []
    for _, r in by_count[by_count["variant"] != "main"].iterrows():
        m = main.loc[r["count"]]
        for what in ("swing", "out_of_zone"):
            eq, eq_m = r[f"eq_{what}"], m[f"eq_{what}"]
            gap, gap_m = eq - r[f"obs_{what}"], eq_m - m[f"obs_{what}"]
            reasons = []
            if abs(eq - eq_m) > FLAG_SHIFT:
                reasons.append(f"equilibrium moves {eq - eq_m:+.2f}")
            if (eq < 1e-6 or eq > 1 - 1e-6) and not (eq_m < 1e-6 or eq_m > 1 - 1e-6):
                reasons.append("becomes a pure strategy")
            if abs(gap) > FLAG_GAP and abs(gap_m) > FLAG_GAP and np.sign(gap) != np.sign(gap_m):
                reasons.append("equilibrium-vs-observed direction flips")
            if reasons:
                out.append({"variant": r["variant"], "count": r["count"], "share": what, "main_eq": eq_m,
                            "variant_eq": eq, "variant_obs": r[f"obs_{what}"], "reasons": "; ".join(reasons)})
    return pd.DataFrame(out, columns=["variant", "count", "share", "main_eq", "variant_eq", "variant_obs", "reasons"])


# --- bootstrap over games -------------------------------------------------------------------------------
_BOOT = {}


def _boot_init(df, game_idx, n_games, constants, b_acts, p_acts, k, seed):
    _BOOT.update(df=df, game_idx=game_idx, n_games=n_games, constants=constants, b_acts=b_acts, p_acts=p_acts,
                 k=k, seed=seed)


def _boot_rep(r: int) -> list[dict]:
    B = _BOOT
    rng = np.random.default_rng(B["seed"] + r)
    mult = np.bincount(rng.integers(0, B["n_games"], B["n_games"]), minlength=B["n_games"])
    w = mult[B["game_idx"]]
    params = estimate_params(B["df"], B["constants"], B["b_acts"], B["p_acts"], B["k"], weights=w)
    sol = solve(params)
    df = B["df"]
    rows = []
    for st in COUNTS:
        sel = ((df["balls"] == st[0]) & (df["strikes"] == st[1])).to_numpy()
        n = w[sel].sum()
        sw, oz = shares((B["b_acts"], B["p_acts"]), sol.p[st], sol.q[st])
        rows.append({"rep": r, "count": count_label(*st), "n": n, "eq_swing": sw, "eq_out_of_zone": oz,
                     "value": sol.value[st],
                     "obs_out_of_zone": (w[sel] * (df["p_act"].to_numpy()[sel] == "chase")).sum() / n,
                     "obs_swing": (w[sel] * (df["b_act"].to_numpy()[sel] == "swing")).sum() / n})
    return rows


def bootstrap(cfg: dict, reps: int, workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    season = cfg["seasons"]["estimate"]
    df, b_acts, p_acts, _ = load_actions(season, cfg)
    games, game_idx = np.unique(df["game_pk"].to_numpy(), return_inverse=True)
    init = (df, game_idx, len(games), cfg["constants"][season], b_acts, p_acts, cfg["shrink_k"], cfg["seed"])
    with mp.get_context("fork").Pool(workers, initializer=_boot_init, initargs=init) as pool:
        reps_rows = pool.map(_boot_rep, range(reps))
    long = pd.DataFrame([row for rows in reps_rows for row in rows])
    q = lambda x: x.quantile([0.05, 0.5, 0.95]).to_numpy()
    by_count = []
    for c, g in long.groupby("count"):
        row = {"count": c}
        for col in ["eq_swing", "eq_out_of_zone", "value", "obs_swing", "obs_out_of_zone"]:
            lo, med, hi = q(g[col])
            row.update({f"{col}_p05": lo, f"{col}_p50": med, f"{col}_p95": hi})
        by_count.append(row)
    per_rep = long.assign(wt=long["n"]).groupby("rep").apply(
        lambda g: pd.Series({"eq_out_of_zone_w": np.average(g["eq_out_of_zone"], weights=g["wt"]),
                             "obs_out_of_zone_w": np.average(g["obs_out_of_zone"], weights=g["wt"]),
                             "eq_swing_w": np.average(g["eq_swing"], weights=g["wt"]),
                             "obs_swing_w": np.average(g["obs_swing"], weights=g["wt"])}), include_groups=False)
    per_rep["out_of_zone_gap"] = per_rep["eq_out_of_zone_w"] - per_rep["obs_out_of_zone_w"]
    summ = per_rep.quantile([0.05, 0.5, 0.95]).T.rename(columns={0.05: "p05", 0.5: "p50", 0.95: "p95"})
    summ["reps"] = reps
    return pd.DataFrame(by_count), summ.reset_index(names="quantity")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bootstrap", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    cache, summaries, by_count = {}, [], []
    for v in VARIANTS:
        s, bc = run_variant(v, cfg, cache)
        summaries.append(s)
        by_count.append(bc)
        print(f"{v.name:48s} out-of-zone eq {s['eq_out_of_zone_w']:.3f} obs {s['obs_out_of_zone_w']:.3f} | "
              f"swing eq {s['eq_swing_w']:.3f} obs {s['obs_swing_w']:.3f} | gain B {s['batter_gain_per100']:.2f} "
              f"P {s['pitcher_gain_per100']:.2f} | corr {s['value_corr']:.3f} | saddles {s['counts_with_saddle']}")
    rob, bc = pd.DataFrame(summaries), pd.concat(by_count, ignore_index=True)
    rob.to_csv(TABLES / "robustness.csv", index=False)
    bc.to_csv(TABLES / "robustness_by_count.csv", index=False)
    fl = flags(bc)
    fl.to_csv(TABLES / "robustness_flags.csv", index=False)
    print(f"{len(fl)} flags")
    if not args.skip_bootstrap:
        bcount, bsum = bootstrap(cfg, cfg["bootstrap_reps"])
        bcount.to_csv(TABLES / "bootstrap_by_count.csv", index=False)
        bsum.to_csv(TABLES / "bootstrap_summary.csv", index=False)
        print(bsum.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
