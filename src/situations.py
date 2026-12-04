"""§4.11: the count game inside a fixed base-out state, with RE24 terminal payoffs.

1. RE24 from data: RE(outs, runners) = mean runs from a PA's start to the end of its half-inning. Bottom halves of
   the 9th inning and later are excluded (walk-offs can end them before 3 outs).
2. Each PA's payoff = RE(state at the next PA of the half-inning, or 0 at the end) + runs scored during the PA
   - RE(state at its first pitch). Runner moves between pitches (steals, wild pitches) fall inside the PA.
3. For a situation, terminal values = mean payoff of PAs starting there that end in a walk / strikeout / HBP; in-play
   values = mean payoff of balls in play by (count, action pair), shrunk toward that situation's pair mean pooled
   over counts. Outcome probabilities reuse the league-wide estimates (§4.3).

4. Observed play in each situation (swing and chase shares, swings on zone / chase pitches) next to the equilibrium,
   both blind (the main model) and at the calibrated read accuracy p* from src.reading, if that has been run.

Usage: python -m src.situations
Writes re24.csv, situations_terminal_values.csv, situations_equilibria.csv, situations_observed.csv to outputs/tables/.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from count_game import OUTCOMES, all_equilibria_table, solve_count_game, solved_count_game_is_consistent
from src.estimate import COUNTS, default_variant, load_actions, params_path
from src.labels import TABLES
from src.observed import PA_KEY, TERMINAL_EVENTS
from src.pull import load_config, pull_season
from src.reading import observed, solve_reading_game

RUNNERS = ["---", "1--", "-2-", "12-", "--3", "1-3", "-23", "123"]
SITUATIONS = {
    "all states (reference)": lambda o, r: o >= 0,
    "bases empty, 0 out": lambda o, r: (o == 0) & (r == "---"),
    "runner on 3rd, <2 out": lambda o, r: (o < 2) & (r == "--3"),
    "bases loaded, 2 out": lambda o, r: (o == 2) & (r == "123"),
    "runner on 1st, <2 out": lambda o, r: (o < 2) & (r == "1--"),
}


def runner_code(df: pd.DataFrame) -> pd.Series:
    return (np.where(df["on_1b"].notna(), "1", "-") + np.where(df["on_2b"].notna(), "2", "-")
            + np.where(df["on_3b"].notna(), "3", "-"))


def plate_appearances(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per PA: start state, runs during the PA, next state in the half-inning, and how it ended."""
    cols = PA_KEY + ["pitch_number", "inning", "inning_topbot", "outs_when_up", "on_1b", "on_2b", "on_3b",
                     "bat_score", "post_bat_score", "events", "description", "des"]
    df = raw[cols].copy()
    for c in ["inning", "outs_when_up", "bat_score", "post_bat_score", "on_1b", "on_2b", "on_3b"]:
        df[c] = df[c].astype("float64")
    df = df.sort_values(PA_KEY + ["pitch_number"])
    g = df.groupby(PA_KEY)
    first, last = g.head(1).set_index(PA_KEY), g.tail(1).set_index(PA_KEY)
    pa = pd.DataFrame({"inning": first["inning"], "half": first["inning_topbot"],
                       "outs": first["outs_when_up"].astype(int), "runners": runner_code(first),
                       "score_start": first["bat_score"], "score_end": last["post_bat_score"],
                       "events": last["events"], "description": last["description"]}).reset_index()
    pa = pa.sort_values(["game_pk", "inning", "half", "at_bat_number"])
    hi = ["game_pk", "inning", "half"]
    pa["runs"] = pa["score_end"] - pa["score_start"]
    nxt = pa.groupby(hi)[["outs", "runners"]].shift(-1)
    pa["next_outs"], pa["next_runners"] = nxt["outs"], nxt["runners"]
    pa["half_runs_to_end"] = pa.groupby(hi)["score_end"].transform("max") - pa["score_start"]
    pa["walkoff_half"] = (pa["half"] == "Bot") & (pa["inning"] >= 9)
    kind = pa["events"].map(TERMINAL_EVENTS)
    kind[pa["description"] == "hit_into_play"] = "inplay"
    pa["kind"] = kind
    return pa


def re24(pa: pd.DataFrame) -> pd.DataFrame:
    full = pa[~pa["walkoff_half"]]
    t = full.groupby(["outs", "runners"])["half_runs_to_end"].agg(re="mean", n="size").reset_index()
    return t


def add_payoffs(pa: pd.DataFrame, re: pd.DataFrame) -> pd.DataFrame:
    r = re.set_index(["outs", "runners"])["re"]
    before = r.reindex(pd.MultiIndex.from_arrays([pa["outs"], pa["runners"]])).to_numpy()
    nxt_idx = pd.MultiIndex.from_arrays([pa["next_outs"].fillna(-1).astype(int), pa["next_runners"].fillna("")])
    after = np.where(pa["next_outs"].isna(), 0.0, r.reindex(nxt_idx).to_numpy())
    return pa.assign(re_before=before, re_after=after, payoff=after + pa["runs"].to_numpy() - before)


def re24_checks(re: pd.DataFrame) -> dict:
    r = re.set_index(["outs", "runners"])["re"]
    more_outs = all(r[(o, x)] > r[(o + 1, x)] for o in (0, 1) for x in RUNNERS)
    sub = lambda a, b: all(c == "-" or c == d for c, d in zip(a, b))  # a's runners are a subset of b's
    more_runners = all(r[(o, a)] < r[(o, b)] for o in range(3) for a in RUNNERS for b in RUNNERS if a != b and sub(a, b))
    return {"more_outs_lower": more_outs, "adding_runner_higher": more_runners}


def forced_walk(outs: int, runners: str, r: pd.Series) -> float:
    """RE24-formula walk value: runners advance only when forced, plus a run if the bases were loaded."""
    on1, on2, on3 = (c != "-" for c in runners)
    new = ("1", "2" if on1 or on2 else "-", "3" if on3 or (on1 and on2) else "-")
    return r[(outs, "".join(new))] + float(on1 and on2 and on3) - r[(outs, runners)]


def situation_params(params: dict, pitches: pd.DataFrame, pa_sit: pd.DataFrame, shrink_k: float) -> tuple[dict, dict]:
    """Swap the league terminal values for situation-specific ones; probabilities stay league-wide."""
    ends = pa_sit.groupby("kind")["payoff"].agg(["mean", "size"])
    tv = {"walk_val": ends.loc["walk", "mean"], "k_val": ends.loc["strikeout", "mean"],
          "hbp_val": ends.loc["hbp", "mean"] if "hbp" in ends.index else ends.loc["walk", "mean"]}
    b_acts, p_acts = params["batter_actions"], params["pitcher_actions"]
    ip = pitches[pitches["outcome"] == "inplay"]
    overall = ip["payoff"].mean()
    pair = ip.groupby(["b_act", "p_act"])["payoff"].agg(["sum", "size"])
    inplay_val = {}
    for (b, s) in COUNTS:
        c = ip[(ip["balls"] == b) & (ip["strikes"] == s)].groupby(["b_act", "p_act"])["payoff"].agg(["sum", "size"])
        m = np.full((len(b_acts), len(p_acts)), np.nan)
        for i, ba in enumerate(b_acts):
            for j, pa_ in enumerate(p_acts):
                ps, pn = pair.loc[(ba, pa_)] if (ba, pa_) in pair.index else (0.0, 0)
                target = (ps + shrink_k * overall) / (pn + shrink_k)
                cs, cn = c.loc[(ba, pa_)] if (ba, pa_) in c.index else (0.0, 0)
                m[i, j] = (cs + shrink_k * target) / (cn + shrink_k)
        inplay_val[(b, s)] = np.where(params["probs"][(b, s)][..., OUTCOMES.index("inplay")] > 0, m, np.nan)
    sizes = {f"n_{k}": int(v) for k, v in ends["size"].items()}
    return {**params, **tv, "inplay_val": inplay_val}, {**tv, **sizes, "n_bip_pitches": len(ip)}


def run(cfg: dict):
    season = cfg["seasons"]["estimate"]
    variant = default_variant(cfg)
    with open(params_path(season, variant), "rb") as f:
        params = pickle.load(f)
    pa = plate_appearances(pull_season(season, cfg))
    re = re24(pa)
    pa = add_payoffs(pa, re)
    checks = re24_checks(re)
    r = re.set_index(["outs", "runners"])["re"]
    pitches, *_ = load_actions(season, cfg)
    pitches = pitches.merge(pa[PA_KEY + ["outs", "runners", "payoff"]], on=PA_KEY, how="inner")

    cal = TABLES / "reading_calibration.csv"
    p_star = (pd.read_csv(cal).set_index("calibration").filter(like="calibrated p*", axis=0)["p"].iloc[0]
              if cal.exists() else None)
    tv_rows, eq_rows, obs_rows = [], [], []
    for name, sel in SITUATIONS.items():
        pa_sit = pa[sel(pa["outs"], pa["runners"]) & pa["kind"].notna()]
        p_sit = pitches[sel(pitches["outs"], pitches["runners"])]
        sp, tv = situation_params(params, p_sit, pa_sit, cfg["shrink_k"])
        sol = solve_count_game(sp["probs"], sp["inplay_val"], sp["walk_val"], sp["k_val"], sp["hbp_val"],
                               batter_actions=sp["batter_actions"], pitcher_actions=sp["pitcher_actions"])
        assert solved_count_game_is_consistent(sol)
        states = pa_sit.groupby(["outs", "runners"]).size()
        walk_formula = np.average([forced_walk(o, x, r) for o, x in states.index], weights=states.to_numpy())
        tv_rows.append({"situation": name, **tv, "walk_val_re24_formula": walk_formula,
                        "n_pa": len(pa_sit), "n_pitches": len(p_sit)})
        alleq = all_equilibria_table(sol)
        eq_rows.append(alleq.assign(situation=name))
        o = observed(p_sit).assign(situation=name)
        o["eq_swing"] = [sol.p[st][1] for st in COUNTS]
        o["eq_chase"] = [sol.q[st][1] for st in COUNTS]
        if p_star is not None:
            rd = solve_reading_game(sp, p_star)
            o["p_star"] = p_star
            for k in ["swing", "swing_zone", "swing_chase"]:
                o[f"read_{k}"] = [rd[st][k] for st in COUNTS]
            o["read_chase"] = [rd[st]["q_chase"] for st in COUNTS]
        obs_rows.append(o)
    tv = pd.DataFrame(tv_rows)
    eq = pd.concat(eq_rows, ignore_index=True)
    obs = pd.concat(obs_rows, ignore_index=True)
    return re, tv, eq, obs, checks


def main():
    cfg = load_config()
    re, tv, eq, obs, checks = run(cfg)
    re.to_csv(TABLES / "re24.csv", index=False)
    tv.to_csv(TABLES / "situations_terminal_values.csv", index=False)
    eq.to_csv(TABLES / "situations_equilibria.csv", index=False)
    obs.to_csv(TABLES / "situations_observed.csv", index=False)
    print(re.pivot(index="runners", columns="outs", values="re").reindex(RUNNERS).round(3).to_string())
    print(checks)
    print(tv.round(3).to_string(index=False))
    sel = eq[eq["count"].isin(["0-0", "1-2", "3-1"]) & eq["action"].isin(["swing", "chase"])]
    print(sel.pivot_table(index=["count", "action"], columns="situation", values="lp_prob").round(3).to_string())
    print(obs.shape)
    print(obs[obs["count"].str.startswith("3")].head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
