"""Type-vs-type games: classify players from one season's behavior, then solve a full 12-count game for every
batter type x pitcher type pairing on the next season's pitches (DECISIONS.md #25).

Batters (4 types): chase rate (swing% on out-of-zone pitches) x zone swing rate, median splits.
Pitchers (8 types): zone rate x whiff rate (whiffs per swing) x arsenal size (pitch types used >= 5%).

Usage: python -m src.matchups
Writes types_batters.csv, types_pitchers.csv, type_definitions.csv, type_games_by_count.csv and
type_games.csv to outputs/tables/.
"""
from __future__ import annotations

import logging
import re
import multiprocessing as mp
import warnings

import numpy as np
import pandas as pd

from count_game import all_equilibria_table
from src.compare import evaluate
from src.estimate import COUNTS, estimate_params, load_actions
from src.labels import INTERIM, TABLES
from src.observed import build_pa, count_label
from src.pull import load_config, pull_season
from src.reading import calibrated_p, count_rows, observed as read_observed, solve_reading_game
from src.solve import solve

TYPE_SEASON, GAME_SEASON = 2025, 2026
MIN_PITCHES_BATTER = 1000    # pitches seen in the type season (about 250 plate appearances)
MIN_PITCHES_PITCHER = 750    # pitches thrown in the type season (a full-time reliever clears this)
ARSENAL_MIN_SHARE = 0.05     # a pitch type counts toward arsenal size if used at least this often
LARGE_ARSENAL = 4            # 4+ pitch types = large arsenal; 2-3 = small
N_EXAMPLES = 5
CLEAR_MARGIN = 0.10          # an example player sits outside the 40th-60th percentile on every split, in both seasons
TYPE_BOOT_REPS = 100
MIN_TYPE_PLAYERS = 15        # a pitcher type with fewer players is merged with its other-arsenal sibling

BATTER_NAMES = {(False, False): "patient (low chase, low zone swing)",
                (False, True): "selective attacker (low chase, high zone swing)",
                (True, True): "free swinger (high chase, high zone swing)",
                (True, False): "chaser, passive in zone (high chase, low zone swing)"}

log = logging.getLogger("matchups")


def pitcher_name(zone_hi: bool, whiff_hi: bool, large: bool) -> str:
    return (f"{'strike-thrower' if zone_hi else 'edge/out-of-zone'}, "
            f"{'misses bats' if whiff_hi else 'pitches to contact'}, "
            f"{'4+ pitches' if large else '2-3 pitches'}")


def batter_types(df: pd.DataFrame) -> pd.DataFrame:
    """df: one season's pitches with b_act/p_act (simple scheme)."""
    g = df.groupby("batter")
    t = pd.DataFrame({"pitches": g.size(),
                      "chase_rate": df[df["p_act"] == "chase"].groupby("batter")["swing"].mean(),
                      "zone_swing_rate": df[df["p_act"] == "zone"].groupby("batter")["swing"].mean()})
    t = t[t["pitches"] >= MIN_PITCHES_BATTER].copy()
    t["chase_pct"], t["zone_swing_pct"] = t["chase_rate"].rank(pct=True), t["zone_swing_rate"].rank(pct=True)
    t["high_chase"] = t["chase_rate"] > t["chase_rate"].median()
    t["high_zone_swing"] = t["zone_swing_rate"] > t["zone_swing_rate"].median()
    t["type"] = [BATTER_NAMES[(c, z)] for c, z in zip(t["high_chase"], t["high_zone_swing"])]
    return t.reset_index()


def pitcher_types(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("pitcher")
    swings = df[df["swing"]]
    usage = df.groupby(["pitcher", "pitch_type"]).size() / g.size()
    # Role: an appearance is a start when the pitcher's first pitch of the game came in the 1st inning.
    first = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).groupby(["pitcher", "game_pk"])["inning"].first()
    t = pd.DataFrame({"pitches": g.size(),
                      "zone_rate": (df["p_act"] == "zone").groupby(df["pitcher"]).mean(),
                      "whiff_rate": (swings["outcome"] == "whiff").groupby(swings["pitcher"]).mean(),
                      "arsenal_size": (usage >= ARSENAL_MIN_SHARE).groupby("pitcher").sum(),
                      "appearances": first.groupby("pitcher").size(),
                      "starts": (first == 1).groupby("pitcher").sum()})
    t = t[t["pitches"] >= MIN_PITCHES_PITCHER].copy()
    t["starter_share"] = t["starts"] / t["appearances"]
    t["zone_pct"], t["whiff_pct"] = t["zone_rate"].rank(pct=True), t["whiff_rate"].rank(pct=True)
    t["role"] = np.where(t["starter_share"] >= 0.5, "starter", "reliever")
    t["high_zone"] = t["zone_rate"] > t["zone_rate"].median()
    t["high_whiff"] = t["whiff_rate"] > t["whiff_rate"].median()
    t["large_arsenal"] = t["arsenal_size"] >= LARGE_ARSENAL
    t["type"] = [pitcher_name(*k) for k in zip(t["high_zone"], t["high_whiff"], t["large_arsenal"])]
    sizes = t["type"].value_counts()
    for typ in sizes[sizes < MIN_TYPE_PLAYERS].index:
        merged = typ.rsplit(", ", 1)[0] + ", any arsenal"
        log.info("merging thin pitcher type %r (%d players) with its sibling -> %r", typ, sizes[typ], merged)
        t.loc[t["type"].str.startswith(typ.rsplit(", ", 1)[0] + ","), "type"] = merged
    return t.reset_index()


def title_name(s: str) -> str:
    """Chadwick stores lowercase names; title-case them, keeping McX capitalized (mccutchen -> McCutchen)."""
    s = re.sub(r"\bMc([a-z])", lambda m: "Mc" + m.group(1).upper(), str(s).title())
    return re.sub(r"\b([B-DF-HJ-NP-TV-Z][b-df-hj-np-tv-z])\b", lambda m: m.group(1).upper(), s)  # Tj -> TJ


def player_names(cfg: dict, batter_ids, pitcher_ids) -> dict:
    """MLBAM id -> 'First Last'. Pitchers from Statcast's player_name; batters from the Chadwick register."""
    path = INTERIM / "player_names.parquet"
    if path.exists():
        names = pd.read_parquet(path)
    else:
        raw = pull_season(TYPE_SEASON, cfg)[["pitcher", "player_name"]].drop_duplicates("pitcher")
        last_first = raw["player_name"].astype(str).str.split(", ", n=1)
        p = pd.DataFrame({"id": raw["pitcher"].astype(int), "name": [f"{x[1]} {x[0]}" if len(x) == 2 else x[0]
                                                                     for x in last_first]})
        from pybaseball import playerid_reverse_lookup
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = playerid_reverse_lookup([int(i) for i in batter_ids], key_type="mlbam")
        b = pd.DataFrame({"id": b["key_mlbam"].astype(int),
                          "name": [title_name(f) + " " + title_name(l) for f, l in zip(b["name_first"], b["name_last"])]})
        names = pd.concat([p, b]).drop_duplicates("id")
        names.to_parquet(path, index=False)
    m = dict(zip(names["id"], names["name"]))
    return {int(i): m.get(int(i), str(int(i))) for i in list(batter_ids) + list(pitcher_ids)}


SPLIT_PCTS = {"batter": ["chase_pct", "zone_swing_pct"], "pitcher": ["zone_pct", "whiff_pct"]}


def add_next_season(t: pd.DataFrame, nxt: pd.DataFrame, side: str) -> pd.DataFrame:
    """Classify the same players in the game season by the same rule (that season's medians) and mark who keeps
    their type and who sits clearly away from every median split in both seasons."""
    pcts = SPLIT_PCTS[side]
    cols = ["type"] + (["large_arsenal"] if side == "pitcher" else []) + pcts
    t = t.join(nxt.set_index(side)[cols].add_suffix("_next"), on=side)
    if side == "batter":
        same = t["type"] == t["type_next"]
    else:  # same zone and whiff halves; arsenal must match unless the type was merged across arsenal sizes
        prefix = lambda x: x.str.rsplit(", ", n=1).str[0]
        same = (prefix(t["type"]) == prefix(t["type_next"])) & (
            t["type"].str.endswith("any arsenal") | (t["large_arsenal"] == t["large_arsenal_next"]))
    t["in_next_season"] = t["type_next"].notna()
    t["same_type_next"] = same & t["in_next_season"]
    clear = lambda c: (t[c] - 0.5).abs() >= CLEAR_MARGIN
    t["clear_both_seasons"] = np.logical_and.reduce([clear(c) & clear(c + "_next") for c in pcts])
    return t


def stability(bt: pd.DataFrame, pt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for side, t in (("batter", bt), ("pitcher", pt)):
        both = t[t["in_next_season"]]
        rows.append({"side": side, "players": len(t), "players_both_seasons": len(both),
                     "same_type_share": both["same_type_next"].mean(),
                     "stable_and_clear": int((both["same_type_next"] & both["clear_both_seasons"]).sum()),
                     **{f"same_half_{c[:-4]}": ((both[c] > 0.5) == (both[c + "_next"] > 0.5)).mean()
                        for c in SPLIT_PCTS[side]}})
    return pd.DataFrame(rows)


def examples(g: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Most-used players who keep the type in the game season and sit clearly inside it in both seasons; topped up
    with players who merely keep the type if there are too few."""
    keep = g[g["same_type_next"]]
    pick = keep[keep["clear_both_seasons"]].nlargest(N_EXAMPLES, "pitches")
    if len(pick) == N_EXAMPLES:
        return pick, "stable and clear"
    rest = keep.drop(pick.index).nlargest(N_EXAMPLES - len(pick), "pitches")
    return pd.concat([pick, rest]), f"stable and clear ({len(pick)}), topped up with stable"


def definitions(bt: pd.DataFrame, pt: pd.DataFrame, names: dict) -> pd.DataFrame:
    rows = []
    for side, t, feats in [("batter", bt, ["chase_rate", "zone_swing_rate"]),
                           ("pitcher", pt, ["zone_rate", "whiff_rate", "arsenal_size", "starter_share"])]:
        for typ, g in t.groupby("type"):
            top, rule = examples(g)
            both = g[g["in_next_season"]]
            row = {"side": side, "type": typ, "players": len(g), "pitches": int(g["pitches"].sum()),
                   "examples": "; ".join(names[i] for i in top[side]), "examples_rule": rule,
                   "players_both_seasons": len(both), "same_type_share": both["same_type_next"].mean()}
            row.update({f"mean_{f}": g[f].mean() for f in feats})
            if side == "pitcher":
                row["starters"] = int((g["role"] == "starter").sum())
            rows.append(row)
    return pd.DataFrame(rows)


def solve_pairings(cfg: dict, bt: pd.DataFrame, pt: pd.DataFrame):
    df, b_acts, p_acts, _ = load_actions(GAME_SEASON, cfg)
    visits = build_pa(GAME_SEASON, cfg)[1]
    bmap, pmap = dict(zip(bt["batter"], bt["type"])), dict(zip(pt["pitcher"], pt["type"]))
    df = df.assign(btype=df["batter"].map(bmap), ptype=df["pitcher"].map(pmap)).dropna(subset=["btype", "ptype"])
    visits = visits.assign(btype=visits["batter"].map(bmap), ptype=visits["pitcher"].map(pmap))
    const = cfg["constants"][GAME_SEASON]
    p_star = calibrated_p()  # the league's read accuracy, applied to every type (no per-type p)
    by_count, summary = [], []
    for (bty, pty), g in df.groupby(["btype", "ptype"]):
        params = estimate_params(g, const, b_acts, p_acts, cfg["shrink_k"])
        out = evaluate(params, g, visits[(visits["btype"] == bty) & (visits["ptype"] == pty)])
        sol, mc = out["sol"], out["mix_comparison"]
        eq_all = all_equilibria_table(sol)
        for st in COUNTS:
            c = count_label(*st)
            o = mc[mc["count"] == c].set_index(["player", "action"])
            by_count.append({"batter_type": bty, "pitcher_type": pty, "count": c, "n": int(o["n_pitches"].iloc[0]),
                             "value": sol.value[st], "eq_swing": sol.p[st][1], "obs_swing": o.loc[("batter", "swing"), "observed"],
                             "eq_chase": sol.q[st][1], "obs_chase": o.loc[("pitcher", "chase"), "observed"],
                             **{f"m_{ba}_{pa}": sol.matrix[st][i, j] for i, ba in enumerate(b_acts)
                                for j, pa in enumerate(p_acts)}})
        read = {}
        if p_star is not None:
            rt = count_rows(params, solve_reading_game(params, p_star), read_observed(g), p_star).set_index("count")
            cols = ["value", "m_take_zone", "m_take_chase", "m_swing_zone", "m_swing_chase", "eq_chase", "s_Z", "s_C",
                    "eq_swing_zone", "obs_swing_zone", "eq_swing_chase", "obs_swing_chase", "batter_gain_per100",
                    "pitcher_gain_per100"]
            for row in by_count[-12:]:
                row.update({f"read_{k}": rt.loc[row["count"], k] for k in cols})
            w_read = rt["n"] / rt["n"].sum()
            read = {"value_0_0_read": rt.loc["0-0", "value"], "eq_chase_w_read": (w_read * rt["eq_chase"]).sum(),
                    "batter_gain_per100_read": (w_read * rt["batter_gain_per100"]).sum(),
                    "pitcher_gain_per100_read": (w_read * rt["pitcher_gain_per100"]).sum()}
        bc = pd.DataFrame(by_count[-12:])
        w = bc["n"] / bc["n"].sum()
        ex = out["exploitability"].set_index("count").loc["pitch-weighted"]
        pr = out["predicted_rates"].set_index(["count", "ending"])
        summary.append({"batter_type": bty, "pitcher_type": pty, "pitches": len(g),
                        "batters": g["batter"].nunique(), "pitchers": g["pitcher"].nunique(),
                        "value_0_0": sol.value[(0, 0)], "eq_swing_w": (w * bc["eq_swing"]).sum(),
                        "obs_swing_w": (w * bc["obs_swing"]).sum(), "eq_chase_w": (w * bc["eq_chase"]).sum(),
                        "obs_chase_w": (w * bc["obs_chase"]).sum(),
                        "batter_gain_per100": ex["batter_gain_per100"], "pitcher_gain_per100": ex["pitcher_gain_per100"],
                        "value_corr": out["value_stats"]["correlation"],
                        "actual_k_rate": pr.loc[("0-0", "strikeout"), "actual"],
                        "actual_bb_rate": pr.loc[("0-0", "walk"), "actual"],
                        "unique_counts": int(eq_all.groupby("count")["count_unique"].first().sum()),
                        "counts_with_saddle": int((eq_all.groupby("count")["saddle_points"].first().map(len) > 0).sum()),
                        **read})
        log.info("%s vs %s: %d pitches, v(0-0) %+.3f", bty, pty, len(g), sol.value[(0, 0)])
    return pd.DataFrame(by_count), pd.DataFrame(summary)


_BOOT = {}


def _boot_init(groups, n_games, const, b_acts, p_acts, k, seed, p_star):
    _BOOT.update(groups=groups, n_games=n_games, const=const, b_acts=b_acts, p_acts=p_acts, k=k, seed=seed, p_star=p_star)


def _boot_rep(r: int) -> list[dict]:
    B = _BOOT
    rng = np.random.default_rng(B["seed"] + r)
    mult = np.bincount(rng.integers(0, B["n_games"], B["n_games"]), minlength=B["n_games"])
    rows = []
    for (bty, pty), (g, game_idx) in B["groups"].items():
        params = estimate_params(g, B["const"], B["b_acts"], B["p_acts"], B["k"], weights=mult[game_idx])
        row = {"rep": r, "batter_type": bty, "pitcher_type": pty, "value_0_0": solve(params).value[(0, 0)]}
        if B["p_star"] is not None:
            row["value_0_0_read"] = solve_reading_game(params, B["p_star"])[(0, 0)]["value"]
        rows.append(row)
    return rows


def bootstrap_values(cfg: dict, bt: pd.DataFrame, pt: pd.DataFrame, reps: int, workers: int = 4) -> pd.DataFrame:
    """90% intervals for each pairing's 0-0 value, resampling 2026 games (same games across all pairings)."""
    df, b_acts, p_acts, _ = load_actions(GAME_SEASON, cfg)
    bmap, pmap = dict(zip(bt["batter"], bt["type"])), dict(zip(pt["pitcher"], pt["type"]))
    df = df.assign(btype=df["batter"].map(bmap), ptype=df["pitcher"].map(pmap)).dropna(subset=["btype", "ptype"])
    games, idx = np.unique(df["game_pk"].to_numpy(), return_inverse=True)
    df = df.assign(game_idx=idx)
    groups = {k: (g, g["game_idx"].to_numpy()) for k, g in df.groupby(["btype", "ptype"])}
    init = (groups, len(games), cfg["constants"][GAME_SEASON], b_acts, p_acts, cfg["shrink_k"], cfg["seed"], calibrated_p())
    with mp.get_context("fork").Pool(workers, initializer=_boot_init, initargs=init) as pool:
        long = pd.DataFrame([row for rows in pool.map(_boot_rep, range(reps)) for row in rows])
    out = []
    for col in [c for c in ("value_0_0", "value_0_0_read") if c in long]:
        q = long.groupby(["batter_type", "pitcher_type"])[col].quantile([0.05, 0.95]).unstack()
        out.append(q.rename(columns={0.05: f"{col}_p05", 0.95: f"{col}_p95"}))
    return pd.concat(out, axis=1).reset_index()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    df, *_ = load_actions(TYPE_SEASON, cfg)
    nxt, *_ = load_actions(GAME_SEASON, cfg)
    bt = add_next_season(batter_types(df), batter_types(nxt), "batter")
    pt = add_next_season(pitcher_types(df), pitcher_types(nxt), "pitcher")
    names = player_names(cfg, bt["batter"], pt["pitcher"])
    bt.insert(1, "name", bt["batter"].map(names))
    pt.insert(1, "name", pt["pitcher"].map(names))
    bt.to_csv(TABLES / "types_batters.csv", index=False)
    pt.to_csv(TABLES / "types_pitchers.csv", index=False)
    defs = definitions(bt, pt, names)
    defs.to_csv(TABLES / "type_definitions.csv", index=False)
    stab = stability(bt, pt)
    stab.to_csv(TABLES / "type_stability.csv", index=False)
    print(stab.round(3).to_string(index=False))
    print(defs[["side", "type", "players", "same_type_share", "examples_rule", "examples"]].to_string(index=False))
    by_count, summary = solve_pairings(cfg, bt, pt)
    summary = summary.merge(bootstrap_values(cfg, bt, pt, TYPE_BOOT_REPS), on=["batter_type", "pitcher_type"])
    by_count.to_csv(TABLES / "type_games_by_count.csv", index=False)
    summary.to_csv(TABLES / "type_games.csv", index=False)
    print(summary.shape)
    print(summary.head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
