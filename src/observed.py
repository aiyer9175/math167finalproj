"""§4.5: observed behavior (action shares by count) and empirical count values. Never fed to the solver.

Usage: python -m src.observed [--season 2025] [--scheme simple]   (season defaults to config seasons.check)
Writes outputs/tables/observed_by_count.csv and data/interim/pa_{season}.parquet / visits_{season}.parquet.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.estimate import COUNTS, load_actions, terminal_values
from src.labels import INTERIM, TABLES, DropLog, update_table
from src.pull import load_config, pull_season

PA_KEY = ["game_pk", "at_bat_number"]
TERMINAL_EVENTS = {"walk": "walk", "strikeout": "strikeout", "strikeout_double_play": "strikeout",
                   "hit_by_pitch": "hbp"}
PA_KINDS = ["walk", "strikeout", "hbp", "inplay"]
CONTEXT = ["inning", "bat_score", "fld_score", "stand", "p_throws", "batter", "pitcher"]  # first-pitch context, for subsets

log = logging.getLogger("observed")


def count_label(b, s) -> str:
    return f"{int(b)}-{int(s)}"


def observed_mix(df: pd.DataFrame, b_acts: list, p_acts: list) -> pd.DataFrame:
    """Per count: pitches, and the share of each batter action (p_*) and pitcher action (q_*)."""
    rows = []
    for (b, s) in COUNTS:
        c = df[(df["balls"] == b) & (df["strikes"] == s)]
        row = {"count": count_label(b, s), "balls": b, "strikes": s, "n": len(c)}
        row.update({f"p_{a}": (c["b_act"] == a).mean() for a in b_acts})
        row.update({f"q_{a}": (c["p_act"] == a).mean() for a in p_acts})
        rows.append(row)
    return pd.DataFrame(rows)


def pa_outcomes(raw: pd.DataFrame, constants: dict, bip_value: str = "xwoba"):
    """One row per plate appearance that ends in a walk, strikeout, HBP or (non-bunt) ball in play, valued on
    the §2 run scale; plus every count each such PA passed through. Returns (pa, visits, drops_table)."""
    tv = terminal_values(constants)
    cols = PA_KEY + ["pitch_number", "balls", "strikes", "description", "events", "des",
                     "estimated_woba_using_speedangle", "woba_value"] + CONTEXT
    df = raw[[c for c in cols if c in raw.columns]].copy()
    for c in ["balls", "strikes", "estimated_woba_using_speedangle", "woba_value", "inning", "bat_score",
              "fld_score"]:
        if c in df.columns:
            df[c] = df[c].astype("float64")
    df = df.sort_values(PA_KEY + ["pitch_number"])
    desc = df["description"].astype(str)
    des = df["des"].astype(str) if "des" in df.columns else pd.Series("", index=df.index)
    bunt = desc.str.contains("bunt") | ((desc == "hit_into_play") & des.str.contains("bunt", case=False))

    pa = df.groupby(PA_KEY).tail(1).set_index(PA_KEY)
    first = df.groupby(PA_KEY).head(1).set_index(PA_KEY)
    for c in CONTEXT:
        if c in first.columns:
            pa[c] = first[c]  # game state at the start of the PA
    pa["has_bunt"] = bunt.groupby([df[k] for k in PA_KEY]).any()
    kind = pa["events"].map(TERMINAL_EVENTS)
    kind[pa["description"] == "hit_into_play"] = "inplay"
    pa["kind"] = kind

    d = DropLog(pa)
    d.drop("intentional walk", d.df["events"] == "intent_walk")
    d.drop("PA with a bunt attempt", d.df["has_bunt"])
    d.drop("catcher interference", d.df["events"] == "catcher_interf")
    d.drop("no terminal outcome (truncated PA, etc.)", d.df["kind"].isna())
    pa = d.df.copy()

    ip = pa["kind"] == "inplay"
    w = pa["estimated_woba_using_speedangle"] if bip_value == "xwoba" else pa["woba_value"]
    w = w.fillna(pa["woba_value"])
    d.df = pa
    d.drop("ball in play with no xwOBA/woba_value", ip & w.isna())
    pa = d.df.copy()
    pa["value"] = pa["kind"].map({"walk": tv["walk_val"], "strikeout": tv["k_val"], "hbp": tv["hbp_val"]})
    ip = pa["kind"] == "inplay"
    pa.loc[ip, "value"] = (w[pa.index][ip] - constants["lg_woba"]) / constants["woba_scale"]

    visits = df[["game_pk", "at_bat_number", "balls", "strikes"]].drop_duplicates()
    visits = visits[(visits["balls"] <= 3) & (visits["strikes"] <= 2)]
    ctx = [c for c in CONTEXT if c in pa.columns]
    if {"stand", "p_throws"} <= set(ctx):
        pa["same_side"] = pa["stand"] == pa["p_throws"]
        ctx.append("same_side")
    visits = visits.merge(pa[["kind", "value"] + ctx].reset_index(), on=PA_KEY, how="inner")
    return pa.reset_index()[PA_KEY + ["kind", "value"] + ctx], visits, d.table()


def empirical_count_values(visits: pd.DataFrame) -> pd.DataFrame:
    """v_emp(b, s) = mean terminal value over PAs that passed through (b, s), with the share of each ending."""
    g = visits.groupby(["balls", "strikes"])
    out = g["value"].agg(v_emp="mean", n_pa="size").reset_index()
    shares = pd.crosstab([visits["balls"], visits["strikes"]], visits["kind"], normalize="index")
    shares = shares.reindex(columns=PA_KINDS, fill_value=0).add_prefix("emp_").reset_index()
    out = out.merge(shares, on=["balls", "strikes"])
    out.insert(0, "count", [count_label(b, s) for b, s in zip(out["balls"], out["strikes"])])
    return out


def pa_paths(season: int):
    return INTERIM / f"pa_{season}_v3.parquet", INTERIM / f"visits_{season}_v3.parquet"


def build_pa(season: int, cfg: dict):
    """Build (or load) the plate-appearance table for a season."""
    pa_p, vis_p = pa_paths(season)
    if pa_p.exists() and vis_p.exists():
        return pd.read_parquet(pa_p), pd.read_parquet(vis_p)
    pa, visits, drops = pa_outcomes(pull_season(season, cfg), cfg["constants"][season], cfg.get("bip_value", "xwoba"))
    pa.to_parquet(pa_p, index=False)
    visits.to_parquet(vis_p, index=False)
    update_table(TABLES / "drops_log.csv", drops.assign(step="PA: " + drops["step"]),
                 {"season": season, "variant": "plate_appearances"})
    return pa, visits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int)
    ap.add_argument("--scheme")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    season = args.season or cfg["seasons"]["check"]
    scheme = args.scheme or cfg["actions"]
    df, b_acts, p_acts, _ = load_actions(season, cfg, scheme)
    obs = observed_mix(df, b_acts, p_acts)
    _, visits = build_pa(season, cfg)
    obs = obs.merge(empirical_count_values(visits), on=["count", "balls", "strikes"])
    suffix = "" if scheme == cfg["actions"] and season == cfg["seasons"]["check"] else f"_{season}_{scheme}"
    obs.to_csv(TABLES / f"observed_by_count{suffix}.csv", index=False)
    print(obs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
