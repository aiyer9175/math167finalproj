"""§4.2: clean the raw pitches and label each with count, batter action, pitcher action and outcome.

Every kept pitch gets: count, swing flag, pitch group, zone, outcome, and a bat-speed swing label (`speed_act`,
used only by the detailed scheme). `apply_scheme` then maps these to the batter/pitcher actions of one of
SCHEMES (see DECISIONS.md #18):
    simple        take/swing x zone/chase                          (main model)
    fb_secondary  take/swing x FB_zone/SEC_zone/chase              (variant)
    waste         take/swing x zone/chase/waste                    (robustness; DECISIONS.md #10)
    detailed      take/controlled/max x FB_zone/BR_zone/OS_zone/chase (original spec model; extension)

Usage: python -m src.labels --season 2025 [--split median|terciles|sd]
Writes data/interim/labeled_{season}_{split}.parquet, and updates
outputs/tables/drops_log.csv and outputs/tables/bat_speed_missingness.csv.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.pull import ROOT, load_config, pull_season

INTERIM = ROOT / "data" / "interim"
TABLES = ROOT / "outputs" / "tables"

PITCH_GROUPS = {
    "FB": {"FF", "SI", "FC"},
    "BR": {"SL", "ST", "CU", "KC", "SV"},
    "OS": {"CH", "FS", "FO", "SC"},
}
P_ACTS = ["FB_zone", "BR_zone", "OS_zone", "chase"]
B_ACTS = {
    "median": ["take", "controlled", "max"],
    "terciles": ["take", "low", "mid", "high"],
    "sd": ["take", "controlled", "normal", "max"],
}
SCHEMES = {
    "simple": (["take", "swing"], ["zone", "chase"]),
    "fb_secondary": (["take", "swing"], ["FB_zone", "SEC_zone", "chase"]),
    "waste": (["take", "swing"], ["zone", "chase", "waste"]),
    "detailed": (None, P_ACTS),  # batter actions depend on the bat-speed split
}
SWINGS = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play"}
OUTCOME_MAP = {
    "ball": "ball", "blocked_ball": "ball",
    "called_strike": "cstrike",
    "swinging_strike": "whiff", "swinging_strike_blocked": "whiff", "foul_tip": "whiff",
    "foul": "foul",
    "hit_into_play": "inplay",
    "hit_by_pitch": "hbp",
}
MAX_UNMAPPED_SHARE = 0.001

KEEP_COLS = [
    "game_pk", "game_date", "at_bat_number", "pitch_number", "batter", "pitcher", "stand", "p_throws",
    "balls", "strikes", "inning", "outs_when_up", "on_1b", "on_2b", "on_3b", "bat_score", "fld_score",
    "post_bat_score", "pitch_type", "zone", "plate_x", "plate_z", "sz_top", "sz_bot", "description", "events",
    "bat_speed", "swing_length", "launch_speed", "launch_angle", "estimated_woba_using_speedangle",
    "woba_value", "woba_denom", "delta_run_exp",
]

log = logging.getLogger("labels")


class DropLog:
    """Applies filters in order and records how many rows each one removed (guardrail 5)."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.rows = [{"step": "start", "n_dropped": 0, "n_remaining": len(df)}]

    def drop(self, step: str, mask: pd.Series):
        mask = mask.fillna(False).astype(bool)
        self.df = self.df[~mask]
        self.rows.append({"step": step, "n_dropped": int(mask.sum()), "n_remaining": len(self.df)})

    def table(self) -> pd.DataFrame:
        t = pd.DataFrame(self.rows)
        t["share_of_start"] = t["n_dropped"] / self.rows[0]["n_remaining"]
        return t


def pitch_group(pitch_type: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=pitch_type.index, dtype="object")
    for g, types in PITCH_GROUPS.items():
        out[pitch_type.isin(types)] = g
    return out


def pitcher_action(group: pd.Series, zone: pd.Series) -> pd.Series:
    """`{group}_zone` for Statcast zones 1-9, `chase` for 11-14."""
    return pd.Series(np.where(zone <= 9, group.astype(str) + "_zone", "chase"), index=group.index)


def bat_speed_reference(swings: pd.DataFrame, split: str, min_swings: int) -> pd.DataFrame:
    """Per-batter reference statistics over swings with non-missing bat speed.

    Batters with fewer than `min_swings` such swings get the league values. Columns depend on `split`:
    median -> med; terciles -> t1, t2; sd -> mean, sd.
    """
    bs = swings.dropna(subset=["bat_speed"])
    g = bs.groupby("batter")["bat_speed"]
    league = bs["bat_speed"]
    if split == "median":
        ref, lg = g.median().to_frame("med"), {"med": league.median()}
    elif split == "terciles":
        ref = pd.DataFrame({"t1": g.quantile(1 / 3), "t2": g.quantile(2 / 3)})
        lg = {"t1": league.quantile(1 / 3), "t2": league.quantile(2 / 3)}
    elif split == "sd":
        ref, lg = pd.DataFrame({"mean": g.mean(), "sd": g.std()}), {"mean": league.mean(), "sd": league.std()}
    else:
        raise ValueError(f"unknown bat_speed_split {split!r}")
    ref["n_swings"] = g.size()
    few = ref["n_swings"] < min_swings
    for c, val in lg.items():
        ref.loc[few, c] = val
    ref["league_ref"] = few
    return ref


def swing_action(bat_speed: pd.Series, ref: pd.DataFrame, split: str) -> pd.Series:
    """Swing label relative to the batter's reference (`ref` already aligned to the rows)."""
    if split == "median":
        return pd.Series(np.where(bat_speed >= ref["med"], "max", "controlled"), index=bat_speed.index)
    if split == "terciles":
        return pd.Series(np.select([bat_speed < ref["t1"], bat_speed < ref["t2"]], ["low", "mid"], "high"),
                         index=bat_speed.index)
    z = (bat_speed - ref["mean"]) / ref["sd"]
    return pd.Series(np.select([z < -0.5, z > 0.5], ["controlled", "max"], "normal"), index=bat_speed.index)


def bat_speed_missingness(swings: pd.DataFrame) -> pd.DataFrame:
    """Share of swings with missing bat speed, by count, pitch group and description (long format)."""
    s = swings.assign(missing=swings["bat_speed"].isna(),
                      count=swings["balls"].astype(int).astype(str) + "-" + swings["strikes"].astype(int).astype(str))
    parts = []
    for dim in ["count", "pitch_group", "description"]:
        t = s.groupby(dim)["missing"].agg(swings="size", missing="sum").reset_index()
        parts.append(t.rename(columns={dim: "level"}).assign(dimension=dim))
    t = pd.concat(parts, ignore_index=True)
    t["share_missing"] = t["missing"] / t["swings"]
    return t[["dimension", "level", "swings", "missing", "share_missing"]]


def label_pitches(raw: pd.DataFrame, split: str = "median", min_batter_swings: int = 100):
    """Clean and label one season. Returns (labeled, drops_table, missingness_table)."""
    raw = raw[[c for c in KEEP_COLS if c in raw.columns] + (["des"] if "des" in raw.columns else [])].copy()
    for c in raw.columns:  # Statcast comes with nullable dtypes (pd.NA); plain floats keep comparisons simple
        if pd.api.types.is_numeric_dtype(raw[c]) and pd.api.types.is_extension_array_dtype(raw[c]):
            raw[c] = raw[c].astype("float64")
    d = DropLog(raw)
    desc = d.df["description"].astype(str)
    d.drop("bunt or pitchout (description)", desc.str.contains("bunt|pitchout"))
    d.drop("intentional ball", d.df["description"] == "intent_ball")
    d.drop("automatic ball/strike (pitch clock)", d.df["description"].isin(["automatic_ball", "automatic_strike"]))
    if "des" in d.df.columns:
        # Bunts put in play are recorded as plain hit_into_play; the play text names them.
        d.drop("bunt in play (play text)",
               (d.df["description"] == "hit_into_play") & d.df["des"].str.contains("bunt", case=False, na=False))
    d.drop("missing zone/pitch_type/balls/strikes",
           d.df[["zone", "pitch_type", "balls", "strikes"]].isna().any(axis=1))
    d.drop("balls > 3 or strikes > 2", (d.df["balls"] > 3) | (d.df["strikes"] > 2))
    d.drop("zone not in 1-9 or 11-14", ~d.df["zone"].isin(list(range(1, 10)) + [11, 12, 13, 14]))
    d.drop("pitch_type outside FB/BR/OS groups", pitch_group(d.df["pitch_type"]).isna())

    unmapped = ~d.df["description"].isin(list(OUTCOME_MAP))
    if unmapped.any():
        log.warning("unmapped descriptions: %s", d.df.loc[unmapped, "description"].value_counts().to_dict())
    if unmapped.mean() > MAX_UNMAPPED_SHARE:
        raise ValueError(f"unmapped descriptions are {unmapped.mean():.4%} of rows (limit {MAX_UNMAPPED_SHARE:.1%})")
    d.drop("unmapped description", unmapped)

    df = d.df.copy()
    df["pitch_group"] = pitch_group(df["pitch_type"])
    df["p_act_detail"] = pitcher_action(df["pitch_group"], df["zone"])
    df["outcome"] = df["description"].map(OUTCOME_MAP)
    df["swing"] = df["description"].isin(SWINGS)
    df["same_side"] = df["stand"] == df["p_throws"]

    swings = df[df["swing"]]
    missingness = bat_speed_missingness(swings)
    ref = bat_speed_reference(swings, split, min_batter_swings)
    aligned = ref.reindex(df["batter"]).set_index(df.index)
    df["speed_act"] = "take"
    sw = df["swing"]
    df.loc[sw, "speed_act"] = swing_action(df.loc[sw, "bat_speed"], aligned.loc[sw], split)
    df.loc[sw & df["bat_speed"].isna(), "speed_act"] = np.nan
    df["league_ref"] = aligned["league_ref"].fillna(True).astype(bool)
    return df.drop(columns=["des"], errors="ignore").reset_index(drop=True), d.table(), missingness


ZONE_HALF_WIDTH_FT = (17 / 2 + 1.45) / 12  # half the plate plus a ball's radius
WASTE_SCALE = 2.0  # Savant-style attack zones: waste lies beyond 200% of the zone's half-size from its center


def is_waste(df: pd.DataFrame) -> pd.Series:
    """Out-of-zone pitch more than WASTE_SCALE zone half-sizes from the zone center (NaN if location unknown)."""
    half_h = (df["sz_top"] - df["sz_bot"]) / 2
    dx = df["plate_x"].abs() / ZONE_HALF_WIDTH_FT
    dz = (df["plate_z"] - (df["sz_top"] + df["sz_bot"]) / 2).abs() / half_h
    out = np.maximum(dx, dz) > WASTE_SCALE
    return out.where(dx.notna() & dz.notna())


def apply_scheme(df: pd.DataFrame, scheme: str = "simple", split: str = "median",
                 missing_bat_speed: str = "drop"):
    """Map labeled pitches to one scheme's actions (columns b_act, p_act).
    Returns (df, b_acts, p_acts, drops_table); only the detailed scheme can drop rows."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown action scheme {scheme!r}")
    d = DropLog(df.copy())
    if scheme == "detailed":
        no_bs = d.df["speed_act"].isna()
        if missing_bat_speed == "drop":
            d.drop("swing with missing bat_speed", no_bs)
        elif missing_bat_speed == "controlled":
            d.df.loc[no_bs, "speed_act"] = "low" if split == "terciles" else "controlled"
        else:
            raise ValueError(f"unknown missing_bat_speed policy {missing_bat_speed!r}")
        out, b_acts = d.df.copy(), B_ACTS[split]
        out["b_act"] = out["speed_act"]
        out["p_act"] = out["p_act_detail"]
    else:
        if scheme == "waste":
            d.drop("out-of-zone pitch with unknown location", (d.df["zone"] > 9) & is_waste(d.df).isna())
        out, b_acts = d.df.copy(), SCHEMES[scheme][0]
        out["b_act"] = np.where(out["swing"], "swing", "take")
        in_zone = out["zone"] <= 9
        if scheme == "waste":
            out["p_act"] = np.where(in_zone, "zone", np.where(is_waste(out).fillna(False), "waste", "chase"))
        elif scheme == "simple":
            out["p_act"] = np.where(in_zone, "zone", "chase")
        else:
            out["p_act"] = np.where(~in_zone, "chase", np.where(out["pitch_group"] == "FB", "FB_zone", "SEC_zone"))
    return out.reset_index(drop=True), list(b_acts), list(SCHEMES[scheme][1]), d.table()


def action_shares(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Share of each action per count (rows: counts)."""
    t = pd.crosstab([df["balls"], df["strikes"]], df[col], normalize="index")
    t.index = [f"{int(b)}-{int(s)}" for b, s in t.index]
    return t


def update_table(path, new: pd.DataFrame, keys: dict):
    """Replace the rows for this run (identified by `keys`) in a shared CSV, keeping other runs' rows."""
    new = new.assign(**keys)[list(keys) + list(new.columns)]
    if path.exists():
        old = pd.read_csv(path)
        same = np.logical_and.reduce([old[k].astype(str) == str(v) for k, v in keys.items()])
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)


def labeled_path(season: int, split: str):
    return INTERIM / f"labeled_{season}_{split}.parquet"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int)
    ap.add_argument("--split")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    season = args.season or cfg["seasons"]["estimate"]
    split = args.split or cfg["bat_speed_split"]

    raw = pull_season(season, cfg)
    df, drops, miss = label_pitches(raw, split, cfg["min_batter_swings"])
    INTERIM.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_parquet(labeled_path(season, split), index=False)
    update_table(TABLES / "drops_log.csv", drops, {"season": season, "variant": "labels"})
    update_table(TABLES / "bat_speed_missingness.csv", miss, {"season": season})
    log.info("%d: kept %d of %d pitches", season, len(df), len(raw))
    print(drops.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    simple, *_ = apply_scheme(df, "simple")
    for col in ["b_act", "p_act"]:
        print(action_shares(simple, col).round(3).to_string())


if __name__ == "__main__":
    main()
