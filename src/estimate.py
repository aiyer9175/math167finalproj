"""§4.3: estimate the game's parameters (the only inputs to the solver) from labeled pitches.

For each count (b, s) and action pair (i, j): the pitch count n, outcome probabilities in count_game.OUTCOMES
order, and the mean run value of balls in play, with small cells shrunk toward the pooled cell for the same
strike count and action pair.

Usage: python -m src.estimate --season 2025 [--scheme simple|fb_secondary|detailed] [--split ...]
                               [--platoon all|same|opposite] [--game-state ...]
Writes data/interim/params_{season}_{variant}.pkl and updates outputs/tables/small_cells.csv and drops_log.csv.
"""
from __future__ import annotations

import argparse
import logging
import pickle

import numpy as np
import pandas as pd

from count_game import OUTCOMES
from src.labels import INTERIM, P_ACTS, TABLES, apply_scheme, labeled_path, update_table
from src.pull import load_config

COUNTS = [(b, s) for b in range(4) for s in range(3)]
SMALL_CELL = 30
TAKE_OUTCOMES = {"ball", "cstrike", "hbp"}

log = logging.getLogger("estimate")


def terminal_values(constants: dict) -> dict:
    """Walk, HBP and strikeout values in runs above average: (w - lg_woba) / woba_scale."""
    missing = [k for k in ("lg_woba", "woba_scale", "wBB", "wHBP") if constants.get(k) is None]
    if missing:
        raise ValueError(f"season constants not set in config.yaml: {missing}")
    lg, scale = constants["lg_woba"], constants["woba_scale"]
    return {"walk_val": (constants["wBB"] - lg) / scale,
            "hbp_val": (constants["wHBP"] - lg) / scale,
            "k_val": (0.0 - lg) / scale}


def subset(df: pd.DataFrame, platoon: str = "all", game_state: str = "all") -> pd.DataFrame:
    """Platoon and game-state subsets (§4.8)."""
    if platoon == "same":
        df = df[df["same_side"]]
    elif platoon == "opposite":
        df = df[~df["same_side"]]
    elif platoon != "all":
        raise ValueError(f"unknown platoon {platoon!r}")
    diff = (df["bat_score"] - df["fld_score"]).abs()
    if game_state == "normal":
        df = df[(df["inning"] <= 7) & (diff <= 3)]
    elif game_state == "late_close":
        df = df[(df["inning"] >= 8) & (diff <= 1)]
    elif game_state != "all":
        raise ValueError(f"unknown game_state {game_state!r}")
    return df


def bip_run_values(df: pd.DataFrame, lg_woba: float, woba_scale: float, bip_value: str = "xwoba"):
    """Run value of each ball in play. xwOBA by default, falling back to woba_value where xwOBA is missing.
    Returns (values aligned to the in-play rows, number of fallbacks)."""
    ip = df[df["outcome"] == "inplay"]
    if bip_value == "xwoba":
        w = ip["estimated_woba_using_speedangle"]
        n_fallback = int(w.isna().sum())
        w = w.fillna(ip["woba_value"])
    elif bip_value == "woba":
        w, n_fallback = ip["woba_value"], 0
    else:
        raise ValueError(f"unknown bip_value {bip_value!r}")
    if w.isna().any():
        raise ValueError(f"{int(w.isna().sum())} balls in play have neither xwOBA nor woba_value")
    return (w - lg_woba) / woba_scale, n_fallback


def estimate_params(df: pd.DataFrame, constants: dict, b_acts: list, p_acts: list = P_ACTS,
                    shrink_k: float = 50, bip_value: str = "xwoba", weights: np.ndarray | None = None) -> dict:
    """Cell counts, shrunk outcome probabilities and shrunk in-play values for every count and action pair.
    `weights` (one per row) lets the bootstrap resample games without copying rows."""
    tv = terminal_values(constants)
    nB, nP, nO = len(b_acts), len(p_acts), len(OUTCOMES)
    bi = df["b_act"].map({a: i for i, a in enumerate(b_acts)})
    pj = df["p_act"].map({a: j for j, a in enumerate(p_acts)})
    ok = df["outcome"].map({o: k for k, o in enumerate(OUTCOMES)})
    if bi.isna().any() or pj.isna().any() or ok.isna().any():
        raise ValueError("labels outside the action/outcome lists")
    b, s = df["balls"].astype(int).to_numpy(), df["strikes"].astype(int).to_numpy()
    bi, pj, ok = bi.to_numpy(int), pj.to_numpy(int), ok.to_numpy(int)

    # Outcome counts C[b, s, i, j, o] and in-play value sums.
    w = np.ones(len(df)) if weights is None else np.asarray(weights, float)
    C = np.zeros((4, 3, nB, nP, nO))
    np.add.at(C, (b, s, bi, pj, ok), w)
    ipv, n_fallback = bip_run_values(df, constants["lg_woba"], constants["woba_scale"], bip_value)
    is_ip = (df["outcome"] == "inplay").to_numpy()
    V = np.zeros((4, 3, nB, nP))
    np.add.at(V, (b[is_ip], s[is_ip], bi[is_ip], pj[is_ip]), ipv.to_numpy() * w[is_ip])

    # Pooled over ball counts, same strike count and action pair; then over everything as a last resort.
    C_pool, V_pool = C.sum(axis=0), V.sum(axis=0)
    C_all, V_all = C.sum(axis=(0, 1)), V.sum(axis=(0, 1))
    never = np.argwhere(C_all.sum(axis=2) == 0)
    if len(never):
        raise ValueError(f"action pairs never observed: {[(b_acts[i], p_acts[j]) for i, j in never]}")

    probs, inplay_val, n = {}, {}, {}
    for (bb, ss) in COUNTS:
        c = C[bb, ss]
        nc = c.sum(axis=2)
        cp = np.where(C_pool[ss].sum(axis=2, keepdims=True) > 0, C_pool[ss], C_all)
        p_pool = cp / cp.sum(axis=2, keepdims=True)
        p_cell = np.divide(c, nc[..., None], out=np.zeros_like(c), where=nc[..., None] > 0)
        probs[(bb, ss)] = (nc[..., None] * p_cell + shrink_k * p_pool) / (nc[..., None] + shrink_k)

        nip = c[..., OUTCOMES.index("inplay")]
        nip_pool = C_pool[ss][..., OUTCOMES.index("inplay")]
        m_pool = np.divide(V_pool[ss], nip_pool, out=np.full((nB, nP), np.nan), where=nip_pool > 0)
        nip_all = C_all[..., OUTCOMES.index("inplay")]
        m_all = np.divide(V_all, nip_all, out=np.full((nB, nP), np.nan), where=nip_all > 0)
        m_pool = np.where(np.isnan(m_pool), m_all, m_pool)
        m_cell = np.divide(V[bb, ss], nip, out=np.zeros((nB, nP)), where=nip > 0)
        with np.errstate(invalid="ignore"):  # 0/0 only where no ball in play is possible (masked below)
            val = (nip * m_cell + shrink_k * np.nan_to_num(m_pool)) / (nip + shrink_k)
        # NaN where a ball in play is impossible (P(inplay) = 0, e.g. take).
        inplay_val[(bb, ss)] = np.where(probs[(bb, ss)][..., OUTCOMES.index("inplay")] > 0, val, np.nan)
        n[(bb, ss)] = nc
    params = {"probs": probs, "inplay_val": inplay_val, "n": n, "batter_actions": list(b_acts),
              "pitcher_actions": list(p_acts), "n_bip_fallback": n_fallback, "n_bip": int(is_ip.sum()),
              "shrink_k": shrink_k, "bip_value": bip_value, **tv}
    check_params(params)
    return params


def check_params(params: dict, tol: float = 1e-9):
    """§4.3 acceptance: all 12 counts, rows sum to 1, structural zeros for take (and for swings)."""
    acts = params["batter_actions"]
    t = acts.index("take")
    take_cols = [OUTCOMES.index(o) for o in OUTCOMES if o not in TAKE_OUTCOMES]
    swing_cols = [OUTCOMES.index(o) for o in TAKE_OUTCOMES]
    assert set(params["probs"]) == set(COUNTS), "missing counts"
    for st, P in params["probs"].items():
        assert np.allclose(P.sum(axis=2), 1), f"{st}: probabilities do not sum to 1"
        assert (P[t][:, take_cols] < tol).all(), f"{st}: take produces swing outcomes (label error)"
        swings = [i for i in range(len(acts)) if i != t]
        assert (P[swings][..., swing_cols] < tol).all(), f"{st}: a swing produces a take outcome (label error)"


def small_cells(params: dict) -> pd.DataFrame:
    rows = []
    for (b, s), nc in params["n"].items():
        for i, ba in enumerate(params["batter_actions"]):
            for j, pa in enumerate(params["pitcher_actions"]):
                if nc[i, j] < SMALL_CELL:
                    rows.append({"count": f"{b}-{s}", "b_act": ba, "p_act": pa, "n": int(nc[i, j])})
    return pd.DataFrame(rows, columns=["count", "b_act", "p_act", "n"])


def variant_name(scheme="simple", split="median", platoon="all", game_state="all", missing="drop", shrink_k=50,
                 bip_value="xwoba", defaults=None) -> str:
    """{scheme}_{platoon}, with suffixes only for non-default settings (bat-speed options only for detailed)."""
    name = f"detailed-{split}" if scheme == "detailed" else scheme
    name += f"_{platoon}"
    if game_state != "all":
        name += f"_{game_state}"
    if scheme == "detailed" and missing != "drop":
        name += f"_bs{missing}"
    if defaults is not None and shrink_k != defaults["shrink_k"]:
        name += f"_k{shrink_k:g}"
    if bip_value != "xwoba":
        name += f"_{bip_value}"
    return name


def load_actions(season: int, cfg: dict, scheme=None, split=None, missing=None, platoon=None, game_state=None):
    """Labeled pitches for one season mapped to a scheme's actions and subset. Returns (df, b_acts, p_acts, drops)."""
    scheme, split = scheme or cfg["actions"], split or cfg["bat_speed_split"]
    missing = missing or cfg["missing_bat_speed"]
    df, b_acts, p_acts, drops = apply_scheme(pd.read_parquet(labeled_path(season, split)), scheme, split, missing)
    return subset(df, platoon or cfg["platoon"], game_state or cfg["game_state"]), b_acts, p_acts, drops


def default_variant(cfg: dict) -> str:
    return variant_name(cfg["actions"], cfg["bat_speed_split"], cfg["platoon"], cfg["game_state"],
                        cfg["missing_bat_speed"], cfg["shrink_k"], "xwoba", cfg)


def params_path(season: int, variant: str):
    return INTERIM / f"params_{season}_{variant}.pkl"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int)
    ap.add_argument("--scheme")
    ap.add_argument("--split")
    ap.add_argument("--missing-bat-speed")
    ap.add_argument("--platoon")
    ap.add_argument("--game-state")
    ap.add_argument("--shrink-k", type=float)
    ap.add_argument("--bip-value", default="xwoba")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    season = args.season or cfg["seasons"]["estimate"]
    scheme = args.scheme or cfg["actions"]
    split = args.split or cfg["bat_speed_split"]
    missing = args.missing_bat_speed or cfg["missing_bat_speed"]
    platoon = args.platoon or cfg["platoon"]
    game_state = args.game_state or cfg["game_state"]
    k = cfg["shrink_k"] if args.shrink_k is None else args.shrink_k
    variant = variant_name(scheme, split, platoon, game_state, missing, k, args.bip_value, cfg)

    df, b_acts, p_acts, drops = load_actions(season, cfg, scheme, split, missing, platoon, game_state)
    if len(drops) > 1:
        update_table(TABLES / "drops_log.csv", drops, {"season": season, "variant": variant})
    params = estimate_params(df, cfg["constants"][season], b_acts, p_acts, k, args.bip_value)
    params.update(season=season, variant=variant, n_pitches=len(df))
    with open(params_path(season, variant), "wb") as f:
        pickle.dump(params, f)
    sc = small_cells(params)
    update_table(TABLES / "small_cells.csv", sc, {"season": season, "variant": variant})
    log.info("%d %s: %d pitches, %d small cells (n < %d), xwOBA fallback on %d of %d balls in play",
             season, variant, len(df), len(sc), SMALL_CELL, params["n_bip_fallback"], params["n_bip"])


if __name__ == "__main__":
    main()
