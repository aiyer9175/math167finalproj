"""Build the GitHub Pages site: one self-contained docs/index.html (results JSON and the 2x2 solver inlined),
plus the figures under docs/figures/.

Usage: python -m src.site
"""
from __future__ import annotations

import json
import shutil
from datetime import date

import numpy as np
import pandas as pd

from src.labels import TABLES
from src.observed import count_label
from src.estimate import COUNTS
from src.pull import ROOT, load_config

SITE, DOCS = ROOT / "site", ROOT / "docs"
CLABELS = [count_label(*c) for c in COUNTS]


def r(x, d=5):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)



def mat(row, prefix="") -> list:
    return [[r(row[prefix + "m_take_zone"]), r(row[prefix + "m_take_chase"])],
            [r(row[prefix + "m_swing_zone"]), r(row[prefix + "m_swing_chase"])]]


def obs_rates(row) -> dict:
    return {"chase": r(row["obs_chase"]), "sz": r(row["obs_swing_zone"]), "sc": r(row["obs_swing_chase"])}


def league() -> dict:
    """The league game at every read accuracy p from 0.50 to 1.00 (plus p*), count by count (src.reading)."""
    g = pd.read_csv(TABLES / "reading_grid.csv")
    g = g[g["p"] >= 0.5 - 1e-9]
    ps = sorted(g["p"].unique())
    p_star = float(pd.read_csv(TABLES / "reading_calibration.csv").set_index("calibration")
                   .filter(like="calibrated p*", axis=0)["p"].iloc[0])
    counts = {}
    for c in CLABELS:
        t = g[g["count"] == c].set_index("p").loc[ps]
        first = t.iloc[0]
        counts[c] = {"n": int(first["n"]), "obs": {**obs_rates(first), "swing": r(first["obs_swing"])},
                     "value": [r(x) for x in t["value"]], "A": [mat(row) for _, row in t.iterrows()],
                     "q": [r(x) for x in t["eq_chase"]], "sZ": [r(x) for x in t["s_Z"]], "sC": [r(x) for x in t["s_C"]]}
    return {"pitches": sum(k["n"] for k in counts.values()), "p": [r(x, 4) for x in ps],
            "p_star": r(p_star, 4), "star": int(np.argmin(np.abs(np.array(ps) - p_star))), "counts": counts}


def types() -> tuple[dict, list]:
    defs = pd.read_csv(TABLES / "type_definitions.csv")
    games = pd.read_csv(TABLES / "type_games.csv")
    byc = pd.read_csv(TABLES / "type_games_by_count.csv")
    order_b = ["patient", "selective attacker", "free swinger", "chaser, passive in zone"]
    b = defs[defs["side"] == "batter"].copy()
    b["o"] = b["type"].map(lambda t: order_b.index(t.split(" (")[0]))
    p = defs[defs["side"] == "pitcher"].sort_values("type")
    out = {"batter": [{"type": t.type, "players": int(t.players), "examples": t.examples, "chase": r(t.mean_chase_rate),
                       "zone_swing": r(t.mean_zone_swing_rate)} for t in b.sort_values("o").itertuples()],
           "pitcher": [{"type": t.type, "players": int(t.players), "starters": int(t.starters), "examples": t.examples,
                        "zone": r(t.mean_zone_rate), "whiff": r(t.mean_whiff_rate), "arsenal": r(t.mean_arsenal_size, 2)}
                       for t in p.itertuples()],
           "games": {}}
    for g in games.itertuples():
        sub = byc[(byc["batter_type"] == g.batter_type) & (byc["pitcher_type"] == g.pitcher_type)].set_index("count")
        out["games"][f"{g.batter_type}||{g.pitcher_type}"] = {
            "pitches": int(g.pitches), "batters": int(g.batters), "pitchers": int(g.pitchers),
            "blind": {"v00": r(g.value_0_0), "lo": r(g.value_0_0_p05), "hi": r(g.value_0_0_p95)},
            "read": {"v00": r(g.value_0_0_read), "lo": r(g.value_0_0_read_p05), "hi": r(g.value_0_0_read_p95)},
            "counts": {c: {"n": int(sub.loc[c, "n"]),
                           "obs": {"chase": r(sub.loc[c, "obs_chase"]), "sz": r(sub.loc[c, "read_obs_swing_zone"]),
                                   "sc": r(sub.loc[c, "read_obs_swing_chase"]), "swing": r(sub.loc[c, "obs_swing"])},
                           "blind": {"value": r(sub.loc[c, "value"]), "A": mat(sub.loc[c])},
                           "read": {"value": r(sub.loc[c, "read_value"]), "A": mat(sub.loc[c], "read_"),
                                    "q": r(sub.loc[c, "read_eq_chase"]), "sZ": r(sub.loc[c, "read_s_Z"]),
                                    "sC": r(sub.loc[c, "read_s_C"])}} for c in CLABELS}}
    bt, pt = pd.read_csv(TABLES / "types_batters.csv"), pd.read_csv(TABLES / "types_pitchers.csv")
    nxt = lambda t, s: None if pd.isna(t) or s else t   # 2026 type, only when it differs from 2025's
    players = ([[n, "B", t, f"chase {x:.0%}, zone swing {z:.0%}", nxt(t2, same)]
                for n, t, x, z, t2, same in zip(bt["name"], bt["type"], bt["chase_rate"], bt["zone_swing_rate"],
                                                bt["type_next"], bt["same_type_next"])] +
               [[n, "P", t, f"{role}, zone {z:.0%}, whiff {w:.0%}, {int(a)} pitches", nxt(t2, same)]
                for n, t, role, z, w, a, t2, same in zip(pt["name"], pt["type"], pt["role"], pt["zone_rate"],
                                                         pt["whiff_rate"], pt["arsenal_size"], pt["type_next"],
                                                         pt["same_type_next"])])
    return out, sorted(players)


def situations() -> dict:
    """Observed play next to the equilibrium (blind and at p*) in each base-out situation (src.situations)."""
    o = pd.read_csv(TABLES / "situations_observed.csv")
    tv = pd.read_csv(TABLES / "situations_terminal_values.csv").set_index("situation")
    out = {}
    for name, g in o.groupby("situation", sort=False):
        g = g.set_index("count").loc[CLABELS]
        out[name] = {"walk": r(tv.loc[name, "walk_val"]), "k": r(tv.loc[name, "k_val"]), "n_pa": int(tv.loc[name, "n_pa"]),
                     "counts": {c: {"n": int(x["n"]), "obs_swing": r(x["obs_swing"]), "obs_chase": r(x["obs_chase"]),
                                    "eq_swing": r(x["eq_swing"]), "eq_chase": r(x["eq_chase"]),
                                    "read_swing": r(x["read_swing"]), "read_chase": r(x["read_chase"])}
                                for c, x in g.iterrows()}}
    return out


def build_data() -> dict:
    cfg = load_config()
    T, players = types()
    return {"seasons": {"estimate": cfg["seasons"]["estimate"], "check": cfg["seasons"]["check"], "types": 2025,
                        "games": 2026},
            "league": league(), "types": T, "players": players, "situations": situations()}


def build() -> dict:
    data = build_data()
    html = (SITE / "template.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (html.replace("/*__SOLVER__*/", (SITE / "solver.js").read_text())
                .replace("/*__DATA__*/", payload).replace("__GENERATED__", date.today().isoformat()))
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html)
    (DOCS / ".nojekyll").write_text("")
    figs = DOCS / "figures"
    figs.mkdir(exist_ok=True)
    for f in (ROOT / "outputs" / "figures").glob("*.png"):
        shutil.copy(f, figs / f.name)
    return data


def main():
    data = build()
    size = (DOCS / "index.html").stat().st_size
    print(f"docs/index.html: {size / 1024:.0f} KB, {len(data['types']['games'])} type games, {len(data['players'])} players")


if __name__ == "__main__":
    main()
