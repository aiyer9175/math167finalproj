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


def league(cfg: dict) -> dict:
    eq = pd.read_csv(TABLES / "equilibrium_by_count.csv").set_index("count")
    mc = pd.read_csv(TABLES / "mix_comparison.csv").set_index(["count", "player", "action"])
    counts = {}
    for c in CLABELS:
        m = pd.read_csv(TABLES / f"payoff_matrix_{c}.csv", index_col=0).loc[["take", "swing"], ["zone", "chase"]]
        obs = lambda pl, a: mc.loc[(c, pl, a), "observed"]
        counts[c] = {"n": int(mc.loc[(c, "batter", "take"), "n_pitches"]), "value": r(eq.loc[c, "value"]),
                     "matrix": [[r(x) for x in row] for row in m.to_numpy()],
                     "obs_p": [r(obs("batter", "take")), r(obs("batter", "swing"))],
                     "obs_q": [r(obs("pitcher", "zone")), r(obs("pitcher", "chase"))]}
    return {"pitches": sum(k["n"] for k in counts.values()), "counts": counts}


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
            "pitches": int(g.pitches), "batters": int(g.batters), "pitchers": int(g.pitchers), "v00": r(g.value_0_0),
            "lo": r(g.value_0_0_p05), "hi": r(g.value_0_0_p95),
            "counts": {c: {"n": int(sub.loc[c, "n"]), "value": r(sub.loc[c, "value"]),
                           "matrix": [[r(sub.loc[c, "m_take_zone"]), r(sub.loc[c, "m_take_chase"])],
                                      [r(sub.loc[c, "m_swing_zone"]), r(sub.loc[c, "m_swing_chase"])]],
                           "obs_p": [r(1 - sub.loc[c, "obs_swing"]), r(sub.loc[c, "obs_swing"])],
                           "obs_q": [r(1 - sub.loc[c, "obs_chase"]), r(sub.loc[c, "obs_chase"])]} for c in CLABELS}}
    bt, pt = pd.read_csv(TABLES / "types_batters.csv"), pd.read_csv(TABLES / "types_pitchers.csv")
    players = ([[n, "B", t, f"chase {x:.0%}, zone swing {z:.0%}"]
                for n, t, x, z in zip(bt["name"], bt["type"], bt["chase_rate"], bt["zone_swing_rate"])] +
               [[n, "P", t, f"{role}, zone {z:.0%}, whiff {w:.0%}, {int(a)} pitches"]
                for n, t, role, z, w, a in zip(pt["name"], pt["type"], pt["role"], pt["zone_rate"], pt["whiff_rate"],
                                               pt["arsenal_size"])])
    return out, sorted(players)


def build() -> dict:
    cfg = load_config()
    T, players = types()
    data = {"seasons": {"estimate": cfg["seasons"]["estimate"], "check": cfg["seasons"]["check"], "types": 2025,
                        "games": 2026},
            "league": league(cfg), "types": T, "players": players}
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
