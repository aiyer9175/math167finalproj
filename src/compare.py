"""§4.6: equilibrium vs observed play, exploitability, value validation, plus decision #16 (swing/zone dependence)
and #17 (model-predicted plate-appearance outcome rates).

Usage: python -m src.compare [--variant simple_all]
Writes chase_by_count, mix_comparison, exploitability, value_validation, swing_zone_dependence and
predicted_rates CSVs to outputs/tables/ (suffixed for non-default variants).
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd

from count_game import OUTCOMES, exploitability
from src.estimate import COUNTS, default_variant, load_actions, params_path
from src.labels import TABLES
from src.observed import PA_KINDS, build_pa, count_label, empirical_count_values, observed_mix
from src.pull import load_config
from src.solve import solve


def mix_arrays(obs: pd.DataFrame, b_acts, p_acts):
    """{(b, s): (p_obs, q_obs)} from an observed_mix table."""
    out = {}
    for _, r in obs.iterrows():
        out[(int(r["balls"]), int(r["strikes"]))] = (r[[f"p_{a}" for a in b_acts]].to_numpy(float),
                                                     r[[f"q_{a}" for a in p_acts]].to_numpy(float))
    return out


def mix_comparison(sol, obs: pd.DataFrame) -> pd.DataFrame:
    eq = sol.table().set_index("count")
    o = obs.set_index("count")
    rows = []
    for c in eq.index:
        for player, acts, pre in (("batter", sol.batter_actions, "p_"), ("pitcher", sol.pitcher_actions, "q_")):
            for a in acts:
                rows.append({"count": c, "player": player, "action": a, "equilibrium": eq.loc[c, pre + a],
                             "observed": o.loc[c, pre + a], "n_pitches": o.loc[c, "n"]})
    t = pd.DataFrame(rows)
    t["difference"] = t["observed"] - t["equilibrium"]
    return t


def exploitability_table(sol, mixes: dict, obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = obs.set_index("count")["n"]
    for st in COUNTS:
        bg, pg = exploitability(sol.matrix[st], sol.value[st], *mixes[st])
        rows.append({"count": count_label(*st), "n_pitches": n[count_label(*st)],
                     "batter_gain_per100": 100 * bg, "pitcher_gain_per100": 100 * pg})
    t = pd.DataFrame(rows)
    w = t["n_pitches"] / t["n_pitches"].sum()
    avg = {"count": "pitch-weighted", "n_pitches": t["n_pitches"].sum(),
           "batter_gain_per100": (w * t["batter_gain_per100"]).sum(),
           "pitcher_gain_per100": (w * t["pitcher_gain_per100"]).sum()}
    return pd.concat([t, pd.DataFrame([avg])], ignore_index=True)


def value_validation(sol, emp: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    e = emp.set_index("count")
    t = pd.DataFrame({"count": [count_label(*st) for st in COUNTS],
                      "model_value": [sol.value[st] for st in COUNTS]})
    t["empirical_value"] = t["count"].map(e["v_emp"])
    t["n_pa"] = t["count"].map(e["n_pa"])
    t["difference"] = t["model_value"] - t["empirical_value"]
    t["model_rel_00"] = t["model_value"] - sol.value[(0, 0)]
    t["empirical_rel_00"] = t["empirical_value"] - e.loc["0-0", "v_emp"]
    stats = {"correlation": t["model_value"].corr(t["empirical_value"]),
             "rank_correlation": t["model_value"].corr(t["empirical_value"], method="spearman"),
             "mean_abs_diff": t["difference"].abs().mean(),
             "mean_abs_diff_rel_00": (t["model_rel_00"] - t["empirical_rel_00"]).abs().mean()}
    return t, stats


def dependence_table(df: pd.DataFrame, b_acts, p_acts) -> pd.DataFrame:
    """Observed joint share of each action pair vs. the product of the marginals (equal if play is simultaneous)."""
    rows = []
    for (b, s) in COUNTS:
        c = df[(df["balls"] == b) & (df["strikes"] == s)]
        for a in b_acts:
            for p in p_acts:
                pb, pp = (c["b_act"] == a).mean(), (c["p_act"] == p).mean()
                rows.append({"count": count_label(b, s), "b_act": a, "p_act": p,
                             "joint": ((c["b_act"] == a) & (c["p_act"] == p)).mean(), "product": pb * pp,
                             "share_given_pitch": ((c["b_act"] == a) & (c["p_act"] == p)).sum() / max((c["p_act"] == p).sum(), 1)})
    t = pd.DataFrame(rows)
    t["ratio"] = t["joint"] / t["product"]
    return t


def absorption(probs: dict, joint: dict, max_balls: int = 4, max_strikes: int = 3) -> dict:
    """Probability that a PA starting in each count ends in each way (walk, strikeout, hbp, inplay), given each
    count's distribution over action pairs `joint[(b, s)][i, j]`. Same transitions as count_game."""
    o = {k: OUTCOMES.index(k) for k in OUTCOMES}
    res = {}
    for b in reversed(range(max_balls)):
        for s in reversed(range(max_strikes)):
            pi = np.einsum("ij,ijk->k", joint[(b, s)], np.asarray(probs[(b, s)], float))
            after_ball = {"walk": 1.0} if b + 1 == max_balls else res[(b + 1, s)]
            after_strike = {"strikeout": 1.0} if s + 1 == max_strikes else res[(b, s + 1)]
            r = {}
            for k in PA_KINDS:
                v = (pi[o["ball"]] * after_ball.get(k, 0.0)
                     + (pi[o["cstrike"]] + pi[o["whiff"]]) * after_strike.get(k, 0.0)
                     + pi[o["inplay"]] * (k == "inplay") + pi[o["hbp"]] * (k == "hbp"))
                if s + 1 < max_strikes:
                    v += pi[o["foul"]] * res[(b, s + 1)].get(k, 0.0)
                else:
                    v /= 1 - pi[o["foul"]]  # foul with two strikes loops back
                r[k] = v
            res[(b, s)] = r
    return res


def observed_joint(df: pd.DataFrame, b_acts, p_acts) -> dict:
    """{(b, s): observed share of each action pair}."""
    out = {}
    for (b, s) in COUNTS:
        c = df[(df["balls"] == b) & (df["strikes"] == s)]
        t = pd.crosstab(c["b_act"], c["p_act"], normalize="all").reindex(index=b_acts, columns=p_acts, fill_value=0)
        out[(b, s)] = t.to_numpy(float)
    return out


def predicted_rates(params: dict, sol, mixes: dict, joint: dict, emp: pd.DataFrame) -> pd.DataFrame:
    """How PAs end from each count under: equilibrium mixes (independent), observed marginal mixes treated as
    independent, the observed joint action pattern (a check on the estimated transitions), and actual PAs."""
    eq = absorption(params["probs"], {st: np.outer(sol.p[st], sol.q[st]) for st in COUNTS})
    ob = absorption(params["probs"], {st: np.outer(*mixes[st]) for st in COUNTS})
    oj = absorption(params["probs"], joint)
    e = emp.set_index("count")
    rows = []
    for st in COUNTS:
        c = count_label(*st)
        for k in PA_KINDS:
            rows.append({"count": c, "ending": k, "equilibrium": eq[st][k], "observed_mixes": ob[st][k],
                         "observed_joint": oj[st][k], "actual": e.loc[c, f"emp_{k}"]})
    return pd.DataFrame(rows)


def evaluate(params: dict, df: pd.DataFrame, visits: pd.DataFrame) -> dict:
    """All §4.6 outputs for estimated `params` against observed pitches `df` and PA visits `visits`
    (already mapped to the same actions and subset)."""
    b_acts, p_acts = params["batter_actions"], params["pitcher_actions"]
    sol = solve(params)
    obs = observed_mix(df, b_acts, p_acts)
    mixes = mix_arrays(obs, b_acts, p_acts)
    emp = empirical_count_values(visits)
    vv, stats = value_validation(sol, emp)
    mc = mix_comparison(sol, obs)
    return {"sol": sol, "params": params, "mix_comparison": mc,
            "chase_by_count": mc[(mc["player"] == "pitcher") & (mc["action"] == "chase")].drop(columns=["player", "action"]),
            "exploitability": exploitability_table(sol, mixes, obs), "value_validation": vv, "value_stats": stats,
            "swing_zone_dependence": dependence_table(df, b_acts, p_acts),
            "predicted_rates": predicted_rates(params, sol, mixes, observed_joint(df, b_acts, p_acts), emp)}


def run(variant: str, cfg: dict, season: int | None = None) -> dict:
    """§4.6 outputs for a saved variant (full-sample subsets only); check season = config seasons.check."""
    with open(params_path(season or cfg["seasons"]["estimate"], variant), "rb") as f:
        params = pickle.load(f)
    check = cfg["seasons"]["check"]
    scheme = "detailed" if variant.startswith("detailed") else variant.split("_all")[0].split("_same")[0].split("_opposite")[0]
    split = variant.split("-")[1].split("_")[0] if scheme == "detailed" else None
    df, b_acts, p_acts, _ = load_actions(check, cfg, scheme, split)
    assert b_acts == params["batter_actions"] and p_acts == params["pitcher_actions"]
    return evaluate(params, df, build_pa(check, cfg)[1])


TABLE_NAMES = ["chase_by_count", "mix_comparison", "exploitability", "value_validation", "swing_zone_dependence",
               "predicted_rates"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant")
    args = ap.parse_args(argv)
    cfg = load_config()
    variant = args.variant or default_variant(cfg)
    out = run(variant, cfg)
    suffix = "" if variant == default_variant(cfg) else f"_{variant}"
    for name in TABLE_NAMES:
        out[name].to_csv(TABLES / f"{name}{suffix}.csv", index=False)
    pd.DataFrame([out["value_stats"]]).to_csv(TABLES / f"value_stats{suffix}.csv", index=False)
    ch = out["chase_by_count"]
    w = ch["n_pitches"] / ch["n_pitches"].sum()
    print(f"[{variant}] pitch-weighted chase: equilibrium {(w * ch['equilibrium']).sum():.3f}, "
          f"observed {(w * ch['observed']).sum():.3f}")
    print(out["exploitability"].round(2).to_string(index=False))
    print({k: round(v, 3) for k, v in out["value_stats"].items()})
    pr = out["predicted_rates"]
    print(pr[pr["count"] == "0-0"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
