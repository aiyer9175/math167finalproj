"""Pitch reading: the count game when the batter gets a read on the pitch's location (DECISIONS.md #28).

Mario and Andrew's guess-accuracy model (sequential_solver.py, used unchanged): before swinging the batter gets a
read "zone" or "chase" that is right with probability p, and picks a plan (action if the read says zone, action if
it says chase). Each count's 2x2 becomes a 4x2 game (their `full_game`). p = 0.5 is a worthless read, i.e. the main
(simultaneous) model; p = 1 is a batter who sees the pitch, i.e. a sequential game. p and 1 - p give the same game
(a batter who knows his read is backwards inverts it), so values are symmetric around 0.5.

The stochastic game over counts is unchanged: each count's matrix still uses the next counts' values and the
two-strike foul loop is still a fixed point. `full_game` is linear in the payoff matrix, so a two-strike count's
v = Val(M(A0) + v M(F)) goes straight into count_game.solve_self_loop.

Payoffs depend on the batter's plan mix only through his behavior strategy (Kuhn): s_Z = P(swing | read zone),
s_C = P(swing | read chase). Those, not plans, are reported. Against real pitches:
    P(swing | zone pitch)  = p s_Z + (1 - p) s_C
    P(swing | chase pitch) = (1 - p) s_Z + p s_C
so the gap between them is at most 2p - 1: the observed gap in a count is a lower bound on p.

Calibration: p* minimizes the pitch-weighted squared error between those two swing rates and the observed ones
over all 12 counts (24 targets, 1 parameter). Validation uses what the fit never saw: count values, strikeout and
walk rates, and the pitcher's out-of-zone share.

Usage: python -m src.reading
Writes reading_sweep.csv, reading_by_count.csv, reading_calibration.csv, reading_walk_check.csv,
reading_bootstrap.csv and reading_grid.csv (every count at every p, for the site) to outputs/tables/.
"""
from __future__ import annotations

import multiprocessing as mp
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize_scalar

from count_game import OUTCOMES, optimal_strategy_ranges, solve_matrix_game, solve_self_loop
from sequential_solver import full_game
from src.compare import absorption
from src.estimate import COUNTS, default_variant, estimate_params, load_actions, params_path
from src.labels import TABLES
from src.observed import build_pa, count_label, empirical_count_values
from src.pull import load_config

_O = {o: k for k, o in enumerate(OUTCOMES)}
GRID = np.round(np.linspace(0, 1, 101), 2)
SANITY_COUNTS = ["3-0", "3-1", "3-2"]
EXCLUDE_SENSITIVITY = ("3-0", "3-1")  # best single-count p is 0.5 there: no read helps the model match them
SWING_Z, SWING_C = [2, 3], [1, 3]  # plans from full_game: (0,0), (0,1), (1,0), (1,1) = (row if read zone, if read chase)


def calibrated_p() -> float | None:
    """p* from reading_calibration.csv, if src.reading has been run."""
    path = TABLES / "reading_calibration.csv"
    if not path.exists():
        return None
    return float(pd.read_csv(path).set_index("calibration").filter(like="calibrated p*", axis=0)["p"].iloc[0])


def plan_matrix(A: np.ndarray, p: float) -> np.ndarray:
    return full_game(A, p)[1]


def stage(params: dict, st: tuple, value: dict):
    """A count's 2x2 matrix from everything but two-strike fouls (A0), and the foul probabilities that loop back (F,
    zero unless two strikes). Same transitions as count_game.solve_count_game."""
    b, s = st
    P = np.asarray(params["probs"][st], float)
    ipv = np.nan_to_num(np.asarray(params["inplay_val"][st], float))
    pb, pcs, pw, pf, pip, phb = (P[:, :, _O[o]] for o in OUTCOMES)
    A0 = pb * (params["walk_val"] if b == 3 else value[(b + 1, s)])
    A0 = A0 + (pcs + pw) * (params["k_val"] if s == 2 else value[(b, s + 1)])
    A0 = A0 + pip * ipv + phb * params["hbp_val"]
    if s < 2:
        return A0 + pf * value[(b, s + 1)], np.zeros_like(pf)
    return A0, pf


def behavior_ranges(M: np.ndarray, v: float, tol: float = 1e-9):
    """Min and max of s_Z and s_C over all optimal plan mixes (the plan mix itself is not unique)."""
    out = []
    for idx in (SWING_Z, SWING_C):
        c = np.zeros(4)
        c[idx] = 1.0
        r = [linprog(sign * c, A_ub=-M.T, b_ub=-(v - tol) * np.ones(2), A_eq=np.ones((1, 4)), b_eq=[1.0],
                     bounds=[(0, None)] * 4, method="highs") for sign in (1.0, -1.0)]
        out += [r[0].x[idx].sum(), r[1].x[idx].sum()]
    return np.clip(out, 0, 1)


def solve_reading_game(params: dict, p: float, ranges: bool = False) -> dict:
    """Backward induction over the 12 counts with each count's 4x2 reading game. Returns {count: dict}."""
    assert params["batter_actions"] == ["take", "swing"] and params["pitcher_actions"] == ["zone", "chase"]
    value, res = {}, {}
    for b in (3, 2, 1, 0):
        for s in (2, 1, 0):
            A0, F = stage(params, (b, s), value)
            M0 = plan_matrix(A0, p)
            if s < 2:
                V, x, q = solve_matrix_game(M0)
                A = A0
            else:
                V, x, q, _ = solve_self_loop(M0, plan_matrix(F, p))
                A = A0 + V * F
            sz, sc = x[SWING_Z].sum(), x[SWING_C].sum()
            r = {"value": V, "A": A, "plans": x, "q_chase": q[1], "s_Z": sz, "s_C": sc,
                 "swing_zone": p * sz + (1 - p) * sc, "swing_chase": (1 - p) * sz + p * sc}
            r["swing"] = (1 - q[1]) * r["swing_zone"] + q[1] * r["swing_chase"]
            if ranges:
                M = plan_matrix(A, p)
                r.update(zip(["s_Z_lo", "s_Z_hi", "s_C_lo", "s_C_hi"], behavior_ranges(M, V)))
                _, _, q_lo, q_hi = optimal_strategy_ranges(M, V)
                r.update(q_chase_lo=q_lo[1], q_chase_hi=q_hi[1])
            value[(b, s)], res[(b, s)] = V, r
    return res


def observed(df: pd.DataFrame, weights: np.ndarray | None = None) -> pd.DataFrame:
    """Per count: pitches, pitcher chase share, swing share overall and on zone / chase pitches. `weights` (one per
    row) lets the bootstrap resample games."""
    w_all = np.ones(len(df)) if weights is None else np.asarray(weights, float)
    rows = []
    for (b, s) in COUNTS:
        m = ((df["balls"] == b) & (df["strikes"] == s)).to_numpy()
        w, z, sw = w_all[m], (df.loc[m, "p_act"] == "zone").to_numpy(), df.loc[m, "swing"].to_numpy(float)
        nz, nc = w[z].sum(), w[~z].sum()
        rows.append({"count": count_label(b, s), "n": w.sum(), "n_zone": nz, "n_chase": nc,
                     "obs_chase": nc / w.sum(), "obs_swing": (w * sw).sum() / w.sum(),
                     "obs_swing_zone": (w[z] * sw[z]).sum() / nz, "obs_swing_chase": (w[~z] * sw[~z]).sum() / nc})
    t = pd.DataFrame(rows)
    t["p_min_feasible"] = 0.5 + 0.5 * (t["obs_swing_zone"] - t["obs_swing_chase"]).clip(lower=0)
    t["p_min_exact"] = [min_read(z, c) for z, c in zip(t["obs_swing_zone"], t["obs_swing_chase"])]
    return t


def min_read(z: float, c: float) -> float:
    """Lowest p >= 0.5 at which some (s_Z, s_C) in [0, 1]^2 gives swing rates z on zone and c on chase pitches.

    The reachable rates at p form the parallelogram (0,0), (1,1), (p,1-p), (1-p,p), which grows with p; each bound
    keeps one of s_Z, s_C inside [0, 1]. The gap bound p_min_feasible (|z - c| <= 2p - 1) is necessary, not sufficient:
    it misses that a reader cannot swing much less on chase pitches relative to zone pitches (s_C >= 0 needs
    p >= z / (z + c))."""
    s = z + c
    frac = lambda a, b: a / b if b > 1e-12 else 0.0
    return max(0.5, frac(c, s), frac(z, s), frac(1 - c, 2 - s), frac(1 - z, 2 - s))


def count_rows(params: dict, res: dict, obs: pd.DataFrame, p: float) -> pd.DataFrame:
    """One row per count at this p: equilibrium vs observed, and one-count exploitability (runs per 100 pitches).
    batter gain = best plan against the observed pitcher mix minus v; pitcher gain = v minus the observed batters'
    payoff against the pitcher's best column, where the observed batter is described by his swing rates on zone and
    chase pitches (that need not be feasible at this p, so the pitcher gain can be negative: real batters out-read p)."""
    o = obs.set_index("count")
    rows = []
    for st in COUNTS:
        c, r = count_label(*st), res[st]
        A, V = r["A"], r["value"]
        qo = np.array([1 - o.loc[c, "obs_chase"], o.loc[c, "obs_chase"]])
        swing_obs = np.array([o.loc[c, "obs_swing_zone"], o.loc[c, "obs_swing_chase"]])
        obs_payoff = (1 - swing_obs) * A[0] + swing_obs * A[1]   # per pitcher column (zone, chase)
        rows.append({"p": p, "count": c, "n": int(o.loc[c, "n"]), "value": V,
                     **{f"m_{ba}_{pa}": A[i, j] for i, ba in enumerate(("take", "swing")) for j, pa in enumerate(("zone", "chase"))},
                     "eq_chase": r["q_chase"], "obs_chase": o.loc[c, "obs_chase"],
                     "s_Z": r["s_Z"], "s_C": r["s_C"],
                     "eq_swing_zone": r["swing_zone"], "obs_swing_zone": o.loc[c, "obs_swing_zone"],
                     "eq_swing_chase": r["swing_chase"], "obs_swing_chase": o.loc[c, "obs_swing_chase"],
                     "eq_swing": r["swing"], "obs_swing": o.loc[c, "obs_swing"],
                     "p_min_feasible": o.loc[c, "p_min_feasible"], "p_min_exact": o.loc[c, "p_min_exact"],
                     "batter_gain_per100": 100 * ((plan_matrix(A, p) @ qo).max() - V),
                     "pitcher_gain_per100": 100 * (V - obs_payoff.min()),
                     **{k: r[k] for k in ["s_Z_lo", "s_Z_hi", "s_C_lo", "s_C_hi", "q_chase_lo", "q_chase_hi"] if k in r}})
    return pd.DataFrame(rows)


def swing_errors(t: pd.DataFrame, obs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per count: pitch-weighted squared error of swing rates on zone and chase pitches, and the pitches weighing it."""
    o = obs.set_index("count").loc[t["count"]].reset_index()
    err = (o["n_zone"] * (t["eq_swing_zone"] - t["obs_swing_zone"]) ** 2
           + o["n_chase"] * (t["eq_swing_chase"] - t["obs_swing_chase"]) ** 2)
    return err, o["n_zone"] + o["n_chase"]


def fit_loss(t: pd.DataFrame, obs: pd.DataFrame, exclude=()) -> float:
    """The calibration target: pitch-weighted mean squared error over all 12 counts (or all but `exclude`)."""
    err, n = swing_errors(t, obs)
    keep = ~t["count"].isin(exclude).to_numpy()
    return float(err[keep].sum() / n[keep].sum())


def per_count_loss(t: pd.DataFrame, obs: pd.DataFrame) -> dict:
    err, n = swing_errors(t, obs)
    return dict(zip(t["count"], err / n))


def summarize(params: dict, res: dict, t: pd.DataFrame, obs: pd.DataFrame, emp: pd.DataFrame) -> dict:
    """Pitch-weighted summaries at one p, plus the validation targets (not used in the fit)."""
    w = t["n"] / t["n"].sum()
    n3 = t["n"].where(~t["count"].str.startswith("3"), 0)
    w3 = n3 / n3.sum()
    o = obs.set_index("count").loc[t["count"]].reset_index()
    wz, wc = o["n_zone"] / o["n_zone"].sum(), o["n_chase"] / o["n_chase"].sum()
    joint = {}
    for st in COUNTS:
        r = res[st]
        qz, qc = 1 - r["q_chase"], r["q_chase"]
        joint[st] = np.array([[qz * (1 - r["swing_zone"]), qc * (1 - r["swing_chase"])],
                              [qz * r["swing_zone"], qc * r["swing_chase"]]])
    ends = absorption(params["probs"], joint)[(0, 0)]
    e = emp.set_index("count")
    model = np.array([res[st]["value"] for st in COUNTS])
    empv = np.array([e.loc[count_label(*st), "v_emp"] for st in COUNTS])
    rel = (model - model[0]) - (empv - empv[0])
    return {"p": t["p"].iloc[0], "value_0_0": res[(0, 0)]["value"], "empirical_value_0_0": empv[0],
            "value_corr": np.corrcoef(model, empv)[0, 1], "value_mad": np.abs(model - empv).mean(),
            "value_mad_rel_00": np.abs(rel).mean(),
            "eq_chase_w": (w * t["eq_chase"]).sum(), "obs_chase_w": (w * t["obs_chase"]).sum(),
            "eq_chase_w_no_3ball": (w3 * t["eq_chase"]).sum(), "obs_chase_w_no_3ball": (w3 * t["obs_chase"]).sum(),
            "eq_swing_w": (w * t["eq_swing"]).sum(), "obs_swing_w": (w * t["obs_swing"]).sum(),
            "eq_swing_zone_w": (wz * t["eq_swing_zone"]).sum(), "obs_swing_zone_w": (wz * t["obs_swing_zone"]).sum(),
            "eq_swing_chase_w": (wc * t["eq_swing_chase"]).sum(), "obs_swing_chase_w": (wc * t["obs_swing_chase"]).sum(),
            "k_rate": ends["strikeout"], "bb_rate": ends["walk"],
            "actual_k_rate": e.loc["0-0", "emp_strikeout"], "actual_bb_rate": e.loc["0-0", "emp_walk"],
            "batter_gain_per100": (w * t["batter_gain_per100"]).sum(),
            "pitcher_gain_per100": (w * t["pitcher_gain_per100"]).sum(),
            "fit_rmse": np.sqrt(fit_loss(t, obs))}


def best_response_swings(params: dict, res: dict, obs: pd.DataFrame, p: float) -> pd.DataFrame:
    """Alternative target: the batter's best plan against the *observed* pitcher mix in each count (equilibrium
    continuation values), instead of his equilibrium plan. Ties go to the plan listed first."""
    o = obs.set_index("count")
    rows = []
    for st in COUNTS:
        c = count_label(*st)
        qo = np.array([1 - o.loc[c, "obs_chase"], o.loc[c, "obs_chase"]])
        k = int(np.argmax(plan_matrix(res[st]["A"], p) @ qo))
        sz, sc = float(k in SWING_Z), float(k in SWING_C)
        rows.append({"count": c, "eq_swing_zone": p * sz + (1 - p) * sc, "eq_swing_chase": (1 - p) * sz + p * sc,
                     "obs_swing_zone": o.loc[c, "obs_swing_zone"], "obs_swing_chase": o.loc[c, "obs_swing_chase"]})
    return pd.DataFrame(rows)


def run(cfg: dict):
    with open(params_path(cfg["seasons"]["estimate"], default_variant(cfg)), "rb") as f:
        params = pickle.load(f)
    df, *_ = load_actions(cfg["seasons"]["check"], cfg)
    obs = observed(df)
    emp = empirical_count_values(build_pa(cfg["seasons"]["check"], cfg)[1])
    emp.insert(0, "count", emp.pop("count"))

    def at(p, ranges=False):
        res = solve_reading_game(params, p, ranges)
        return res, count_rows(params, res, obs, p)

    sweep, br, grid = [], [], []
    for p in GRID:
        res, t = at(p)
        grid.append(t)
        sweep.append(summarize(params, res, t, obs, emp))
        br.append({"p": p, "br_fit_rmse": np.sqrt(fit_loss(best_response_swings(params, res, obs, p), obs)),
                   **{f"loss_{c}": l for c, l in per_count_loss(t, obs).items()}})
    sweep = pd.DataFrame(sweep).merge(pd.DataFrame(br), on="p")

    upper = sweep[sweep["p"] >= 0.5]

    def calibrate(exclude=()):
        cols = [f"loss_{c}" for c in obs["count"] if c not in exclude]
        w = obs.set_index("count").loc[[c[5:] for c in cols], ["n_zone", "n_chase"]].sum(axis=1).to_numpy()
        p0 = upper["p"].iloc[int(np.argmin(upper[cols].to_numpy() @ w))]
        return float(minimize_scalar(lambda p: fit_loss(at(p)[1], obs, exclude), method="bounded",
                                     bounds=(max(0.5, p0 - 0.01), min(1.0, p0 + 0.01)), options={"xatol": 1e-5}).x)

    p_star = calibrate()
    p_ex = calibrate(EXCLUDE_SENSITIVITY)
    p_br = float(upper.loc[upper["br_fit_rmse"].idxmin(), "p"])

    solved = {p: at(p, ranges=True) for p in (0.5, p_star, p_ex)}
    by_count = pd.concat([solved[p][1] for p in (0.5, p_star)], ignore_index=True)
    per_count_p = {c: float(upper.loc[upper[f"loss_{c}"].idxmin(), "p"]) for c in obs["count"]}
    by_count["best_p_this_count"] = by_count["count"].map(per_count_p)
    by_count["sanity_count"] = by_count["count"].isin(SANITY_COUNTS)

    s05, sst, sex = (summarize(params, *solved[p], obs, emp) for p in (0.5, p_star, p_ex))
    calib = pd.DataFrame([{"calibration": "p = 0.5 (blind core: simultaneous 2x2)", **s05},
                          {"calibration": "calibrated p* (equilibrium swing rates)", **sst},
                          {"calibration": "sensitivity: calibrated without 3-0 and 3-1", **sex}])
    calib["p_br_best_response_fit"] = p_br
    calib["br_fit_rmse_at_p_br"] = float(upper["br_fit_rmse"].min())
    calib["p_min_feasible_max"] = obs["p_min_feasible"].max()
    calib["p_min_exact_min"] = obs["p_min_exact"].min()
    calib["p_min_exact_max"] = obs["p_min_exact"].max()
    # Revealed command (decision 32): if every pitcher aims for the zone at 3-0 / 3-1, the share landing in it.
    three = obs[obs["count"].isin(["3-0", "3-1"])]
    calib["revealed_command_3_0"] = 1 - obs.set_index("count").loc["3-0", "obs_chase"]
    calib["revealed_command_3_0_3_1"] = 1 - (three["n_chase"].sum() / three["n"].sum())
    calib["per_count_p_min"] = min(per_count_p.values())
    calib["per_count_p_max"] = max(per_count_p.values())
    walks = pd.concat([walk_check(params, solved[p][0], obs, p) for p in (0.5, p_star)], ignore_index=True)
    e = emp.set_index("count")
    walks["actual_walk_rate"], walks["actual_strikeout_rate"] = e.loc["0-0", "emp_walk"], e.loc["0-0", "emp_strikeout"]
    grid = pd.concat(grid + [solved[p_star][1]], ignore_index=True).sort_values(["p", "count"], kind="stable")
    return sweep, by_count, calib, walks, grid



THREE_BALL = [(3, 0), (3, 1), (3, 2)]


def joint_from(q_chase: float, swing_zone: float, swing_chase: float) -> np.ndarray:
    """Distribution over (take, swing) x (zone, chase) from the pitcher's chase share and swing rates by location."""
    return np.array([[(1 - q_chase) * (1 - swing_zone), q_chase * (1 - swing_chase)],
                     [(1 - q_chase) * swing_zone, q_chase * swing_chase]])


def reach_three_balls(probs: dict, joint: dict) -> float:
    """P(a PA starting at 0-0 ever reaches a 3-ball count), given each count's distribution over action pairs."""
    mass = {st: 0.0 for st in COUNTS}
    mass[(0, 0)] = 1.0
    hit = 0.0
    for b in range(4):
        for s in range(3):
            if b == 3:
                hit += mass[(b, s)]
                continue
            pi = np.einsum("ij,ijk->k", joint[(b, s)], np.asarray(probs[(b, s)], float))
            m = mass[(b, s)] / (1 - (pi[_O["foul"]] if s == 2 else 0.0))   # two-strike fouls loop back
            mass[(b + 1, s)] += m * pi[_O["ball"]]
            if s < 2:
                mass[(b, s + 1)] += m * (pi[_O["cstrike"]] + pi[_O["whiff"]] + pi[_O["foul"]])
    return hit


def walk_check(params: dict, res: dict, obs: pd.DataFrame, p: float) -> pd.DataFrame:
    """How PAs end from 0-0 when the 3-ball counts are played the real way and every other count the equilibrium
    way (decision 32): does the missing-walks failure live in the 3-ball counts, and on which side?"""
    o = obs.set_index("count")
    eq = {st: joint_from(res[st]["q_chase"], res[st]["swing_zone"], res[st]["swing_chase"]) for st in COUNTS}
    real = {st: joint_from(o.loc[count_label(*st), "obs_chase"], o.loc[count_label(*st), "obs_swing_zone"],
                           o.loc[count_label(*st), "obs_swing_chase"]) for st in COUNTS}
    pitcher_only = {st: joint_from(o.loc[count_label(*st), "obs_chase"], res[st]["swing_zone"], res[st]["swing_chase"])
                    for st in COUNTS}
    versions = {"equilibrium everywhere": eq,
                "real pitchers at 3 balls, equilibrium elsewhere": {**eq, **{st: pitcher_only[st] for st in THREE_BALL}},
                "real pitchers and batters at 3 balls, equilibrium elsewhere": {**eq, **{st: real[st] for st in THREE_BALL}},
                "real play everywhere (reference)": real}
    rows = []
    for name, joint in versions.items():
        ends = absorption(params["probs"], joint)[(0, 0)]
        rows.append({"p": p, "version": name, "walk_rate": ends["walk"], "strikeout_rate": ends["strikeout"],
                     "inplay_rate": ends["inplay"], "reach_3_balls": reach_three_balls(params["probs"], joint)})
    return pd.DataFrame(rows)


_BOOT = {}
BOOT_REPS = 50
BOOT_GRID = np.round(np.arange(0.60, 0.801, 0.01), 2)


def _boot_init(df, game_idx, n_games, const, k, seed):
    _BOOT.update(df=df, game_idx=game_idx, n_games=n_games, const=const, k=k, seed=seed)


def _boot_rep(r: int) -> dict:
    """Resample games, re-estimate the game and the observed swing rates, refit p*, and record the headline gap."""
    B = _BOOT
    rng = np.random.default_rng(B["seed"] + r)
    w = np.bincount(rng.integers(0, B["n_games"], B["n_games"]), minlength=B["n_games"])[B["game_idx"]]
    params = estimate_params(B["df"], B["const"], ["take", "swing"], ["zone", "chase"], B["k"], weights=w)
    obs = observed(B["df"], w)
    loss = lambda p: fit_loss(count_rows(params, solve_reading_game(params, p), obs, p), obs)
    p0 = BOOT_GRID[int(np.argmin([loss(p) for p in BOOT_GRID]))]
    p_star = float(minimize_scalar(loss, bounds=(p0 - 0.01, p0 + 0.01), method="bounded", options={"xatol": 1e-4}).x)
    t = count_rows(params, solve_reading_game(params, p_star), obs, p_star)
    wt = t["n"] / t["n"].sum()
    return {"rep": r, "p_star": p_star, "eq_chase_w": (wt * t["eq_chase"]).sum(), "obs_chase_w": (wt * t["obs_chase"]).sum()}


def bootstrap(cfg: dict, reps: int = BOOT_REPS, workers: int = 4) -> pd.DataFrame:
    season = cfg["seasons"]["estimate"]
    df, *_ = load_actions(season, cfg)
    games, idx = np.unique(df["game_pk"].to_numpy(), return_inverse=True)
    init = (df, idx, len(games), cfg["constants"][season], cfg["shrink_k"], cfg["seed"])
    with mp.get_context("fork").Pool(workers, initializer=_boot_init, initargs=init) as pool:
        return pd.DataFrame(pool.map(_boot_rep, range(reps)))


def main():
    cfg = load_config()
    sweep, by_count, calib, walks, grid = run(cfg)
    grid.to_csv(TABLES / "reading_grid.csv", index=False)
    walks.to_csv(TABLES / "reading_walk_check.csv", index=False)
    sweep.drop(columns=[c for c in sweep if c.startswith("loss_")]).to_csv(TABLES / "reading_sweep.csv", index=False)
    by_count.to_csv(TABLES / "reading_by_count.csv", index=False)
    boot = bootstrap(cfg)
    boot.to_csv(TABLES / "reading_bootstrap.csv", index=False)
    gap = boot["eq_chase_w"] - boot["obs_chase_w"]
    calib["p_star_p05"], calib["p_star_p95"] = boot["p_star"].quantile([0.05, 0.95]).to_numpy()
    calib["gap_out_of_zone_p05"], calib["gap_out_of_zone_p95"] = gap.quantile([0.05, 0.95]).to_numpy()
    calib["share_reps_eq_below_observed"] = (gap < 0).mean()
    calib["bootstrap_reps"] = len(boot)
    calib.to_csv(TABLES / "reading_calibration.csv", index=False)
    print(calib.T.to_string())
    cols = ["p", "count", "eq_swing_zone", "obs_swing_zone", "eq_swing_chase", "obs_swing_chase", "eq_swing",
            "obs_swing", "eq_chase", "obs_chase", "best_p_this_count"]
    print(by_count[by_count["sanity_count"]][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
