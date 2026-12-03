#!/usr/bin/env python3
"""
Solve the pitcher/batter guessing game for every baseball game state
(outs x count x runners on base = 3 x 12 x 8 = 288 states).

Uses full_game.py (same folder) for the 4x2 full game and the LP solver.

How the model works
-------------------
V(state) = expected runs scored from this state to the end of the inning,
           from the batter's side (batter maximizes, pitcher minimizes).

For each state, the batter's 2x2 payoff matrix A (rows S,T; cols Z,C) is
    A[bat][pit] = sum over pitch results r of  P(r | pit, bat) * value(r)
where value(r) is either a terminal value (walk, strikeout, ball in play ->
runs scored + run expectancy of the new outs/bases state) or V of the next
count (ball, strike, foul).  A is then plugged into the full game with guess
accuracy p, and V(state) is that game's value.

States are solved backward by count.  At two strikes a foul returns to the same
state, so those states are solved by fixed-point iteration.

Everything in the "MODEL PARAMETERS" block is a placeholder -- replace it with
estimates from real data (Statcast etc.) for your project.

Usage:
    python solve_states.py                         # all states, p = 0.7
    python solve_states.py --p 0.5 0.7 0.9         # compare several p
    python solve_states.py --outs 1 --count 3-2    # filter (any combination)
    python solve_states.py --bases 1-3 --csv out.csv
Bases are written as three characters: ---, 1--, -2-, --3, 12-, 1-3, -23, 123
(for bases empty use --bases empty or --bases=--- , since a bare --- looks like a flag)
Requires: numpy, scipy
"""
import argparse
import csv

from sequential_solver import full_game, solve_zero_sum

# ======================= MODEL PARAMETERS (placeholders) =======================

# P(pitch result | pitcher action, batter action)
PITCH = {
    ("Z", "S"): {"whiff": 0.15, "foul": 0.25, "in_play": 0.60},
    ("Z", "T"): {"ball": 0.08, "called_strike": 0.92},
    ("C", "S"): {"whiff": 0.50, "foul": 0.20, "in_play": 0.30},
    ("C", "T"): {"ball": 0.95, "called_strike": 0.05},
}

# P(result of ball in play | pitch type)
IN_PLAY = {
    "Z": {"out": 0.700, "single": 0.170, "double": 0.060, "triple": 0.005, "hr": 0.065},
    "C": {"out": 0.860, "single": 0.090, "double": 0.030, "triple": 0.000, "hr": 0.020},
}

# Run expectancy by outs and bases (approximate RE24 values), used as the
# terminal value once a plate appearance ends.
BASE_LABELS = ["---", "1--", "-2-", "--3", "12-", "1-3", "-23", "123"]
RE_ROWS = [
    [0.481, 0.859, 1.100, 1.350, 1.437, 1.784, 1.964, 2.292],  # 0 outs
    [0.254, 0.509, 0.664, 0.950, 0.884, 1.130, 1.376, 1.541],  # 1 out
    [0.098, 0.224, 0.319, 0.353, 0.429, 0.478, 0.580, 0.752],  # 2 outs
]

# Simplifications: no steals, wild pitches, double plays, sacrifice flies,
# HBP, or extra bases on hits.  Outs in play leave runners where they are.
# ===============================================================================


def parse_bases(s):
    """'1-3' -> bitmask (bit0 = 1B, bit1 = 2B, bit2 = 3B). 'empty' = bases empty."""
    if s in ("empty", "none"):
        return 0
    return (1 if s[0] == "1" else 0) | (2 if s[1] == "2" else 0) | (4 if s[2] == "3" else 0)


def label(mask):
    return ("1" if mask & 1 else "-") + ("2" if mask & 2 else "-") + ("3" if mask & 4 else "-")


RE = {(o, parse_bases(lab)): RE_ROWS[o][k]
      for o in range(3) for k, lab in enumerate(BASE_LABELS)}


def re_end(outs, bases):
    return 0.0 if outs >= 3 else RE[(outs, bases)]


def runners(bases):
    return bases & 1, (bases >> 1) & 1, (bases >> 2) & 1


def walk(bases):
    b1, b2, b3 = runners(bases)
    runs = int(b1 and b2 and b3)
    new = 1 | (2 if (b1 or b2) else 0) | (4 if (b3 or (b1 and b2)) else 0)
    return new, runs


def in_play_result(res, bases):
    """Returns (new_bases, runs_scored, outs_added)."""
    b1, b2, b3 = runners(bases)
    if res == "out":
        return bases, 0, 1
    if res == "single":
        return 1 | (2 if b1 else 0), b2 + b3, 0
    if res == "double":
        return 2 | (4 if b1 else 0), b2 + b3, 0
    if res == "triple":
        return 4, b1 + b2 + b3, 0
    if res == "hr":
        return 0, b1 + b2 + b3 + 1, 0
    raise ValueError(res)


def result_value(res, pit, outs, balls, strikes, bases, V, self_val):
    """Expected runs (rest of inning) after one pitch result."""
    if res == "ball":
        if balls == 3:
            nb, runs = walk(bases)
            return runs + re_end(outs, nb)
        return V[(outs, balls + 1, strikes, bases)]
    if res in ("called_strike", "whiff"):
        if strikes == 2:                                   # strikeout
            return re_end(outs + 1, bases)
        return V[(outs, balls, strikes + 1, bases)]
    if res == "foul":
        if strikes == 2:                                   # count unchanged
            return self_val
        return V[(outs, balls, strikes + 1, bases)]
    if res == "in_play":
        ev = 0.0
        for r, pr in IN_PLAY[pit].items():
            nb, runs, dout = in_play_result(r, bases)
            ev += pr * (runs + re_end(outs + dout, nb))
        return ev
    raise ValueError(res)


def batter_matrix(outs, balls, strikes, bases, V, self_val=0.0):
    """2x2 payoff matrix (rows S,T; cols Z,C) in expected runs."""
    A = [[0.0, 0.0], [0.0, 0.0]]
    for i, bat in enumerate("ST"):
        for j, pit in enumerate("ZC"):
            A[i][j] = sum(pr * result_value(res, pit, outs, balls, strikes, bases, V, self_val)
                          for res, pr in PITCH[(pit, bat)].items())
    return A


def solve_matrix(A, p):
    """Solve the full game for a 2x2 matrix A using full_game.py."""
    plans, M = full_game(A, p)
    v, x, y = solve_zero_sum(M)
    return {
        "value": float(v),
        "pitch_Z": float(y[0]),
        "swing_given_Z": float(sum(q for (g, _), q in zip(plans, x) if g == "S")),
        "swing_given_C": float(sum(q for (_, h), q in zip(plans, x) if h == "S")),
        "plan_mix": {f"({g},{h})": round(float(q), 4) for (g, h), q in zip(plans, x) if q > 1e-9},
    }


def solve_all(p):
    """Backward induction over all states for a given p. Returns {state: result}."""
    V, sol = {}, {}
    for outs in range(3):
        for bases in range(8):
            for balls in (3, 2, 1, 0):
                for strikes in (2, 1, 0):
                    key = (outs, balls, strikes, bases)
                    if strikes == 2:                       # foul loops back: fixed point
                        x = re_end(outs, bases)
                        for _ in range(200):
                            res = solve_matrix(batter_matrix(*key, V, x), p)
                            if abs(res["value"] - x) < 1e-10:
                                break
                            x = res["value"]
                    else:
                        res = solve_matrix(batter_matrix(*key, V), p)
                    V[key] = res["value"]
                    sol[key] = res
    return sol


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=float, nargs="+", default=[0.7], help="guess accuracy(ies)")
    ap.add_argument("--outs", type=int, choices=[0, 1, 2])
    ap.add_argument("--count", help="balls-strikes, e.g. 3-2")
    ap.add_argument("--bases", help="e.g. 1-3")
    ap.add_argument("--csv", help="write the filtered rows to this CSV file")
    args = ap.parse_args()

    rows = []
    for p in args.p:
        sol = solve_all(p)
        for (outs, balls, strikes, bases), r in sorted(sol.items(), key=lambda kv: (kv[0][0], kv[0][3], kv[0][1], kv[0][2])):
            if args.outs is not None and outs != args.outs:
                continue
            if args.count and args.count != f"{balls}-{strikes}":
                continue
            if args.bases and parse_bases(args.bases) != bases:
                continue
            rows.append({
                "p": p, "outs": outs, "count": f"{balls}-{strikes}", "bases": label(bases),
                "exp_runs": r["value"], "vs_RE24": r["value"] - re_end(outs, bases),
                "pitcher_P_Z": r["pitch_Z"],
                "swing_if_guess_Z": r["swing_given_Z"], "swing_if_guess_C": r["swing_given_C"],
                "plan_mix": r["plan_mix"],
            })

    cols = list(rows[0].keys()) if rows else []
    print(f"{'p':>5} {'outs':>4} {'count':>5} {'bases':>5} {'E[runs]':>8} {'vsRE24':>8} "
          f"{'P(Z)':>7} {'swing|Z':>8} {'swing|C':>8}")
    for r in rows:
        print(f"{r['p']:5.2f} {r['outs']:4d} {r['count']:>5} {r['bases']:>5} {r['exp_runs']:8.3f} "
              f"{r['vs_RE24']:8.3f} {r['pitcher_P_Z']:7.3f} {r['swing_if_guess_Z']:8.3f} "
              f"{r['swing_if_guess_C']:8.3f}")
        # print(f"{'':>6}plans (if guess Z, if guess C): {r['plan_mix']}")
        print(f"{'':>6}plans: {r['plan_mix']}")

    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
