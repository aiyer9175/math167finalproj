"""
count_game.py: solve the at-bat as a zero-sum stochastic game over the ball-strike count.

Model (Shapley 1953; Ferguson, "A Course in Game Theory", Part II, Sec. 12.5)
--------------------------------------------------------------------------
* States: counts (b, s), 0 <= b < MAX_BALLS, 0 <= s < MAX_STRIKES (12 states for real baseball).
* In each state the batter (row player, MAXIMIZES runs) picks a row i and the pitcher
  (column player, MINIMIZES) picks a column j simultaneously.
* The pitch then has one of six outcomes, with probabilities estimated from data:
      ball, cstrike (called strike), whiff (swinging strike incl. foul tip),
      foul, inplay, hbp
* Transitions:
      ball            -> (b+1, s), or a WALK if b+1 == MAX_BALLS
      cstrike / whiff -> (b, s+1), or a STRIKEOUT if s+1 == MAX_STRIKES
      foul            -> (b, s+1) if s+1 < MAX_STRIKES, else stays in (b, s)   <- the only loop
      inplay, hbp     -> terminal
* Payoffs are paid only at terminal outcomes (runs above average, batter's perspective):
      walk_val, k_val, hbp_val, and inplay_val[i, j] (mean xwOBA-based run value of balls in
      play for that action pair in that count).

Shapley's theorem: the values v(b, s) are the unique solution of
      v(b, s) = Val[ A0(b, s) + sum over next states of P * v(next) + v(b, s) * F(b, s) ]
where F holds the foul probabilities that loop back (two-strike counts only).
We solve by backward induction from the highest counts; a two-strike count is solved as a
one-dimensional fixed point v = Val(A + v F) by bisection (Val is monotone in v with slope < 1).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

OUTCOMES = ("ball", "cstrike", "whiff", "foul", "inplay", "hbp")
_O = {o: k for k, o in enumerate(OUTCOMES)}


# ---------------------------------------------------------------------------
# 1. One zero-sum matrix game (the course LP, Lectures 14-15)
# ---------------------------------------------------------------------------
def solve_matrix_game(A: np.ndarray):
    """Value and optimal mixed strategies of the zero-sum game with payoff matrix A
    (row player maximizes). Returns (v, p, q).

    P1's LP:  max V  s.t.  A^T p >= V 1,  sum p = 1,  p >= 0
    P2's LP:  min W  s.t.  A q   <= W 1,  sum q = 1,  q >= 0   (strong duality: V = W)
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    r1 = linprog(np.r_[np.zeros(m), -1.0], A_ub=np.c_[-A.T, np.ones(n)], b_ub=np.zeros(n),
                 A_eq=np.r_[np.ones(m), 0.0][None, :], b_eq=[1.0],
                 bounds=[(0, None)] * m + [(None, None)], method="highs")
    r2 = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.c_[A, -np.ones(m)], b_ub=np.zeros(m),
                 A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[1.0],
                 bounds=[(0, None)] * n + [(None, None)], method="highs")
    if not (r1.success and r2.success):
        raise RuntimeError("LP failed: " + r1.message + " / " + r2.message)
    p, V = np.clip(r1.x[:m], 0, None), r1.x[m]
    q, W = np.clip(r2.x[:n], 0, None), r2.x[n]
    assert abs(V - W) < 1e-7, (V, W)          # strong duality / von Neumann
    return V, p / p.sum(), q / q.sum()


# ---------------------------------------------------------------------------
# 2. A state that can loop back to itself:  v = Val(A0 + v F)
# ---------------------------------------------------------------------------
def solve_self_loop(A0: np.ndarray, F: np.ndarray, tol: float = 1e-12):
    """Solve v = Val(A0 + v*F) for a single state whose (i, j) pair returns to the same
    state with probability F[i, j] < 1. Returns (v, p, q, A_at_v).

    g(v) = Val(A0 + vF) - v is strictly decreasing (Val is monotone in v with slope at
    most max F < 1), so the root is unique and bisection finds it.
    """
    A0, F = np.asarray(A0, float), np.asarray(F, float)
    f = F.max()
    if f >= 1:
        raise ValueError("a loop probability is >= 1; the state never ends")
    M = np.abs(A0).max() / (1 - f) + 1.0
    lo, hi = -M, M
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if solve_matrix_game(A0 + mid * F)[0] - mid > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    v = 0.5 * (lo + hi)
    V, p, q = solve_matrix_game(A0 + v * F)
    return V, p, q, A0 + v * F


# ---------------------------------------------------------------------------
# 3. The full count game
# ---------------------------------------------------------------------------
@dataclass
class CountGameSolution:
    batter_actions: list
    pitcher_actions: list
    value: dict = field(default_factory=dict)     # (b, s) -> v
    p: dict = field(default_factory=dict)         # (b, s) -> batter's optimal mix
    q: dict = field(default_factory=dict)         # (b, s) -> pitcher's optimal mix
    matrix: dict = field(default_factory=dict)    # (b, s) -> effective payoff matrix at the solution

    def table(self):
        """Tidy pandas DataFrame: one row per count with value and both mixes."""
        import pandas as pd
        rows = []
        for (b, s) in sorted(self.value):
            row = {"count": f"{b}-{s}", "balls": b, "strikes": s, "value": self.value[(b, s)]}
            row.update({f"p_{a}": x for a, x in zip(self.batter_actions, self.p[(b, s)])})
            row.update({f"q_{a}": x for a, x in zip(self.pitcher_actions, self.q[(b, s)])})
            rows.append(row)
        return pd.DataFrame(rows)


def solve_count_game(probs: dict, inplay_val: dict, walk_val: float, k_val: float,
                     hbp_val: float | None = None, batter_actions=None, pitcher_actions=None,
                     max_balls: int = 4, max_strikes: int = 3) -> CountGameSolution:
    """Solve the count stochastic game by backward induction.

    probs[(b, s)]      : array (n_batter, n_pitcher, 6), outcome probabilities in OUTCOMES order;
                         each [i, j, :] must sum to 1.
    inplay_val[(b, s)] : array (n_batter, n_pitcher), mean run value of a ball in play.
                         Entries where P(inplay) = 0 are ignored (use 0 or NaN).
    walk_val, k_val    : run values of a walk and a strikeout. hbp_val defaults to walk_val.
    """
    hbp_val = walk_val if hbp_val is None else hbp_val
    states = [(b, s) for b in range(max_balls) for s in range(max_strikes)]
    missing = [st for st in states if st not in probs or st not in inplay_val]
    if missing:
        raise KeyError(f"missing counts: {missing}")
    nB, nP = np.asarray(probs[states[0]]).shape[:2]
    batter_actions = list(batter_actions or [f"b{i}" for i in range(nB)])
    pitcher_actions = list(pitcher_actions or [f"p{j}" for j in range(nP)])
    sol = CountGameSolution(batter_actions, pitcher_actions)

    # Backward order: a count only depends on (b+1, s), (b, s+1) and itself.
    for b in reversed(range(max_balls)):
        for s in reversed(range(max_strikes)):
            P = np.asarray(probs[(b, s)], float)
            if P.shape != (nB, nP, len(OUTCOMES)):
                raise ValueError(f"probs[{(b, s)}] has shape {P.shape}")
            if not np.allclose(P.sum(axis=2), 1, atol=1e-6):
                raise ValueError(f"outcome probabilities at {(b, s)} do not sum to 1")
            ipv = np.nan_to_num(np.asarray(inplay_val[(b, s)], float))
            pb, pcs, pw, pf, pip, phb = (P[:, :, _O[o]] for o in OUTCOMES)
            pstrike = pcs + pw

            # ball
            A0 = pb * (walk_val if b + 1 == max_balls else sol.value[(b + 1, s)])
            # called strike / whiff
            A0 = A0 + pstrike * (k_val if s + 1 == max_strikes else sol.value[(b, s + 1)])
            # terminal: in play, hbp
            A0 = A0 + pip * ipv + phb * hbp_val
            # foul
            if s + 1 < max_strikes:
                A0 = A0 + pf * sol.value[(b, s + 1)]
                V, p, q = solve_matrix_game(A0)
                A_eff = A0
            else:
                V, p, q, A_eff = solve_self_loop(A0, pf)
            sol.value[(b, s)], sol.p[(b, s)], sol.q[(b, s)], sol.matrix[(b, s)] = V, p, q, A_eff
    return sol


# ---------------------------------------------------------------------------
# 4. Comparing with observed behaviour
# ---------------------------------------------------------------------------
def exploitability(A: np.ndarray, v: float, p_obs: np.ndarray, q_obs: np.ndarray):
    """One-count exploitability of the observed mixes against the equilibrium continuation.

    batter_gain  = max_i (A q_obs)_i - v   : runs a best-responding batter gains vs real pitchers
    pitcher_gain = v - min_j (p_obs^T A)_j : runs a best-responding pitcher saves vs real batters
    Both are >= 0 (Equilibrium Theorem) and 0 when the observed mix is optimal.
    """
    A = np.asarray(A, float)
    return float((A @ q_obs).max() - v), float(v - (p_obs @ A).min())


def check_equilibrium(A: np.ndarray, v: float, p: np.ndarray, q: np.ndarray, tol: float = 1e-7):
    """Equilibrium Theorem check: every column scores >= v against p; every row <= v against q."""
    A = np.asarray(A, float)
    return bool((p @ A >= v - tol).all() and (A @ q <= v + tol).all())


def solved_count_game_is_consistent(sol: CountGameSolution, tol: float = 1e-7) -> bool:
    """Shapley-equation and Equilibrium-Theorem check for every count."""
    return all(check_equilibrium(sol.matrix[st], sol.value[st], sol.p[st], sol.q[st], tol)
               for st in sol.value)


# ---------------------------------------------------------------------------
# 5. ALL Nash equilibria (the project asks for all of them)
# ---------------------------------------------------------------------------
# In a zero-sum game the set of Nash equilibria is  P* x Q*, where
#   P* = {p in simplex : p^T A >= v 1}   (all optimal batter mixes)
#   Q* = {q in simplex : A q   <= v 1}   (all optimal pitcher mixes)
# Both sets are convex polytopes, every equilibrium pays exactly v, and equilibria are
# interchangeable: so no equilibrium is "more beneficial" than another for either player.
# For the stochastic game (Shapley), the stationary equilibria are, count by count, P*(s) x Q*(s)
# of the effective matrix sol.matrix[s] at the solved values.

def optimal_strategy_ranges(A: np.ndarray, v: float, tol: float = 1e-9):
    """For each pure strategy, the min and max probability it can have in ANY optimal mix.

    Returns (p_lo, p_hi, q_lo, q_hi). The equilibrium is unique iff p_lo == p_hi and q_lo == q_hi
    (up to tolerance). Each bound is one small LP over the optimal set.
    """
    A = np.asarray(A, float)
    m, n = A.shape

    def bounds(n_vars, G, h):
        # optimal set:  G x <= h,  sum x = 1,  x >= 0 ; minimize / maximize each coordinate
        lo, hi = np.zeros(n_vars), np.zeros(n_vars)
        for k in range(n_vars):
            c = np.zeros(n_vars); c[k] = 1.0
            for sign, out in ((1.0, lo), (-1.0, hi)):
                r = linprog(sign * c, A_ub=G, b_ub=h, A_eq=np.ones((1, n_vars)), b_eq=[1.0],
                            bounds=[(0, None)] * n_vars, method="highs")
                if not r.success:
                    raise RuntimeError(f"optimal-set LP failed: {r.message}")
                out[k] = r.x[k]
        return np.clip(lo, 0, 1), np.clip(hi, 0, 1)

    p_lo, p_hi = bounds(m, -A.T, -(v - tol) * np.ones(n))   # p^T A >= v
    q_lo, q_hi = bounds(n, A, (v + tol) * np.ones(m))       # A q   <= v
    return p_lo, p_hi, q_lo, q_hi


def saddle_points(A: np.ndarray, tol: float = 1e-9):
    """Pure-strategy equilibria: cells that are the minimum of their row and the maximum of
    their column (row player maximizes). Returns a list of (i, j)."""
    A = np.asarray(A, float)
    return [(i, j) for i in range(A.shape[0]) for j in range(A.shape[1])
            if A[i, j] <= A[i].min() + tol and A[i, j] >= A[:, j].max() - tol]


def all_equilibria_table(sol: CountGameSolution, tol: float = 1e-6):
    """One row per (count, player, action): equilibrium probability found by the LP, the range over
    ALL optimal mixes, whether that count's equilibrium is unique, and any saddle points."""
    import pandas as pd
    rows = []
    for st in sorted(sol.value):
        A, v = sol.matrix[st], sol.value[st]
        p_lo, p_hi, q_lo, q_hi = optimal_strategy_ranges(A, v)
        unique = bool(np.all(p_hi - p_lo < tol) and np.all(q_hi - q_lo < tol))
        saddles = [(sol.batter_actions[i], sol.pitcher_actions[j]) for i, j in saddle_points(A)]
        for player, acts, x, lo, hi in (("batter", sol.batter_actions, sol.p[st], p_lo, p_hi),
                                         ("pitcher", sol.pitcher_actions, sol.q[st], q_lo, q_hi)):
            for a, xi, l, h in zip(acts, x, lo, hi):
                rows.append({"count": f"{st[0]}-{st[1]}", "player": player, "action": a,
                             "lp_prob": xi, "min_prob": l, "max_prob": h,
                             "count_unique": unique, "saddle_points": saddles, "value": v})
    return pd.DataFrame(rows)
