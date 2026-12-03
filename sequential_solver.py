#!/usr/bin/env python3
"""
Full baseball game: the batter picks a plan (action if guess Z, action if guess C),
the pitcher picks one mix over Z/C without seeing the guess.

Batter payoffs (zero-sum), rows S,T and columns Z,C:
    [[a, b],
     [c, d]]
p = probability the batter's guess is correct.

Usage:  python full_game.py a b c d p
        python full_game.py 0.3 -0.1 -0.15 0.0 0.7
Requires: numpy, scipy
"""
import sys
import numpy as np
from scipy.optimize import linprog


def solve_zero_sum(M):
    """Row player (batter) maximizes M[i][j]. Returns (value, row_mix, col_mix)."""
    M = np.asarray(M, dtype=float)
    m, n = M.shape
    shift = 1 - M.min()              # make all entries positive
    B = M + shift

    r = linprog(np.ones(m), A_ub=-B.T, b_ub=-np.ones(n), bounds=(0, None))
    v = 1 / r.x.sum()
    row = r.x * v

    c = linprog(-np.ones(n), A_ub=B, b_ub=np.ones(m), bounds=(0, None))
    col = c.x / c.x.sum()
    return v - shift, row, col


def full_game(A, p):
    """Build the 4x2 matrix. Plans are (action if guess Z, action if guess C)."""
    A = np.asarray(A, dtype=float).reshape(2, 2)     # rows S=0,T=1 ; cols Z=0,C=1
    acts = "ST"
    plans, rows = [], []
    for i in (0, 1):                 # action if guess Z
        for j in (0, 1):             # action if guess C
            plans.append((acts[i], acts[j]))
            vs_Z = p * A[i, 0] + (1 - p) * A[j, 0]
            vs_C = (1 - p) * A[i, 1] + p * A[j, 1]
            rows.append([vs_Z, vs_C])
    return plans, np.array(rows)


def main(A, p):
    plans, M = full_game(A, p)
    v, x, y = solve_zero_sum(M)

    print("4x2 payoff matrix (batter):")
    print(f"{'plan':>10}  {'Z':>9}  {'C':>9}")
    for (g, h), row in zip(plans, M):
        print(f"{'(' + g + ',' + h + ')':>10}  {row[0]:9.4f}  {row[1]:9.4f}")

    print("\nBatter mix over plans:")
    for (g, h), q in zip(plans, x):
        if q > 1e-9:
            print(f"  ({g},{h}): {q:.4f}")

    swing_given_Z = sum(q for (g, _), q in zip(plans, x) if g == "S")
    swing_given_C = sum(q for (_, h), q in zip(plans, x) if h == "S")
    print(f"\nP(swing | guess Z) = {swing_given_Z:.4f}")
    print(f"P(swing | guess C) = {swing_given_C:.4f}")

    print(f"\nPitcher: P(Z) = {y[0]:.4f}, P(C) = {y[1]:.4f}")
    print(f"Value of the game to the batter: {v:.4f}")


if __name__ == "__main__":
    if len(sys.argv) == 6:
        a = list(map(float, sys.argv[1:5]))
        p = float(sys.argv[5])
    else:
        a, p = [0.3, -0.1, -0.15, 0.0], 0.7
        print("No args given; using example payoffs.\n")
    main(a, p)
