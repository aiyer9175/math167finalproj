import pandas as pd
import pytest

from src.situations import RUNNERS, add_payoffs, forced_walk, re24, re24_checks


def toy_re():
    # RE rises with runners (by count of runners) and falls with outs.
    rows = [{"outs": o, "runners": r, "re": (1 + sum(c != "-" for c in r)) * (3 - o) / 3, "n": 1}
            for o in range(3) for r in RUNNERS]
    return pd.DataFrame(rows)


def test_forced_walk():
    r = toy_re().set_index(["outs", "runners"])["re"]
    assert forced_walk(0, "---", r) == pytest.approx(r[(0, "1--")] - r[(0, "---")])
    assert forced_walk(1, "-2-", r) == pytest.approx(r[(1, "12-")] - r[(1, "-2-")])   # runner on 2nd not forced
    assert forced_walk(2, "123", r) == pytest.approx(1.0)                              # same state, one run


def test_re24_checks_and_payoffs():
    re = toy_re()
    assert re24_checks(re) == {"more_outs_lower": True, "adding_runner_higher": True}
    # One half-inning: solo home run with nobody on and 0 out, then three outs.
    pa = pd.DataFrame({"outs": [0, 0, 1, 2], "runners": ["---"] * 4, "runs": [1.0, 0, 0, 0],
                       "next_outs": [0, 1, 2, None], "next_runners": ["---", "---", "---", None]})
    out = add_payoffs(pa, re)
    assert out["payoff"].iloc[0] == pytest.approx(1.0)                                 # RE unchanged + 1 run
    assert out["payoff"].iloc[3] == pytest.approx(-re.set_index(["outs", "runners"])["re"][(2, "---")])


def test_re24_excludes_walkoff_halves():
    pa = pd.DataFrame({"outs": [0, 0], "runners": ["---", "---"], "half_runs_to_end": [1.0, 3.0],
                       "walkoff_half": [False, True]})
    assert re24(pa).set_index(["outs", "runners"])["re"][(0, "---")] == 1.0
