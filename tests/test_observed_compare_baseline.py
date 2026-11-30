import numpy as np
import pandas as pd
import pytest

from count_game import OUTCOMES
from src.baseline import pooled_matrix, solve_pooled
from src.compare import absorption, dependence_table
from src.estimate import COUNTS
from src.observed import empirical_count_values, observed_mix, pa_outcomes

CONST = {"lg_woba": 0.3, "woba_scale": 1.25, "wBB": 0.7, "wHBP": 0.75}


def raw_pitch(pa, n, b, s, desc, events=None, xwoba=np.nan, des=""):
    return dict(game_pk=1, at_bat_number=pa, pitch_number=n, balls=b, strikes=s, description=desc, events=events,
                des=des, estimated_woba_using_speedangle=xwoba, woba_value=np.nan)


def test_plate_appearances_and_empirical_values_by_hand():
    rows = [
        # PA 1: ball, called strike, then a ball in play with xwOBA 0.8 -> (0.8 - 0.3) / 1.25 = 0.4
        raw_pitch(1, 1, 0, 0, "ball"), raw_pitch(1, 2, 1, 0, "called_strike"),
        raw_pitch(1, 3, 1, 1, "hit_into_play", "single", 0.8),
        # PA 2: four balls -> walk, (0.7 - 0.3) / 1.25 = 0.32
        raw_pitch(2, 1, 0, 0, "ball"), raw_pitch(2, 2, 1, 0, "ball"), raw_pitch(2, 3, 2, 0, "ball"),
        raw_pitch(2, 4, 3, 0, "ball", "walk"),
        # PA 3: intentional walk (dropped). PA 4: bunt attempt then strikeout (dropped).
        raw_pitch(3, 1, 0, 0, "intent_ball", "intent_walk"),
        raw_pitch(4, 1, 0, 0, "foul_bunt"), raw_pitch(4, 2, 0, 1, "swinging_strike"),
        raw_pitch(4, 3, 0, 2, "swinging_strike", "strikeout"),
    ]
    pa, visits, drops = pa_outcomes(pd.DataFrame(rows), CONST)
    assert pa.set_index("at_bat_number")["value"].to_dict() == pytest.approx({1: 0.4, 2: 0.32})
    dropped = drops.set_index("step")["n_dropped"]
    assert dropped["intentional walk"] == 1 and dropped["PA with a bunt attempt"] == 1
    v = empirical_count_values(visits).set_index("count")
    assert v.loc["0-0", "v_emp"] == pytest.approx(0.36)   # both PAs pass through 0-0
    assert v.loc["1-1", "v_emp"] == pytest.approx(0.4)    # only PA 1
    assert v.loc["3-0", "emp_walk"] == 1.0


def test_observed_mix_shares():
    df = pd.DataFrame({"balls": [0, 0, 0, 0], "strikes": [0] * 4, "b_act": ["take", "swing", "swing", "take"],
                       "p_act": ["zone", "zone", "chase", "zone"]})
    o = observed_mix(df, ["take", "swing"], ["zone", "chase"]).set_index("count")
    assert o.loc["0-0", "p_swing"] == 0.5 and o.loc["0-0", "q_chase"] == 0.25 and o.loc["0-0", "n"] == 4


def onehot(outcome):
    P = np.zeros((1, 1, len(OUTCOMES)))
    P[0, 0, OUTCOMES.index(outcome)] = 1
    return P


def test_absorption_extremes():
    joint = {st: np.ones((1, 1)) for st in COUNTS}
    walks = absorption({st: onehot("ball") for st in COUNTS}, joint)
    assert all(walks[st]["walk"] == pytest.approx(1) for st in COUNTS)
    ks = absorption({st: onehot("whiff") for st in COUNTS}, joint)
    assert all(ks[st]["strikeout"] == pytest.approx(1) for st in COUNTS)
    # Two-strike loop: half fouls, half in play -> always ends in play.
    P = np.zeros((1, 1, len(OUTCOMES)))
    P[0, 0, OUTCOMES.index("foul")] = P[0, 0, OUTCOMES.index("inplay")] = 0.5
    loop = absorption({st: P for st in COUNTS}, joint)
    assert loop[(0, 2)]["inplay"] == pytest.approx(1)


def test_dependence_ratio_is_one_under_independence():
    b = ["take", "swing"] * 2
    p = ["zone", "zone", "chase", "chase"]
    df = pd.DataFrame({"balls": 0, "strikes": 0, "b_act": b, "p_act": p})
    d = dependence_table(df, ["take", "swing"], ["zone", "chase"])
    assert np.allclose(d[d["count"] == "0-0"]["ratio"], 1)


def test_pooled_baseline_matching_pennies():
    df = pd.DataFrame({"b_act": ["take", "take", "swing", "swing"], "p_act": ["zone", "chase", "zone", "chase"],
                       "value": [-1.0, 1.0, 1.0, -1.0]})
    A = pooled_matrix(df, ["take", "swing"], ["zone", "chase"], "value")
    res = solve_pooled(A)
    assert res["value"] == pytest.approx(0, abs=1e-9)
    assert res["q_chase"] == pytest.approx(0.5) and res["p_swing"] == pytest.approx(0.5)
