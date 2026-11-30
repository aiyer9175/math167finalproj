import numpy as np
import pandas as pd
import pytest

from count_game import OUTCOMES
from src.estimate import estimate_params, small_cells, subset, terminal_values

B = ["take", "controlled", "max"]
P = ["FB_zone", "BR_zone", "OS_zone", "chase"]
CONST = {"lg_woba": 0.3, "woba_scale": 1.25, "wBB": 0.7, "wHBP": 0.75}


def labeled(rows):
    # One filler pitch per action pair at 3-2 so every pair is observed somewhere (as in any real season).
    rows = list(rows) + [(3, 2, b, p, "ball" if b == "take" else "foul", np.nan) for b in B for p in P]
    df = pd.DataFrame(rows, columns=["balls", "strikes", "b_act", "p_act", "outcome", "xwoba"])
    df["estimated_woba_using_speedangle"] = df.pop("xwoba")
    df["woba_value"] = df["estimated_woba_using_speedangle"]
    return df


def test_terminal_values_formula_and_missing_constants():
    tv = terminal_values(CONST)
    assert tv["walk_val"] == pytest.approx((0.7 - 0.3) / 1.25)
    assert tv["hbp_val"] == pytest.approx((0.75 - 0.3) / 1.25)
    assert tv["k_val"] == pytest.approx(-0.3 / 1.25)
    with pytest.raises(ValueError, match="wBB"):
        terminal_values({**CONST, "wBB": None})


def test_shrinkage_by_hand():
    # Count 0-0, (take, FB_zone): 2 balls. Count 1-0, (take, FB_zone): 2 called strikes.
    # Pooled over ball counts at 0 strikes: P(ball) = 2/4.
    rows = [(0, 0, "take", "FB_zone", "ball", np.nan)] * 2 + [(1, 0, "take", "FB_zone", "cstrike", np.nan)] * 2
    # Balls in play (max, FB_zone): 0-0 value (0.55-0.3)/1.25 = 0.2; 1-0 value (0.05-0.3)/1.25 = -0.2.
    rows += [(0, 0, "max", "FB_zone", "inplay", 0.55), (1, 0, "max", "FB_zone", "inplay", 0.05)]
    k = 2
    par = estimate_params(labeled(rows), CONST, B, P, shrink_k=k)
    p = par["probs"][(0, 0)][0, 0]
    assert p[OUTCOMES.index("ball")] == pytest.approx((2 * 1.0 + k * 0.5) / (2 + k))
    assert p.sum() == pytest.approx(1)
    # 0-0 in-play value: cell mean 0.2 over 1 ball in play, pooled mean 0.0 -> (1*0.2 + 2*0) / (1 + 2).
    assert par["inplay_val"][(0, 0)][2, 0] == pytest.approx(0.2 / 3)
    assert np.isnan(par["inplay_val"][(0, 0)][0, 0])  # take can't put a ball in play
    assert par["n"][(0, 0)][0, 0] == 2


def test_empty_cell_uses_pooled_and_all_counts_present():
    rows = [(0, 0, "take", "FB_zone", "ball", np.nan), (0, 2, "controlled", "chase", "foul", np.nan)]
    par = estimate_params(labeled(rows), CONST, B, P, shrink_k=50)
    assert set(par["probs"]) == {(b, s) for b in range(4) for s in range(3)}
    # 3-0 (take, FB_zone) has no data, so it equals the pooled 0-strike cell: all balls.
    assert par["probs"][(3, 0)][0, 0, OUTCOMES.index("ball")] == pytest.approx(1)


def test_xwoba_fallback_counted():
    df = labeled([(0, 0, "max", "FB_zone", "inplay", np.nan), (0, 0, "max", "FB_zone", "inplay", 0.3)])
    df.loc[0, "woba_value"] = 0.9
    assert estimate_params(df, CONST, B, P)["n_bip_fallback"] == 1


def test_structural_zero_assertion_catches_bad_labels():
    with pytest.raises(AssertionError, match="take produces swing outcomes"):
        estimate_params(labeled([(0, 0, "take", "FB_zone", "foul", np.nan)]), CONST, B, P)


def test_small_cells_listed():
    par = estimate_params(labeled([(0, 0, "take", "FB_zone", "ball", np.nan)] * 40), CONST, B, P)
    assert len(small_cells(par)) == 12 * 3 * 4 - 1  # every cell except the one with 40 pitches


def test_subsets():
    df = pd.DataFrame({"same_side": [True, False, True], "inning": [3, 8, 9],
                       "bat_score": [0, 2, 5], "fld_score": [1, 2, 0]})
    assert len(subset(df, "same")) == 2
    assert len(subset(df, "opposite")) == 1
    assert subset(df, game_state="normal").index.tolist() == [0]
    assert subset(df, game_state="late_close").index.tolist() == [1]
