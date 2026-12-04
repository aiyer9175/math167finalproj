import numpy as np
import pandas as pd

from src.matchups import batter_types, pitcher_types


def _pitches(n_players, key, **kw):
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(n_players):
        k = 1200
        rows.append(pd.DataFrame({key: pid, "p_act": rng.choice(["zone", "chase"], k, p=[0.4 + 0.02 * pid, 0.6 - 0.02 * pid]),
                                  "swing": rng.random(k) < 0.3 + 0.03 * pid, "outcome": "foul",
                                  "pitch_type": rng.choice(["FF", "SL", "CH", "CU"][: 2 + pid % 3], k),
                                  "game_pk": rng.integers(0, 30, k), "at_bat_number": 1, "pitch_number": np.arange(k),
                                  "inning": rng.integers(1, 10, k)}))
    return pd.concat(rows, ignore_index=True)


def test_batter_types_median_split():
    t = batter_types(_pitches(8, "batter"))
    assert len(t) == 8 and t["type"].nunique() >= 2
    assert t["high_chase"].sum() == 4  # median split on 8 players


def test_pitcher_types_arsenal_and_role():
    df = _pitches(20, "pitcher")
    df.loc[df.index % 5 == 0, "outcome"] = "whiff"
    t = pitcher_types(df)
    assert set(t["arsenal_size"]) <= {2, 3, 4}
    assert t["large_arsenal"].eq(t["arsenal_size"] >= 4).all()
    assert t["role"].isin(["starter", "reliever"]).all()


def test_next_season_stability_and_examples():
    from src.matchups import add_next_season, examples, stability
    t0 = batter_types(_pitches(8, "batter"))
    t1 = t0.copy()
    t1.loc[t1["batter"] == t1["batter"].iloc[0], "type"] = "something else"   # one player changes type
    bt = add_next_season(t0, t1, "batter")
    assert bt["in_next_season"].all() and (~bt["same_type_next"]).sum() == 1
    for _, g in bt.groupby("type"):
        ex, _ = examples(g)
        assert ex["same_type_next"].all()                                   # unstable players are never examples
    s = stability(bt, add_next_season(pitcher_types(_pitches(20, "pitcher")),
                                      pitcher_types(_pitches(20, "pitcher")), "pitcher"))
    assert s.set_index("side").loc["batter", "same_type_share"] == 7 / 8
    assert s.set_index("side").loc["pitcher", "same_type_share"] == 1.0
