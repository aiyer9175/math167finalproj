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
