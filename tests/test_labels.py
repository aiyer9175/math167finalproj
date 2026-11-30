import numpy as np
import pandas as pd
import pytest

from src.labels import apply_scheme, label_pitches


def pitch(**kw):
    base = dict(game_pk=1, game_date="2025-04-01", at_bat_number=1, pitch_number=1, batter=10, pitcher=20,
                stand="R", p_throws="R", balls=0, strikes=0, inning=1, outs_when_up=0, on_1b=np.nan,
                on_2b=np.nan, on_3b=np.nan, bat_score=0, fld_score=0, post_bat_score=0, pitch_type="FF", zone=5,
                plate_x=0.0, plate_z=2.5, sz_top=3.5, sz_bot=1.5, description="ball", events=None,
                bat_speed=np.nan, swing_length=np.nan, launch_speed=np.nan, launch_angle=np.nan,
                estimated_woba_using_speedangle=np.nan, woba_value=np.nan, woba_denom=np.nan,
                delta_run_exp=0.0, des="")
    base.update(kw)
    return base


def frame(rows):
    return pd.DataFrame(rows)


def test_three_pitch_plate_appearance_by_hand():
    # Ball outside on a fastball, called strike on an in-zone slider, max-effort swing put in play on a changeup.
    rows = [
        pitch(pitch_number=1, pitch_type="FF", zone=12, description="ball"),
        pitch(pitch_number=2, balls=1, pitch_type="SL", zone=5, description="called_strike"),
        pitch(pitch_number=3, balls=1, strikes=1, pitch_type="CH", zone=6, description="hit_into_play",
              bat_speed=75.0, events="single"),
    ]
    df, drops, _ = label_pitches(frame(rows), min_batter_swings=100)
    assert df["p_act_detail"].tolist() == ["chase", "BR_zone", "OS_zone"]
    assert df["outcome"].tolist() == ["ball", "cstrike", "inplay"]
    # Only one swing, so the league median is that swing; 75 >= 75 -> max.
    assert df["speed_act"].tolist() == ["take", "take", "max"]
    assert drops["n_dropped"].sum() == 0
    simple, b, p, _ = apply_scheme(df, "simple")
    assert (b, p) == (["take", "swing"], ["zone", "chase"])
    assert simple["b_act"].tolist() == ["take", "take", "swing"]
    assert simple["p_act"].tolist() == ["chase", "zone", "zone"]
    fbs, _, p, _ = apply_scheme(df, "fb_secondary")
    assert p == ["FB_zone", "SEC_zone", "chase"]
    assert fbs["p_act"].tolist() == ["chase", "SEC_zone", "SEC_zone"]


def test_every_filter_is_logged():
    rows = [
        pitch(description="foul_bunt"),
        pitch(description="pitchout"),
        pitch(description="intent_ball"),
        pitch(description="automatic_ball"),
        pitch(description="hit_into_play", des="Player A bunts a ground ball", bat_speed=40.0),
        pitch(zone=np.nan),
        pitch(strikes=3),
        pitch(pitch_type="KN"),
        pitch(description="ball"),
    ]
    df, drops, _ = label_pitches(frame(rows))
    assert len(df) == 1
    dropped = drops.set_index("step")["n_dropped"]
    assert dropped["bunt or pitchout (description)"] == 2
    assert dropped["intentional ball"] == 1
    assert dropped["automatic ball/strike (pitch clock)"] == 1
    assert dropped["bunt in play (play text)"] == 1
    assert dropped["missing zone/pitch_type/balls/strikes"] == 1
    assert dropped["balls > 3 or strikes > 2"] == 1
    assert dropped["pitch_type outside FB/BR/OS groups"] == 1
    assert drops["n_remaining"].iloc[-1] == 1


def test_batter_relative_median_and_league_fallback():
    # Batter 10 has 4 swings (enough with min_batter_swings=4): median 70.5.
    # Batter 11 has 1 swing at 70: too few, so he is compared to the league median of all 5 swings (70).
    speeds = [68, 70, 71, 74]
    rows = [pitch(batter=10, description="foul", bat_speed=v) for v in speeds]
    rows.append(pitch(batter=11, description="foul", bat_speed=70.0))
    df, _, _ = label_pitches(frame(rows), min_batter_swings=4)
    assert df["speed_act"].tolist() == ["controlled", "controlled", "max", "max", "max"]
    assert df["league_ref"].tolist() == [False] * 4 + [True]


def test_missing_bat_speed_only_matters_for_detailed_scheme():
    rows = [pitch(description="foul", bat_speed=70.0), pitch(description="swinging_strike", bat_speed=np.nan)]
    df, _, miss = label_pitches(frame(rows))
    assert len(df) == 2
    simple, *_ = apply_scheme(df, "simple")
    assert simple["b_act"].tolist() == ["swing", "swing"]
    dropped, _, _, drops = apply_scheme(df, "detailed")
    assert len(dropped) == 1
    assert drops.set_index("step").loc["swing with missing bat_speed", "n_dropped"] == 1
    kept, *_ = apply_scheme(df, "detailed", missing_bat_speed="controlled")
    assert kept["b_act"].tolist() == ["max", "controlled"]
    by_desc = miss[miss["dimension"] == "description"].set_index("level")
    assert by_desc.loc["swinging_strike", "share_missing"] == 1.0


def test_take_rows_only_have_take_outcomes():
    rows = [pitch(description=d) for d in ["ball", "blocked_ball", "called_strike", "hit_by_pitch"]]
    rows += [pitch(description=d, bat_speed=70.0) for d in ["foul", "foul_tip", "swinging_strike_blocked"]]
    df, _, _ = label_pitches(frame(rows))
    for scheme in ["simple", "detailed"]:
        out, *_ = apply_scheme(df, scheme)
        takes = out[out["b_act"] == "take"]
        assert set(takes["outcome"]) == {"ball", "cstrike", "hbp"}
        assert set(out.loc[out["b_act"] != "take", "outcome"]) == {"foul", "whiff"}


def test_unmapped_descriptions_fail_above_limit():
    rows = [pitch()] * 99 + [pitch(description="some_new_value")]
    with pytest.raises(ValueError, match="unmapped"):
        label_pitches(frame(rows))


@pytest.mark.parametrize("split,expected", [
    ("terciles", ["low", "low", "mid", "mid", "high", "high"]),
    ("sd", ["controlled", "controlled", "normal", "normal", "max", "max"]),
])
def test_alternative_splits(split, expected):
    rows = [pitch(description="foul", bat_speed=v) for v in [60, 61, 70, 70, 79, 80]]
    df, _, _ = label_pitches(frame(rows), split=split, min_batter_swings=1)
    assert df["speed_act"].tolist() == expected


def test_waste_split():
    # Zone center at 2.5 ft, half-height 1 ft; half-width ~0.83 ft.
    rows = [pitch(zone=5, plate_x=0.0, plate_z=2.5),            # in zone
            pitch(zone=12, plate_x=0.0, plate_z=4.0),           # 1.5 half-heights up: chase
            pitch(zone=12, plate_x=0.0, plate_z=5.0),           # 2.5 half-heights up: waste
            pitch(zone=14, plate_x=2.0, plate_z=2.5),           # ~2.4 half-widths out: waste
            pitch(zone=13, plate_x=np.nan, plate_z=2.5)]        # unknown location: dropped
    df, _, _ = label_pitches(frame(rows))
    out, b, p, drops = apply_scheme(df, "waste")
    assert p == ["zone", "chase", "waste"]
    assert out["p_act"].tolist() == ["zone", "chase", "waste", "waste"]
    assert drops.set_index("step").loc["out-of-zone pitch with unknown location", "n_dropped"] == 1
