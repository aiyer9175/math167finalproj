import pandas as pd
import pytest

from src.pull import REQUIRED_COLS, month_chunks, pull_season


def fake_statcast(calls):
    def fetch(start, end):
        calls.append((start, end))
        days = pd.date_range(start, end)
        df = pd.DataFrame({c: 0 for c in REQUIRED_COLS}, index=range(2 * len(days)))
        df["game_date"] = [d.strftime("%Y-%m-%d") for d in days for _ in range(2)]
        df["game_type"] = ["R", "S"] * len(days)
        df["game_pk"] = range(len(df))
        return df
    return fetch


CFG = {"dates": {2025: ["2025-03-27", "2025-05-02"]}}


def test_month_chunks_cover_range_without_overlap():
    chunks = month_chunks("2025-03-27", "2025-05-02")
    assert chunks == [("202503", "2025-03-27", "2025-03-31"),
                      ("202504", "2025-04-01", "2025-04-30"),
                      ("202505", "2025-05-01", "2025-05-02")]


def test_pull_season_keeps_regular_season_only(tmp_path):
    df = pull_season(2025, CFG, raw_dir=tmp_path, fetch=fake_statcast([]))
    assert (df["game_type"] == "R").all()
    assert len(df) == 37  # one R row per day, 3/27..5/2
    assert all(c in df.columns for c in REQUIRED_COLS)


def test_rerun_uses_cache(tmp_path):
    calls = []
    pull_season(2025, CFG, raw_dir=tmp_path, fetch=fake_statcast(calls))
    assert len(calls) == 3
    assert len(list(tmp_path.glob("statcast_2025_*.parquet"))) == 3
    pull_season(2025, CFG, raw_dir=tmp_path, fetch=fake_statcast(calls))
    assert len(calls) == 3  # nothing re-downloaded


def test_missing_columns_raise(tmp_path):
    def fetch(start, end):
        return fake_statcast([])(start, end).drop(columns=["bat_speed"])
    with pytest.raises(KeyError, match="bat_speed"):
        pull_season(2025, CFG, raw_dir=tmp_path, fetch=fetch)
