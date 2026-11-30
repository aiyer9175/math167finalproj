"""§4.1: download Statcast pitch data in monthly chunks, cached as parquet in data/raw/.

Usage: python -m src.pull                 # every season in config `pull_seasons`
       python -m src.pull --season 2025
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOGS = ROOT / "logs"

REQUIRED_COLS = [
    "game_pk", "game_date", "game_type", "at_bat_number", "pitch_number", "batter", "pitcher", "stand",
    "p_throws", "balls", "strikes", "inning", "outs_when_up", "on_1b", "on_2b", "on_3b", "pitch_type", "zone",
    "plate_x", "plate_z", "description", "events", "bat_speed", "swing_length", "launch_speed", "launch_angle",
    "estimated_woba_using_speedangle", "woba_value", "woba_denom", "delta_run_exp",
    "bat_score", "fld_score", "post_bat_score",
]

log = logging.getLogger("pull")


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def month_chunks(start: str, end: str) -> list[tuple[str, str, str]]:
    """Split [start, end] into calendar-month pieces: (yyyymm, chunk_start, chunk_end)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    while s <= e:
        month_end = min(s + pd.offsets.MonthEnd(0), e)
        out.append((s.strftime("%Y%m"), s.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d")))
        s = month_end + pd.Timedelta(days=1)
    return out


def fetch_statcast(start: str, end: str) -> pd.DataFrame:
    import pybaseball
    pybaseball.cache.enable()
    return pybaseball.statcast(start, end, verbose=False)


def pull_chunk(season: int, ym: str, start: str, end: str, raw_dir: Path = RAW, fetch=fetch_statcast) -> pd.DataFrame:
    """Return one month of raw Statcast, downloading only if its parquet file isn't cached yet."""
    path = raw_dir / f"statcast_{season}_{ym}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = fetch(start, end)
    if df is None or len(df) == 0:
        raise RuntimeError(f"empty Statcast pull for {start}..{end}")
    # Days with no rows are usually off days / the All-Star break, but a failed request looks the same.
    have = set(pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d"))
    gaps = [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end) if d.strftime("%Y-%m-%d") not in have]
    if gaps:
        log.warning("%s: no rows on %d day(s): %s (check these are off days)", ym, len(gaps), ", ".join(gaps))
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(path)  # only a complete file ever has the cached name
    log.info("%s: downloaded %d rows", ym, len(df))
    return df


def pull_season(season: int, cfg: dict, raw_dir: Path = RAW, fetch=fetch_statcast) -> pd.DataFrame:
    """All regular-season pitches for one season (game_type == 'R'), with the required columns checked."""
    start, end = cfg["dates"][season]
    parts = [pull_chunk(season, ym, a, b, raw_dir, fetch) for ym, a, b in month_chunks(start, end)]
    df = pd.concat(parts, ignore_index=True)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"{season}: Statcast pull is missing columns {missing}")
    n_all = len(df)
    df = df[df["game_type"] == "R"].reset_index(drop=True)
    log.info("%d: %d rows, %d regular season (dropped %d non-R), %d games",
             season, n_all, len(df), n_all - len(df), df["game_pk"].nunique())
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, action="append")
    args = ap.parse_args(argv)
    LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOGS / "pull.log"), logging.StreamHandler()])
    cfg = load_config()
    for season in args.season or cfg["pull_seasons"]:
        pull_season(season, cfg)


if __name__ == "__main__":
    main()
