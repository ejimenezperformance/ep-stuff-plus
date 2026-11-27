"""Download regular-season Statcast pitches from Baseball Savant, one day at a time.

Usage: python src/pull_statcast.py data 2024 2025 2026
Resumable: days already saved are skipped. Keeps only the columns the model needs.
Also downloads Savant's spin-direction leaderboard (observed vs movement-inferred spin axis).
"""
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

OUT = Path(sys.argv[1])
YEARS = [int(y) for y in sys.argv[2:]] or [2024, 2025, 2026]
COLS = ["pitch_type", "game_date", "game_year", "game_pk", "at_bat_number", "pitch_number", "pitcher", "player_name",
        "batter", "p_throws", "stand", "balls", "strikes", "release_speed", "release_pos_x", "release_pos_z",
        "release_extension", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z", "vx0", "vy0", "vz0", "ax", "ay",
        "az", "arm_angle", "plate_x", "plate_z", "description", "events", "delta_run_exp",
        "estimated_woba_using_speedangle", "woba_value", "woba_denom"]
URL = "https://baseballsavant.mlb.com/statcast_search/csv"


def fetch_day(d):
    f = OUT / "pitches" / f"{d.isoformat()}.parquet"
    if f.exists():
        return 0
    params = {"all": "true", "hfGT": "R|", "player_type": "pitcher", "game_date_gt": d.isoformat(),
              "game_date_lt": d.isoformat(), "type": "details"}
    for i in range(5):
        try:
            r = requests.get(URL, params=params, timeout=120)
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")), low_memory=False)
                df = df[[c for c in COLS if c in df.columns]]
                df.to_parquet(f, index=False)
                return len(df)
        except Exception:
            pass
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed {d}")


def spin_direction(year):
    f = OUT / f"spin_direction_{year}.csv"
    if f.exists():
        return
    url = ("https://baseballsavant.mlb.com/leaderboard/spin-direction-pitches?year={y}&min=1&sort=9&sortDir=asc"
           "&pitch_type=ALL&throws=&playerName=&team=&pov=Pit&csv=true").format(y=year)
    r = requests.get(url, timeout=120)
    f.write_bytes(r.content)


if __name__ == "__main__":
    (OUT / "pitches").mkdir(parents=True, exist_ok=True)
    days = []
    for y in YEARS:
        d = date(y, 3, 15)
        while d <= date(y, 10, 2):
            days.append(d)
            d += timedelta(days=1)
    t0, total = time.time(), 0
    with ThreadPoolExecutor(4) as ex:
        for n in ex.map(fetch_day, days):
            total += n
    for y in YEARS:
        spin_direction(y)
    print(f"{total:,} new pitches in {(time.time() - t0) / 60:.1f} min")
