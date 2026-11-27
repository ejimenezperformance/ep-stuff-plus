"""Location-free pitch features for Stuff+.

Usage: python src/features.py data results
Everything is mirrored so left- and right-handers share one coordinate system
(arm side = positive x). Plate location and outcomes are never used as inputs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

GROUP = {"FF": "fastball", "SI": "fastball", "FC": "fastball",
         "SL": "breaking", "ST": "breaking", "SV": "breaking", "CU": "breaking", "KC": "breaking", "CS": "breaking",
         "CH": "offspeed", "FS": "offspeed", "FO": "offspeed", "SC": "offspeed"}


def circ_diff(a, b):
    """Smallest signed difference between two angles in degrees."""
    return (a - b + 180) % 360 - 180


def build():
    df = pd.read_parquet(DATA / "all_pitches.parquet")
    df = df[df.pitch_type.isin(GROUP) & df.delta_run_exp.notna()].copy()
    df = df.dropna(subset=["release_speed", "pfx_x", "pfx_z", "release_spin_rate", "spin_axis",
                           "release_extension", "release_pos_x", "release_pos_z"])
    df["group"] = df.pitch_type.map(GROUP)
    lefty = df.p_throws.eq("L")
    sign = np.where(lefty, -1.0, 1.0)
    # mirror lefties so arm-side is positive for everyone
    df["rel_x"] = df.release_pos_x * -sign  # RHP release is on the negative-x side from the catcher's view
    df["hb"] = df.pfx_x * 12 * -sign        # horizontal break, inches, arm side positive
    df["ivb"] = df.pfx_z * 12               # induced vertical break, inches
    df["axis"] = np.where(lefty, 360 - df.spin_axis, df.spin_axis)
    df["rel_z"] = df.release_pos_z
    df["ext"] = df.release_extension
    df["velo"] = df.release_speed
    df["spin"] = df.release_spin_rate
    df["arm_angle"] = df.arm_angle

    # each pitcher-season's primary fastball (most thrown of FF / SI / FC)
    fb = df[df.group == "fastball"].groupby(["game_year", "pitcher", "pitch_type"]).agg(
        n=("velo", "size"), fb_velo=("velo", "mean"), fb_hb=("hb", "mean"), fb_ivb=("ivb", "mean"),
        fb_axis=("axis", lambda a: float(np.degrees(np.arctan2(np.sin(np.radians(a)).mean(),
                                                                 np.cos(np.radians(a)).mean())) % 360)))
    fb = fb.reset_index().sort_values("n").groupby(["game_year", "pitcher"]).tail(1)
    df = df.merge(fb[["game_year", "pitcher", "fb_velo", "fb_hb", "fb_ivb", "fb_axis"]],
                  on=["game_year", "pitcher"], how="left")
    df["d_velo"] = df.velo - df.fb_velo
    df["d_hb"] = df.hb - df.fb_hb
    df["d_ivb"] = df.ivb - df.fb_ivb
    df["d_axis"] = circ_diff(df.axis, df.fb_axis)

    # Seam-shifted wake proxy: Hawk-Eye measured spin axis minus the axis inferred from movement,
    # per pitcher, pitch type and season (Savant spin-direction leaderboard). Mirrored for lefties.
    sd = []
    for f in sorted(DATA.glob("spin_direction_*.csv")):
        s = pd.read_csv(f, encoding="utf-8-sig")
        sd.append(s[["year", "player_id", "api_pitch_type", "diff_measured_inferred", "active_spin", "pitch_hand"]])
    sd = pd.concat(sd).rename(columns={"year": "game_year", "player_id": "pitcher", "api_pitch_type": "pitch_type",
                                       "diff_measured_inferred": "ssw_dev", "active_spin": "active_spin"})
    sd["ssw_dev"] = np.where(sd.pitch_hand.eq("L"), -sd.ssw_dev, sd.ssw_dev)
    df = df.merge(sd.drop(columns="pitch_hand").drop_duplicates(["game_year", "pitcher", "pitch_type"]),
                  on=["game_year", "pitcher", "pitch_type"], how="left")

    df["rv"] = df.delta_run_exp  # runs for the batting side; Stuff+ flips the sign
    keep = ["game_year", "game_date", "game_pk", "at_bat_number", "pitch_number", "pitcher", "player_name",
            "p_throws", "stand", "pitch_type", "group", "velo", "ext", "rel_x", "rel_z", "arm_angle", "hb", "ivb",
            "spin", "axis", "d_velo", "d_hb", "d_ivb", "d_axis", "ssw_dev", "active_spin", "rv",
            "description", "events", "balls", "strikes", "estimated_woba_using_speedangle"]
    df[keep].to_parquet(DATA / "features.parquet", index=False)
    print(df.groupby(["game_year", "group"]).size().unstack(), "\nSSW coverage:", round(df.ssw_dev.notna().mean(), 3))


if __name__ == "__main__":
    build()
