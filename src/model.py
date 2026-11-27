"""Train Stuff+ (XGBoost, one model per pitch group) and score every pitch.

Usage: python src/model.py data results
Train on 2024 only (10% of 2024 games held out for early stopping). Score 2025 and 2026.
Target: a denoised run value (see denoised_target), not the raw result of each pitch.
Two versions: BASE (physics + fastball differentials) and SSW (BASE + seam-shifted-wake proxy).
Stuff+ = 100 + 10 * (mu - y_hat) / sigma, with mu and sigma of y_hat on the 2024 training pitches;
y_hat is expected run value for the batting side, so lower is better and the sign is flipped.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

BASE = ["velo", "ext", "rel_x", "rel_z", "arm_angle", "hb", "ivb", "spin", "axis",
        "d_velo", "d_hb", "d_ivb", "d_axis"]
SSW = BASE + ["ssw_dev", "active_spin"]
PARAMS = dict(n_estimators=600, max_depth=6, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=300, reg_lambda=5.0, tree_method="hist", n_jobs=2, early_stopping_rounds=40)


CLASS = {"ball": "ball", "blocked_ball": "ball", "pitchout": "ball", "hit_by_pitch": "hbp",
         "called_strike": "called_strike", "swinging_strike": "whiff", "swinging_strike_blocked": "whiff",
         "missed_bunt": "whiff", "foul_tip": "whiff", "foul": "foul", "foul_bunt": "foul",
         "bunt_foul_tip": "foul", "hit_into_play": "in_play"}


def denoised_target(df, train_mask):
    """Replace each pitch's raw run value with the average for what the pitch earned.

    Non-contact pitches: the 2024 average run value for that outcome class in that count.
    Balls in play: the 2024 average run value for that count and expected-wOBA bin (contact quality
    from exit velocity and launch angle), which removes defense and luck on where the ball landed.
    Lookup tables come from 2024 only and are applied to every season.
    """
    d = df.assign(cls=df.description.map(CLASS).fillna("other"),
                  xbin=pd.cut(df.estimated_woba_using_speedangle, [-0.01, .05, .1, .15, .2, .3, .4, .5, .6, .8,
                                                                    1.0, 1.3, 1.6, 2.1], labels=False))
    tr = d[train_mask]
    t1 = tr.groupby(["cls", "balls", "strikes"]).rv.mean().rename("t1")
    t2 = tr[tr.cls == "in_play"].groupby(["balls", "strikes", "xbin"]).rv.mean().rename("t2")
    d = d.join(t1, on=["cls", "balls", "strikes"]).join(t2, on=["balls", "strikes", "xbin"])
    tgt = np.where((d.cls == "in_play") & d.t2.notna(), d.t2, d.t1)
    return pd.Series(tgt, index=df.index).fillna(df.rv)


def train_group(tr, feats, seed=0):
    rng = np.random.default_rng(seed)
    games = tr.game_pk.unique()
    hold = set(rng.choice(games, size=max(1, len(games) // 10), replace=False))
    fit, val = tr[~tr.game_pk.isin(hold)], tr[tr.game_pk.isin(hold)]
    m = xgb.XGBRegressor(**PARAMS, random_state=seed)
    m.fit(fit[feats], fit.target, eval_set=[(val[feats], val.target)], verbose=False)
    return m


def main():
    DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    df = pd.read_parquet(DATA / "features.parquet")
    df["target"] = denoised_target(df, df.game_year == 2024)
    tr = df[df.game_year == 2024]
    info = {}
    for name, feats in [("base", BASE), ("ssw", SSW)]:
        preds = pd.Series(np.nan, index=df.index)
        for g in ["fastball", "breaking", "offspeed"]:
            m = train_group(tr[tr.group == g], feats)
            idx = df.index[df.group == g]
            preds.loc[idx] = m.predict(df.loc[idx, feats])
            imp = dict(zip(feats, [round(float(v), 4) for v in m.feature_importances_]))
            info[f"{name}_{g}"] = {"trees": int(m.best_iteration + 1), "importance": imp}
            print(name, g, "trees", m.best_iteration + 1)
        df[f"yhat_{name}"] = preds
        mu = float(df.loc[df.game_year == 2024, f"yhat_{name}"].mean())
        sd = float(df.loc[df.game_year == 2024, f"yhat_{name}"].std())
        df[f"stuff_{name}"] = 100 + 10 * (mu - df[f"yhat_{name}"]) / sd
        info[f"{name}_scale"] = {"mu": mu, "sigma": sd}
    cols = ["game_year", "game_date", "game_pk", "at_bat_number", "pitch_number", "pitcher", "player_name",
            "p_throws", "pitch_type", "group", "rv", "target", "events", "description", "ssw_dev",
            "yhat_base", "yhat_ssw", "stuff_base", "stuff_ssw"]
    df[cols].to_parquet(DATA / "scored.parquet", index=False)
    (OUT / "model_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
