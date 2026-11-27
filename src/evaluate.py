"""Out-of-time validation of Stuff+.

Usage: python src/evaluate.py data results
Q1 (pre-specified): does a pitcher's 2025 Stuff+ predict his 2026 run value better than his 2025 run value does?
    CONFIRMED if corr(Stuff+ 2025, RV 2026) - corr(RV 2025, RV 2026) > 0 with paired bootstrap 95% CI above zero.
Q2 (pre-specified): does the seam-shifted-wake proxy add to Stuff+?
    CONFIRMED if the SSW version's correlation with RV 2026 beats BASE with CI above zero.
Q3: small samples. Within 2026, how well do the first N pitches predict the rest of the season?
    (BASE model only: the SSW proxy is a full-season number and would leak.)
RV per 100 pitches is from the pitcher's side (positive = runs saved). Pitchers with 500+ pitches each season.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_P = 500


def pitcher_season(df):
    g = df.groupby(["pitcher", "player_name", "game_year"])
    pa_end = df.events.notna()
    k = df.events.isin(["strikeout", "strikeout_double_play"])
    bb = df.events.isin(["walk"])
    out = g.agg(pitches=("rv", "size"), rv100=("rv", lambda s: -100 * s.mean()),
                xrv100=("target", lambda s: -100 * s.mean()),
                stuff_base=("stuff_base", "mean"), stuff_ssw=("stuff_ssw", "mean")).reset_index()
    tmp = df.assign(pa=pa_end, k=k, bb=bb).groupby(["pitcher", "game_year"])[["pa", "k", "bb"]].sum().reset_index()
    out = out.merge(tmp, on=["pitcher", "game_year"])
    out["k_bb"] = 100 * (out.k - out.bb) / out.pa
    return out


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def boot_diff(x1, x2, y, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2, y = map(np.asarray, (x1, x2, y))
    base = corr(x1, y) - corr(x2, y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d.append(corr(x1[i], y[i]) - corr(x2[i], y[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return base, lo, hi


def boot_corr(x, y, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    v = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        v.append(corr(x[i], y[i]))
    return np.percentile(v, [2.5, 97.5])


def label(d, lo):
    return "CONFIRMED" if d > 0 and lo > 0 else "NOT CONFIRMED"


def main():
    DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    df = pd.read_parquet(DATA / "scored.parquet")
    ps = pitcher_season(df)
    a = ps[(ps.game_year == 2025) & (ps.pitches >= MIN_P)]
    b = ps[(ps.game_year == 2026) & (ps.pitches >= MIN_P)]
    m = a.merge(b[["pitcher", "rv100", "k_bb", "pitches"]], on="pitcher", suffixes=("", "_next"))
    res = {"pitchers": int(len(m))}
    preds = {"Stuff+ (base)": "stuff_base", "Stuff+ (with SSW)": "stuff_ssw", "Run value 2025": "rv100",
             "K-BB% 2025": "k_bb", "Expected run value 2025 (denoised)": "xrv100"}
    tab = []
    for tgt, tl in [("rv100_next", "Run value per 100 pitches, 2026"), ("k_bb_next", "K-BB%, 2026")]:
        for name, col in preds.items():
            lo, hi = boot_corr(m[col], m[tgt])
            tab.append({"target": tl, "predictor": name, "r": round(corr(m[col], m[tgt]), 3),
                        "ci": [round(lo, 3), round(hi, 3)]})
    res["year_to_year"] = tab
    q1 = boot_diff(m.stuff_base, m.rv100, m.rv100_next)
    q1k = boot_diff(m.stuff_base, m.k_bb, m.k_bb_next)
    q2 = boot_diff(m.stuff_ssw, m.stuff_base, m.rv100_next)
    q2k = boot_diff(m.stuff_ssw, m.stuff_base, m.k_bb_next)
    res["Q1_stuff_vs_results_rv"] = {"diff": round(q1[0], 3), "ci": [round(q1[1], 3), round(q1[2], 3)], "label": label(q1[0], q1[1])}
    res["Q1_stuff_vs_kbb_kbb"] = {"diff": round(q1k[0], 3), "ci": [round(q1k[1], 3), round(q1k[2], 3)], "label": label(q1k[0], q1k[1])}
    res["Q2_ssw_vs_base_rv"] = {"diff": round(q2[0], 3), "ci": [round(q2[1], 3), round(q2[2], 3)], "label": label(q2[0], q2[1])}
    res["Q2_ssw_vs_base_kbb"] = {"diff": round(q2k[0], 3), "ci": [round(q2k[1], 3), round(q2k[2], 3)], "label": label(q2k[0], q2k[1])}

    # Q3: small samples within 2026
    d26 = df[df.game_year == 2026].sort_values(["pitcher", "game_date", "game_pk", "at_bat_number", "pitch_number"])
    d26 = d26.assign(order=d26.groupby("pitcher").cumcount())
    tot = d26.groupby("pitcher").size()
    keep = tot[tot >= 1500].index
    d26 = d26[d26.pitcher.isin(keep)]
    rows = []
    for n in [50, 100, 200, 400, 800]:
        first, rest = d26[d26.order < n], d26[d26.order >= 800]
        f = first.groupby("pitcher").agg(stuff=("stuff_base", "mean"), rv=("rv", lambda s: -100 * s.mean()))
        r = rest.groupby("pitcher").agg(rv_rest=("rv", lambda s: -100 * s.mean()))
        j = f.join(r).dropna()
        s_lo, s_hi = boot_corr(j.stuff, j.rv_rest)
        r_lo, r_hi = boot_corr(j.rv, j.rv_rest)
        rows.append({"first_pitches": n, "pitchers": len(j),
                     "r_stuff": round(corr(j.stuff, j.rv_rest), 3), "r_stuff_ci": [round(s_lo, 3), round(s_hi, 3)],
                     "r_results": round(corr(j.rv, j.rv_rest), 3), "r_results_ci": [round(r_lo, 3), round(r_hi, 3)]})
    res["small_samples_2026"] = rows

    # leaderboards (2026)
    pt = df[df.game_year == 2026].groupby(["pitcher", "player_name", "pitch_type"]).agg(
        pitches=("rv", "size"), stuff=("stuff_ssw", "mean"), stuff_base=("stuff_base", "mean"),
        rv100=("rv", lambda s: -100 * s.mean())).reset_index()
    pt[pt.pitches >= 300].sort_values("stuff", ascending=False).head(15).round(1).to_csv(
        OUT / "top_pitches_2026.csv", index=False)
    ps[ps.game_year == 2026].round(2).to_csv(OUT / "pitchers_2026.csv", index=False)
    m.round(3).to_csv(OUT / "pitchers_2025_to_2026.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
