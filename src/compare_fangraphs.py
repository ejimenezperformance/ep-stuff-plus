"""Benchmark EP Stuff+ against FanGraphs Stuff+ on the same pitchers.

Usage: python src/compare_fangraphs.py fangraphs_2025.txt results
Input: the FanGraphs 2025 pitching leaderboard, "Pitch Modeling > Stuff+" view, Min IP 0, saved as text
(for example pdftotext -layout on a printed PDF of the page). FanGraphs data is not redistributed in
this repo; only the comparison results are saved.
Same test as evaluate.py: 2025 predictor vs 2026 outcome, pitchers with 500+ pitches in both seasons,
paired bootstrap 95% CIs.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import boot_corr, boot_diff, corr  # noqa: E402

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])


def parse(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(\d+)\s+(.+?)\s+(\d Tms|[A-Z]{3})\s+(\d+\.\d)\s+(.*)$", line)
        if not m:
            continue
        nums = re.findall(r"\d+(?:\.\d+)?", m.group(5))
        if len(nums) < 3:
            continue
        rows.append({"rank": int(m.group(1)), "name": m.group(2).strip(), "ip": float(m.group(4)),
                     "fg_stuff": float(nums[-3]), "fg_location": float(nums[-2]), "fg_pitching": float(nums[-1])})
    return pd.DataFrame(rows).drop_duplicates("rank")


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().replace("-", " ")
    return " ".join(re.sub(r"[^a-z ]", "", s).split())


def match(fg, m):
    fg = fg.assign(trunc=fg.name.str.contains("…"), key=fg.name.str.replace("…", "", regex=False).map(norm))
    exact = dict(zip(fg[~fg.trunc].key, fg[~fg.trunc].index))

    def key(pn):
        last, first = pn.split(", ", 1) if ", " in pn else (pn, "")
        return norm(f"{first} {last}")
    idx = []
    for k in m.player_name.map(key):
        j = exact.get(k)
        if j is None:  # FanGraphs truncates long names with an ellipsis: match on the prefix
            c = fg[fg.trunc & fg.key.map(lambda p: k.startswith(p) and len(p) >= 8)]
            j = c.index[0] if len(c) == 1 else None
        idx.append(j)
    m = m.assign(fg_idx=idx).dropna(subset=["fg_idx"])
    for c in ["fg_stuff", "fg_location", "fg_pitching"]:
        m[c] = fg.loc[m.fg_idx.astype(int), c].to_numpy()
    return m


def main():
    fg = parse(SRC)
    m = pd.read_csv(OUT / "pitchers_2025_to_2026.csv")
    n_all = len(m)
    m = match(fg, m)
    res = {"fangraphs_rows_parsed": int(len(fg)), "pitchers_matched": int(len(m)), "pitchers_in_test": int(n_all),
           "corr_ep_vs_fg_stuff_2025": round(corr(m.stuff_base, m.fg_stuff), 3)}
    preds = {"EP Stuff+": "stuff_base", "EP Stuff+ (with SSW)": "stuff_ssw", "FanGraphs Stuff+": "fg_stuff",
             "FanGraphs Pitching+": "fg_pitching", "Run value 2025": "rv100", "K-BB% 2025": "k_bb"}
    tab = []
    for tgt, tl in [("rv100_next", "Run value per 100 pitches, 2026"), ("k_bb_next", "K-BB%, 2026")]:
        for name, col in preds.items():
            lo, hi = boot_corr(m[col], m[tgt])
            tab.append({"target": tl, "predictor": name, "r": round(corr(m[col], m[tgt]), 3),
                        "ci": [round(lo, 3), round(hi, 3)]})
    res["year_to_year"] = tab
    for tgt in ["rv100_next", "k_bb_next"]:
        d = boot_diff(m.stuff_base, m.fg_stuff, m[tgt])
        res[f"ep_minus_fg_{tgt}"] = {"diff": round(d[0], 3), "ci": [round(d[1], 3), round(d[2], 3)]}
        d = boot_diff(m.stuff_ssw, m.fg_stuff, m[tgt])
        res[f"ep_ssw_minus_fg_{tgt}"] = {"diff": round(d[0], 3), "ci": [round(d[1], 3), round(d[2], 3)]}
    (OUT / "fangraphs_benchmark.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
