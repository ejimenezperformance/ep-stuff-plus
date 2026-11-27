"""EP-style charts. Usage: python src/charts.py results figures [en|es]"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT, FIG = Path(sys.argv[1]), Path(sys.argv[2])
LANG = sys.argv[3] if len(sys.argv) > 3 else "en"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, GOLD, BLUE, MUTED, GRID = "#0B1B33", "#B8862A", "#2A62A8", "#6B7280", "#E5E1D6"
plt.rcParams.update({"font.family": ["DejaVu Sans"], "axes.edgecolor": MUTED, "text.color": NAVY,
                     "xtick.color": NAVY, "ytick.color": NAVY, "axes.labelcolor": NAVY, "font.size": 13})
S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
suf = "" if LANG == "en" else "_es"
T = {"en": {"pred": {"Stuff+ (with SSW)": "Stuff+ 2025 (with SSW)", "Stuff+ (base)": "Stuff+ 2025",
                     "K-BB% 2025": "K-BB% 2025", "Expected run value 2025 (denoised)": "Expected run value 2025",
                     "Run value 2025": "Run value 2025"},
            "x": "Correlation with 2026 run value per 100 pitches (95% CI)",
            "t1": f"Stuff+ tracked next season's run value at least as well as results ({S['pitchers']} pitchers)",
            "t2": "In small samples, Stuff+ looked steadier than results (wide uncertainty)",
            "x2": "First N pitches of 2026", "y2": "Correlation with rest-of-season run value",
            "s": "Stuff+ (first N pitches)", "r": "Run value (first N pitches)"},
     "es": {"pred": {"Stuff+ (with SSW)": "Stuff+ 2025 (con SSW)", "Stuff+ (base)": "Stuff+ 2025",
                     "K-BB% 2025": "K-BB% 2025", "Expected run value 2025 (denoised)": "Valor esperado de carreras 2025",
                     "Run value 2025": "Valor de carreras 2025"},
            "x": "Correlación con el valor de carreras por 100 pitcheos en 2026 (IC 95%)",
            "t1": f"Stuff+ siguió el año siguiente al menos igual que los resultados ({S['pitchers']} pitchers)",
            "t2": "Con poca muestra, Stuff+ fue más estable que los resultados (mucha incertidumbre)",
            "x2": "Primeros N pitcheos de 2026", "y2": "Correlación con el resto de la temporada",
            "s": "Stuff+ (primeros N pitcheos)", "r": "Valor de carreras (primeros N pitcheos)"}}[LANG]

rows = [r for r in S["year_to_year"] if r["target"].startswith("Run value")]
rows = sorted(rows, key=lambda r: r["r"])
fig, ax = plt.subplots(figsize=(11, 4.8))
for i, r in enumerate(rows):
    c = GOLD if "Stuff" in r["predictor"] else NAVY
    ax.plot(r["ci"], [i, i], color="#C9CFD8", lw=9, solid_capstyle="round")
    ax.scatter(r["r"], i, s=150, color=c, zorder=3, edgecolor="white", lw=1.5)
    ax.text(r["ci"][1] + 0.01, i, f"{r['r']:.2f}", va="center", fontsize=12)
ax.set_yticks(range(len(rows)), [T["pred"][r["predictor"]] for r in rows])
ax.set_xlim(0, 0.5); ax.set_xlabel(T["x"], fontsize=11.5)
ax.set_title(T["t1"], loc="left", fontweight="bold", fontsize=12.5)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / f"year_to_year{suf}.png", dpi=200); plt.close(fig)

ss = S["small_samples_2026"]
n = [r["first_pitches"] for r in ss]
fig, ax = plt.subplots(figsize=(10, 5.4))
for key, ci, c, lab in [("r_stuff", "r_stuff_ci", GOLD, T["s"]), ("r_results", "r_results_ci", NAVY, T["r"])]:
    v = [r[key] for r in ss]; lo = [r[ci][0] for r in ss]; hi = [r[ci][1] for r in ss]
    ax.fill_between(n, lo, hi, color=c, alpha=0.12)
    ax.plot(n, v, color=c, lw=2.5, marker="o", label=lab)
ax.axhline(0, color=MUTED, lw=1)
ax.set_xscale("log"); ax.set_xticks(n, [str(x) for x in n])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(T["x2"]); ax.set_ylabel(T["y2"])
ax.set_title(T["t2"], loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / f"small_samples{suf}.png", dpi=200); plt.close(fig)
print("ok", LANG)

# 3. Benchmark vs FanGraphs (only if the comparison was run)
B = OUT / "fangraphs_benchmark.json"
if B.exists():
    bj = json.loads(B.read_text(encoding="utf-8"))
    lab = {"en": {"EP Stuff+": "EP Stuff+", "EP Stuff+ (with SSW)": "EP Stuff+ (with SSW)",
                  "FanGraphs Stuff+": "FanGraphs Stuff+", "FanGraphs Pitching+": "FanGraphs Pitching+",
                  "Run value 2025": "Run value 2025", "K-BB% 2025": "K-BB% 2025",
                  "t": f"EP Stuff+ vs FanGraphs: same {bj['pitchers_matched']} pitchers, 2025 predicting 2026",
                  "rv": "2026 run value per 100 pitches", "kbb": "2026 K-BB%", "x": "Correlation (95% CI)"},
           "es": {"EP Stuff+": "EP Stuff+", "EP Stuff+ (with SSW)": "EP Stuff+ (con SSW)",
                  "FanGraphs Stuff+": "Stuff+ de FanGraphs", "FanGraphs Pitching+": "Pitching+ de FanGraphs",
                  "Run value 2025": "Valor de carreras 2025", "K-BB% 2025": "K-BB% 2025",
                  "t": f"EP Stuff+ vs. FanGraphs: los mismos {bj['pitchers_matched']} pitchers, 2025 para predecir 2026",
                  "rv": "Valor de carreras por 100 pitcheos 2026", "kbb": "K-BB% 2026", "x": "Correlación (IC 95%)"}}[LANG]
    order = ["Run value 2025", "K-BB% 2025", "EP Stuff+", "EP Stuff+ (with SSW)", "FanGraphs Stuff+", "FanGraphs Pitching+"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, tgt, tl in zip(axes, ["Run value per 100 pitches, 2026", "K-BB%, 2026"], [lab["rv"], lab["kbb"]]):
        rr = {r["predictor"]: r for r in bj["year_to_year"] if r["target"] == tgt}
        for i, p in enumerate(order):
            r = rr[p]
            c = BLUE if p.startswith("FanGraphs") else (GOLD if p.startswith("EP") else NAVY)
            ax.plot(r["ci"], [i, i], color="#C9CFD8", lw=8, solid_capstyle="round")
            ax.scatter(r["r"], i, s=130, color=c, zorder=3, edgecolor="white", lw=1.5)
            ax.text(r["ci"][1] + 0.01, i, f"{r['r']:.2f}", va="center", fontsize=11)
        ax.set_title(tl, fontsize=12.5, loc="left")
        ax.set_xlim(0, 0.72); ax.set_xlabel(lab["x"], fontsize=11)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(order)), [lab[p] for p in order])
    fig.suptitle(lab["t"], x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / f"fangraphs_benchmark{suf}.png", dpi=200); plt.close(fig)
    print("benchmark chart", LANG)
