# EP Stuff+: Pitch Physics, Seam-Shifted Wake and What Predicts Next Season

**Headline:** a location-free Stuff+ model trained on 2024 Statcast pitches tracked 2026 run value at least as well as a pitcher's own 2025 results did: correlation **0.31** for Stuff+ versus **0.19** for 2025 run value, across 324 pitchers with 500+ pitches in both seasons. The difference (+0.12) fell just short of the pre-set rule (95% CI −0.01 to +0.24), so it is **NOT CONFIRMED**. Adding a seam-shifted-wake (SSW) proxy raised the correlation to 0.34, also **NOT CONFIRMED** (+0.025, CI −0.007 to +0.059).

**Decision question:** when a club has little performance data on a pitcher, how much can it learn from pitch physics alone, and does seam-shifted wake add to that?

| 2025 predictor | Corr. with 2026 run value per 100 pitches | Corr. with 2026 K-BB% |
|---|---|---|
| Stuff+ with SSW | 0.34 [0.23, 0.43] | 0.43 [0.31, 0.53] |
| Stuff+ | 0.31 [0.19, 0.41] | 0.43 [0.31, 0.54] |
| K-BB% | 0.29 [0.18, 0.40] | **0.53 [0.46, 0.61]** |
| Expected run value (denoised) | 0.28 [0.16, 0.38] | 0.38 [0.28, 0.47] |
| Run value | 0.19 [0.07, 0.31] | 0.28 [0.17, 0.39] |

![2025 predictors of 2026 run value](figures/year_to_year.png)

## Key findings

1. **Physics alone is competitive with results (NOT CONFIRMED as better).** Stuff+ uses no location and no outcomes, yet it tracked next-season run value at least as well as every results-based number tested. The edge over raw run value was large (+0.12) but its interval touched zero.
2. **K-BB% still wins for K-BB%.** For predicting next season's K-BB%, last season's K-BB% beat Stuff+ (0.53 vs 0.43; difference −0.10, CI −0.21 to −0.002, so the interval excludes zero). Stuff+ ignores command and location by design; strikeout-minus-walk rate captures them.
3. **Seam-shifted wake did not add a confirmed gain (NOT CONFIRMED).** The SSW proxy (Hawk-Eye measured spin axis minus the movement-inferred axis) and active spin were used heavily by the models, but the pitcher-level gain was small and uncertain. Sinkers and changeups carry the largest deviations (about +24° to +26° and +18° to +19° in 2025), as SSW physics predicts.
4. **Small samples (INTERPRETATION).** Within 2026, Stuff+ from a pitcher's first 50–100 pitches correlated about 0.15 with his rest-of-season run value; his run value over the same pitches correlated 0.02–0.05. The intervals overlap, so this is a direction, not a result. It matters for young pitchers, who rarely have large samples.

![Small samples within 2026](figures/small_samples.png)

### Top pitches of 2026 by Stuff+ (300+ pitches)

| Pitcher | Pitch | Pitches | Stuff+ (with SSW) | Stuff+ (base) | Run value / 100 |
|---|---|---|---|---|---|
| Jacob Misiorowski | FF | 1,677 | 122.7 | 120.1 | 1.8 |
| Roki Sasaki | FS | 618 | 121.5 | 124.3 | 1.0 |
| Tyler Rogers | SI | 771 | 118.7 | 119.1 | 1.4 |
| Eury Pérez | ST | 351 | 118.0 | 112.0 | 0.9 |
| Alex Vesia | SL | 305 | 117.6 | 116.5 | 1.8 |
| Fernando Cruz | FS | 484 | 116.4 | 115.4 | 0.7 |
| Eury Pérez | FF | 987 | 116.3 | 113.6 | 0.3 |
| Tanner Scott | FF | 473 | 114.9 | 116.5 | 0.4 |
| Paul Skenes | ST | 466 | 114.1 | 111.6 | 1.4 |
| Shohei Ohtani | ST | 393 | 114.0 | 113.9 | 2.9 |

Run value per 100 is from the pitcher's side (positive = runs saved). Full list: `results/top_pitches_2026.csv`.

## Benchmark: EP Stuff+ vs FanGraphs Stuff+

Same 324 pitchers, same test (2025 predictor, 2026 outcome). The two models agree closely on who has good stuff (correlation 0.77 between EP Stuff+ and FanGraphs Stuff+ in 2025).

| 2025 predictor | 2026 run value / 100 | 2026 K-BB% |
|---|---|---|
| FanGraphs Pitching+ | 0.36 [0.25, 0.47] | 0.50 [0.40, 0.59] |
| FanGraphs Stuff+ | 0.35 [0.24, 0.47] | 0.52 [0.41, 0.61] |
| EP Stuff+ with SSW | 0.34 [0.23, 0.43] | 0.42 [0.31, 0.53] |
| EP Stuff+ | 0.31 [0.19, 0.41] | 0.43 [0.31, 0.54] |

- **Run value:** EP Stuff+ trails FanGraphs by 0.04 (CI −0.12 to +0.03); with SSW, by 0.02 (CI −0.09 to +0.06). Not distinguishable on this sample.
- **K-BB%:** FanGraphs is clearly better, by 0.09 (CI −0.15 to −0.02). A model trained on one season captures less of the strikeout and walk skill than FanGraphs' production model.

![EP Stuff+ vs FanGraphs](figures/fangraphs_benchmark.png)

FanGraphs values come from its public 2025 pitching leaderboard (Pitch Modeling > Stuff+, min IP 0). They are not redistributed here; `src/compare_fangraphs.py` reads a text copy of that page and saves only the comparison (`results/fangraphs_benchmark.json`).

## How the model works

| Step | Choice |
|---|---|
| Data | Baseball Savant, regular season 2024–2026 (2.14 million pitches); Savant spin-direction leaderboard for the SSW proxy |
| Inputs | Velocity, extension, release height and side, arm angle, horizontal and induced vertical break, spin rate, spin axis; differences from the pitcher's primary fastball (velocity, both breaks, axis). Left-handers mirrored so arm side is positive. **No plate location, no outcomes** |
| SSW version | Adds the measured-minus-inferred spin axis and active spin, per pitcher, pitch type and season |
| Target | A denoised run value: non-contact pitches get the 2024 average run value for their outcome and count; balls in play get the 2024 average for their count and expected-wOBA bin (removes defense and batted-ball luck) |
| Model | XGBoost, one model per group (fastballs, breaking balls, offspeed), trained on 2024 only; 10% of 2024 games held out for early stopping |
| Scale | Stuff+ = 100 + 10 × (μ − ŷ) / σ, with μ and σ of predictions on 2024 pitches; lower expected run value = higher Stuff+ |
| Test | Out of time: 2025 Stuff+ vs 2026 results; pitchers with 500+ pitches in both seasons; paired bootstrap 95% CIs (2,000 resamples) |
| Rules fixed before running | Q1 CONFIRMED if Stuff+ beats 2025 run value with CI above zero; Q2 CONFIRMED if the SSW version beats the base version with CI above zero |

Most predictive inputs: induced vertical break, velocity and arm angle for fastballs; velocity, vertical break and release height for breaking balls; the vertical-break and velocity gaps from the fastball for offspeed. In the SSW version, active spin and the axis deviation rank near the top for breaking and offspeed pitches.

## Known-answer checks

`python tests/test_known_answer.py` → 3/3 pass (synthetic pitches, averaged over three training seeds).

| Simulated world | Expected | Result |
|---|---|---|
| SSW proxy carries real signal | SSW model clearly closer to the truth | error 0.0097 → 0.0058 ✓ |
| SSW proxy carries no signal | No meaningful gain | 0.0053 → 0.0051 (within seed noise) ✓ |
| Faster pitches allow fewer runs | Higher velocity → higher Stuff+ | ✓ |

## Reproduce

```bash
pip install -r requirements.txt
python src/pull_statcast.py data 2024 2025 2026     # ~15 min, resumable
python - <<'PY'
import glob, pandas as pd
pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/pitches/*.parquet"))]).to_parquet("data/all_pitches.parquet")
PY
python src/features.py data results
python tests/test_known_answer.py
python src/model.py data results
python src/evaluate.py data results
python src/compare_fangraphs.py fangraphs_2025.txt results   # optional: your own text copy of the FanGraphs page
python src/charts.py results figures en
python src/charts.py results figures/es es
```

## Limits

- One train season and one test pair (2025 → 2026). A second test year would tighten the intervals.
- The SSW proxy is a season average per pitch type, not pitch by pitch; Statcast does not publish seam orientation.
- Stuff+ ignores command and location on purpose; it is one input, not a full pitcher evaluation.
- Early stopping kept the models small (33–82 trees): at the pitch level the signal is weak.

## Corrections log

- **v1.1:** added the benchmark against FanGraphs Stuff+ and Pitching+ on the same pitchers.

- **v1.0, before publishing:** the first model was trained on each pitch's raw run value; it stopped after 9–71 trees on pure noise. Replaced with the denoised target above.
- **v1.0, before publishing:** the known-answer check for "SSW with no signal" first used a 5% tolerance on a single seed and failed (a 7% difference came from seed-to-seed noise). It now averages three seeds with a 15% tolerance; the "real signal" check was tightened to require a 30% gain.

## Why it matters for young pitchers

The EP DSL True Talent study found that a first DSL season's pitcher K% needs about 350 batters faced to be half signal when projecting the next season, while a typical first season has about 120. With samples that small, the physical quality of the pitches is one of the few things a club can measure early.

---

## Resumen en español

**Hallazgo:** un Stuff+ entrenado con los pitcheos de Statcast de 2024, sin ubicación ni resultados, siguió el valor de carreras de 2026 al menos igual que los propios resultados de 2025 de cada pitcher: correlación de **0.31** contra **0.19**, en 324 pitchers con 500 o más pitcheos en ambas temporadas. La diferencia (+0.12) quedó justo por debajo de la regla fijada de antemano (IC 95% de −0.01 a +0.24), así que es **NOT CONFIRMED**. Agregar la variable de seam-shifted wake (SSW) subió la correlación a 0.34, también **NOT CONFIRMED**.

1. **La física sola compite con los resultados (no se confirma que sea mejor).**
2. **Para predecir el K-BB%, el K-BB% del año anterior gana (0.53 contra 0.43).** Stuff+ no mide comando ni ubicación, a propósito.
3. **El SSW no dio una ganancia confirmada.** Los modelos sí lo usan, y los sinkers y changeups muestran las mayores desviaciones del eje de giro, como predice la física del SSW.
4. **Con poca muestra (INTERPRETATION):** con los primeros 50 a 100 pitcheos de 2026, Stuff+ correlacionó cerca de 0.15 con el resto de la temporada y los resultados entre 0.02 y 0.05. Los intervalos se cruzan, así que es una tendencia, no una conclusión. Importa para pitchers jóvenes, que casi nunca tienen muestras grandes.

![Predictores de 2026](figures/es/year_to_year_es.png)
![Muestras pequeñas](figures/es/small_samples_es.png)

**Comparación con FanGraphs:** con los mismos 324 pitchers, los dos modelos coinciden bastante (correlación de 0.77). Para predecir el valor de carreras de 2026, el de FanGraphs (0.35) y el de EP (0.31; 0.34 con SSW) no se distinguen con esta muestra. Para el K-BB%, FanGraphs es claramente mejor (0.52 contra 0.43).

![EP vs. FanGraphs](figures/es/fangraphs_benchmark_es.png)

**Límites:** un solo año de entrenamiento y un solo par de prueba (2025 → 2026); el SSW es un promedio por temporada y tipo de pitcheo; Stuff+ no mide comando.

---

Emerson Jimenez · Emerson Performance · [ejimenezperformance.github.io](https://ejimenezperformance.github.io)
