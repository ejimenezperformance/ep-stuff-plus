"""Known-answer checks, both directions. Run: python tests/test_known_answer.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import train_group, BASE, SSW  # noqa: E402

rng = np.random.default_rng(7)
N = 60_000
results = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    results.append(ok)


def world(ssw_effect):
    X = pd.DataFrame({c: rng.normal(0, 1, N) for c in SSW})
    X["game_pk"] = rng.integers(0, 2000, N)
    # better velocity and more vertical break lower the batter's run value (good for the pitcher)
    signal = -0.010 * X.velo - 0.006 * X.ivb - ssw_effect * X.ssw_dev
    X["target"] = signal + rng.normal(0, 0.08, N)
    return X, signal


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def compare(ssw_effect, seeds=(0, 1, 2)):
    """Average over three training seeds: a single seed moves the error by several percent."""
    X, signal = world(ssw_effect)
    tr, te = X.iloc[: N // 2], X.iloc[N // 2:]
    eb, es = [], []
    for sd in seeds:
        mb, ms = train_group(tr, BASE, seed=sd), train_group(tr, SSW, seed=sd)
        eb.append(rmse(mb.predict(te[BASE]), signal.iloc[N // 2:]))
        es.append(rmse(ms.predict(te[SSW]), signal.iloc[N // 2:]))
    return float(np.mean(eb)), float(np.mean(es)), mb, te


# 1) SSW carries real signal -> the SSW model must recover it
eb, es, _, _ = compare(0.008)
check("SSW has an effect -> SSW model is clearly closer to the truth (>= 30%)", es < 0.7 * eb, f"error base {eb:.4f} vs ssw {es:.4f}")

# 2) SSW carries no signal -> adding it must not help
eb, es, mb, te = compare(0.0)
check("SSW has no effect -> no meaningful gain (< 15%, seed noise)", es > 0.85 * eb, f"error base {eb:.4f} vs ssw {es:.4f}")

# 3) Direction of the scale: more velocity -> lower predicted batter run value -> higher Stuff+
hi = te.assign(velo=2.0)[BASE]
lo = te.assign(velo=-2.0)[BASE]
d = float(np.mean(mb.predict(lo)) - np.mean(mb.predict(hi)))
check("Faster pitch -> lower expected run value (higher Stuff+)", d > 0, f"run value drop {d:.4f}")

print(f"\n{sum(results)}/{len(results)} known-answer checks passed")
sys.exit(0 if all(results) else 1)
