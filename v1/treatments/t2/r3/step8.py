"""Step 8: which one stat should each youngster work on to raise his rating most?

Idea: reuse the step-2 ridge model (OVR+ from all other columns). For each
youngster and each trainable stat (everything except OVR+ and Age-), raise
that stat by a realistic step (10% of the column's range, capped at the
column's maximum) and see how much the predicted OVR goes up. The stat
with the biggest gain is the advice.
"""
import json

from step1 import load, OVR, AGE
from step2 import fit_ridge

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 0.10


def best_stat(row, feats, pred, lo, hi):
    """Return (stat, gain) with the largest predicted OVR gain for this row."""
    base = pred(row)
    gains = {}
    for f in feats:
        new = min(hi[f], row[f] + STEP * (hi[f] - lo[f]))
        gains[f] = pred({**row, f: new}) - base
    f = max(feats, key=lambda k: gains[k])
    return f, gains[f]


if __name__ == "__main__":
    rows = load()
    feats = [k for k in rows[0] if k != OVR]
    trainable = [k for k in feats if k != AGE]
    lo = {f: min(r[f] for r in rows) for f in trainable}
    hi = {f: max(r[f] for r in rows) for f in trainable}
    pred = fit_ridge(rows, feats)

    print(f"Loaded {len(rows)} players. Model: ridge OVR+ from {len(feats)} stats.")
    print(f"Each stat raised by {STEP:.0%} of its range (capped at max); best gain shown.")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'stat':<22} {'now':>6} {'gain':>6}")
    advice = {}
    for i in YOUNGSTERS:
        r = rows[i]
        f, g = best_stat(r, trainable, pred, lo, hi)
        advice[str(i)] = f
        print(f"{i:>5} {int(r[AGE]):>4} {int(r[OVR]):>4} {f:<22} {r[f]:>6.1f} {g:>+6.2f}")
    print(json.dumps({"advice": advice}))
