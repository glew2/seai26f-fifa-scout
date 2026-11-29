"""Step 8: which one stat should each youngster work on to raise his rating most?

Strategy:
  1. Reuse step2's label_spread to label a representative sample, and fit
     step2's ridge model for OVR+ on step2's features.
  2. For each youngster, raise each free stat by STEP points (capped at 99),
     one stat at a time, and re-predict OVR+ with step2's predict.
  3. Advise the stat whose improvement raises the predicted OVR+ the most.
     The model is non-linear in the stats (best-of profiles, top-3 face stats),
     so the advice depends on each player's own profile.
"""
import json

from step1 import load, num
from step2 import label_spread, features, fit, predict
from step5 import GOALS

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 5
FIXED = {"Weak foot", "Skill moves"}


def best_stat(w, row, cols):
    base = predict(w, row)
    gains = []
    for c in cols:
        v = num(row.get(c))
        if v is None:
            continue
        trial = dict(row)
        trial[c] = str(min(99.0, v + STEP))
        gains.append((predict(w, trial) - base, c))
    gains.sort(key=lambda g: (-g[0], g[1]))
    return base, gains


def main():
    rows = load()
    labels = label_spread(rows)
    idx = list(labels)
    w = fit([features(rows[i]) for i in idx], [labels[i]["OVR+"] for i in idx])
    cols = [c for c in rows[0] if c not in GOALS and c not in FIXED]

    print(f"Labelled {len(idx)} players; gain = predicted OVR rise for +{STEP} in one stat")
    print(" Row  PredOVR  Best stat           Gain   Runner-up           Gain")
    advice = {}
    for i in YOUNGSTERS:
        base, gains = best_stat(w, rows[i], cols)
        (g1, c1), (g2, c2) = gains[0], gains[1]
        advice[str(i)] = c1
        print(f"{i:>4}  {base:>7.1f}  {c1:<18}  {g1:>5.2f}   {c2:<18}  {g2:>5.2f}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
