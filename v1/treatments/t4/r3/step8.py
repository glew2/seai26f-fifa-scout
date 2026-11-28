"""Step 8: which one stat should each youngster work on to raise his rating the most?

Approach: reuse step1's loader and step2's model selection (best CV regressor for OVR+).
1. Fit step2's best model (stats -> OVR+) on all players.
2. For each youngster, try improving one trainable stat at a time by a fixed,
   realistic step (+5 points, capped at 99; +1 star for Weak foot / Skill moves,
   capped at 5) and predict the new OVR+.
3. Advise the stat with the largest predicted OVR+ gain.
Not trainable, so never advised: Age- and the summary ratings (PAC, SHO, PAS, DRI,
DEF, PHY), which are aggregates of the detailed stats rather than skills to practise.
"""
import json

import numpy as np

from step1 import load_data
from step2 import pick_and_fit, TARGET

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
FIXED = {"Age-", "PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}
STAR_COLS = {"Weak foot", "Skill moves"}
STEP, STAR_STEP = 5, 1


def best_stat(model, x, feats):
    """Return (stat, gain, new_value) with the biggest predicted OVR gain for one player."""
    base = model.predict(x[None])[0]
    trials = []
    for j, col in enumerate(feats):
        if col in FIXED:
            continue
        cap, step = (5, STAR_STEP) if col in STAR_COLS else (99, STEP)
        if x[j] >= cap:
            continue
        xt = x.copy()
        xt[j] = min(cap, x[j] + step)
        trials.append((model.predict(xt[None])[0] - base, col, xt[j]))
    gain, col, new = max(trials, key=lambda t: t[0])
    return col, float(gain), float(new), float(base)


def main():
    header, data = load_data()
    t = header.index(TARGET)
    X, y = np.delete(data, t, axis=1), data[:, t]
    feats = [c for c in header if c != TARGET]
    best, model, results = pick_and_fit(X, y)
    print(f"Loaded {len(y)} players. OVR model: {best} "
          f"(5-fold CV MAE {results[best]:.2f}).")
    print(f"Each stat tried at +{STEP} points (+{STAR_STEP} star for weak foot/skill moves).\n")
    print(f"{'Row':>5} {'Age':>4} {'OVR':>4} {'Pred':>5}  {'Work on':>20} {'Now':>5} {'To':>5} {'Gain':>6}")

    advice = {}
    age_i = feats.index("Age-")
    for r in YOUNGSTERS:
        x = X[r].copy()
        col, gain, new, base = best_stat(model, x, feats)
        advice[str(r)] = col
        print(f"{r:>5} {int(x[age_i]):>4} {int(y[r]):>4} {base:>5.1f}  {col:>20} "
              f"{x[feats.index(col)]:>5.0f} {new:>5.0f} {gain:>+6.2f}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
