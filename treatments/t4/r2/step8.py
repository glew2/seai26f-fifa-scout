"""Step 8: which one stat should each youngster work on to raise his rating most?

Approach: reuse step 2's OVR+ model. For each youngster, make one "what if"
copy per trainable stat with that stat raised by a realistic training step
(+5 points on 0-99 stats, +1 star on Weak foot / Skill moves), capped at the
best value seen in fifa1000.csv. Step 2's model predicts OVR+ for every copy.
The stat whose raise gives the biggest predicted gain is the advice.
OVR+ and Age- cannot be trained, so they are excluded.
"""
import json

import numpy as np

from step1 import load
from step2 import guess_ovr, TARGET

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STAR_COLS = {"Weak foot": 1, "Skill moves": 1}
STEP = 5


def main():
    header, X = load()
    stats = [c for c in header if c not in (TARGET, "Age-")]
    cap = X.max(axis=0)

    # Baseline rows, then one raised copy per (youngster, stat).
    G = [X[i] for i in YOUNGSTERS]
    for i in YOUNGSTERS:
        for c in stats:
            j = header.index(c)
            r = X[i].copy()
            r[j] = min(r[j] + STAR_COLS.get(c, STEP), cap[j])
            G.append(r)
    preds, mae = guess_ovr(header, X, header, np.array(G))

    n, k = len(YOUNGSTERS), len(stats)
    base = preds[:n]
    gains = preds[n:].reshape(n, k) - base[:, None]

    print(f"OVR+ model from step 2 (5-fold CV MAE {mae:.2f}). Each stat raised by "
          f"+{STEP} (+1 for Weak foot/Skill moves), capped at the data max.")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'model':>6}  {'best stat':<20} {'gain':>5}  runner-up")
    ia, io = header.index("Age-"), header.index(TARGET)
    advice = {}
    for r, i in enumerate(YOUNGSTERS):
        order = np.argsort(-gains[r], kind="stable")
        best, second = order[0], order[1]
        advice[str(i)] = stats[best]
        print(f"{i:>5} {X[i, ia]:>4.0f} {X[i, io]:>4.0f} {base[r]:>6.1f}  "
              f"{stats[best]:<20} {gains[r, best]:>+5.2f}  "
              f"{stats[second]} ({gains[r, second]:+.2f})")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
