"""Step 8: which one stat should each youngster work on to raise his rating most?

Idea (reuses step 2): learn OVR+ from all other stats with step 2's model
picker (ridge vs boosted trees, best by 5-fold CV). For each youngster, raise
one stat at a time by one standard deviation of that stat (capped at the
dataset maximum, so 1-5 scales like Skill moves stay fair) and predict the
new OVR. The stat giving the biggest predicted gain is the advice.
Age- is left out because a player cannot train his age.
"""
import json

import numpy as np

from step1 import load
from step2 import guess_ovr

ROWS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]


def best_stat(header, X, rows=ROWS):
    """Return ({row: (stat, gain)}, model name, CV MAE per model)."""
    cand = [c for c in header if c not in ("OVR+", "Age-")]
    sd, top = X.std(axis=0), X.max(axis=0)
    batch = []
    for i in rows:
        batch.append(X[i].copy())                    # unchanged player
        for c in cand:
            j = header.index(c)
            r = X[i].copy()
            r[j] = min(r[j] + sd[j], max(top[j], r[j]))
            batch.append(r)
    pred, model, mae = guess_ovr(header, X, header, np.array(batch))
    pred = pred.reshape(len(rows), len(cand) + 1)
    out = {}
    for n, i in enumerate(rows):
        gains = pred[n, 1:] - pred[n, 0]
        k = int(np.argmax(gains))
        out[i] = (cand[k], float(gains[k]), float(pred[n, 0]))
    return out, model, mae


def main():
    header, X = load()
    advice, model, mae = best_stat(header, X)
    age, ovr = X[:, header.index("Age-")], X[:, header.index("OVR+")]
    print(f"Players: {len(X)}; OVR model: {model} "
          f"(5-fold CV mean abs error {mae[model]:.2f})")
    print("Each stat raised by one std dev (capped at the dataset max); "
          "advice = stat with the biggest predicted OVR gain\n")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'model':>6} {'work on':>20} {'gain':>6}")
    for i, (c, g, p) in advice.items():
        print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {p:>6.1f} {c:>20} {g:>+6.2f}")
    print("\n(Model-based estimate; an association, not a guaranteed effect.)")
    print(json.dumps({"advice": {str(i): v[0] for i, v in advice.items()}}))


if __name__ == "__main__":
    main()
