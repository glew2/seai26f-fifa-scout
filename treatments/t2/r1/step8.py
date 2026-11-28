"""Step 8: which one stat should each youngster work on to raise his rating most?

Reuses step1's loader and budget, step2's spread labelling and ridge fit, and
step5's goal list. We spend 40 labels spread over the quality proxy, plus the
10 youngsters themselves, which keeps the total within 50.

For each youngster we fit a locally weighted ridge model of OVR on all
standardised free stats. Labelled players who look like him, for example
keepers when he is a keeper, carry more weight.

The advice is the stat with the largest predicted OVR gain from a realistic
+10 points of training, capped at 99.
"""
import json
import math

from oracle import label, spent
from step1 import load, BUDGET
from step2 import fit, spread_labels
from step5 import GOALS

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
SKIP = set(GOALS) | {"Weak foot", "Skill moves"}
STEP, CAP, LAM = 10.0, 99.0, 3.0


def main():
    rows = load()
    cols = [c for c in rows[0] if c not in SKIP]
    mean = {c: sum(r[c] for r in rows) / len(rows) for c in cols}
    sd = {c: (sum((r[c] - mean[c]) ** 2 for r in rows) / len(rows)) ** 0.5 or 1.0
          for c in cols}
    z = lambda r: [(r[c] - mean[c]) / sd[c] for c in cols]

    labs = spread_labels(rows, budget=BUDGET - len(YOUNGSTERS))
    for i in YOUNGSTERS:
        labs[i] = label(i)["OVR+"]                  # re-asking is free
    ids = sorted(labs)
    Z = {i: z(rows[i]) for i in ids}

    advice = {}
    print(f"Labelled {spent()} players; gain = predicted OVR rise from "
          f"+{STEP:.0f} in one stat")
    print(f"{'row':>4} {'OVR':>5}  top stats to work on (predicted gain)")
    for y in YOUNGSTERS:
        zy = Z[y]
        d2 = {i: sum((a - b) ** 2 for a, b in zip(Z[i], zy)) for i in ids}
        h2 = sorted(d2.values())[len(ids) // 2] or 1.0   # median distance^2
        wt = {i: math.exp(-d2[i] / (2 * h2)) for i in ids}
        X = [[math.sqrt(wt[i])] + [math.sqrt(wt[i]) * v for v in Z[i]] for i in ids]
        t = [math.sqrt(wt[i]) * labs[i] for i in ids]
        w = fit(X, t, lam=LAM)
        r = rows[y]
        gains = sorted(((w[k + 1] / sd[c] * max(0.0, min(STEP, CAP - r[c])), c)
                        for k, c in enumerate(cols)), reverse=True)
        advice[str(y)] = gains[0][1]
        top = ", ".join(f"{c} {r[c]:.0f} (+{g:.2f})" for g, c in gains[:3])
        print(f"{y:>4} {labs[y]:>5.0f}  {top}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
