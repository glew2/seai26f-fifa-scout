"""Step 4: flag promising players as stream reports arrive, one at a time.

Reuses step2's spread labelling and ridge fit. With the 50 labels we fit
two models from the free stats: one guesses OVR+ and one guesses Age-.
Each player gets a score of predicted OVR minus predicted age, the same
trade-off that step1 uses to break ties.

The bar for a "closer look" is the top 10% of that score across the
1,000 scout players. That makes it fixed before the stream starts, so each
report is decided on its own as soon as it arrives.
"""
import json
import os

from oracle import label, spent
from step1 import load
from step2 import features, fit, spread_labels

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TOP = 0.10


def age_features(r):
    return features(r) + [r["Acceleration"], r["Sprint Speed"], r["Agility"],
                          r["Balance"], r["Stamina"], r["Composure"]]


def main():
    rows = load()
    ids = list(spread_labels(rows))               # 50 labels spread over quality
    labs = {i: label(i) for i in ids}             # re-asking is free
    w_ovr = fit([features(rows[i]) for i in ids], [labs[i]["OVR+"] for i in ids])
    w_age = fit([age_features(rows[i]) for i in ids], [labs[i]["Age-"] for i in ids])

    def score(r):
        ovr = sum(a * b for a, b in zip(w_ovr, features(r)))
        age = sum(a * b for a, b in zip(w_age, age_features(r)))
        return ovr, age, ovr - age

    pool = sorted(score(r)[2] for r in rows)
    bar = pool[int(len(pool) * (1 - TOP))]
    print(f"Labelled {spent()} players; flag bar (pred OVR - pred Age) = {bar:.2f}")
    print(f"{'row':>4} {'pOVR':>6} {'pAge':>6} {'score':>7}  decision")

    flagged = []
    for i, r in enumerate(load(STREAM)):          # one report at a time, file order
        ovr, age, s = score(r)
        if s >= bar:
            flagged.append(i)
            print(f"{i:>4} {ovr:>6.1f} {age:>6.1f} {s:>7.2f}  LOOK CLOSER")
    print(f"Flagged {len(flagged)} reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
