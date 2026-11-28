"""Step 4: flag promising players as scouting reports stream in.

Plan:
1. Load the 1,000 players (step1.load_rows) and buy 50 labels spread across
   the quality ranking (step2.label_spread).
2. Fit two ridge models (step2.fit_ridge): one for OVR with step2.features,
   and one for Age. The Age model adds pace and stamina stats, which drop
   as players get older.
3. Score every pool player as z(predicted OVR) - z(predicted Age), the same
   "good and young" score as step 1, using the pool's means and spreads.
   The threshold is the pool's 90th percentile of that score.
4. Read stream_reports.csv one row at a time, in file order. Score each
   report with the fixed models and threshold, and flag it right away if it
   beats the threshold. No later report can change an earlier decision.
"""
import json
import os
import statistics

from oracle import spent
from step1 import load_rows
from step2 import features, label_spread, fit_ridge, predict

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
AGE_EXTRA = ["Acceleration", "Sprint Speed", "Stamina", "Agility", "Composure"]
TOP_SHARE = 0.10


def age_features(row):
    return features(row) + [row.get(c, 0.0) for c in AGE_EXTRA]


def dot(w, x):
    return sum(a * b for a, b in zip(w, x))


def main():
    rows = load_rows()
    labels = label_spread(rows)
    ids = list(labels)
    w_ovr = fit_ridge([features(rows[i]) for i in ids], [labels[i]["OVR+"] for i in ids])
    w_age = fit_ridge([age_features(rows[i]) for i in ids], [labels[i]["Age-"] for i in ids])

    # Reference scale and threshold come from the pool only.
    po = [predict(w_ovr, r) for r in rows]
    pa = [dot(w_age, age_features(r)) for r in rows]
    mo, so = statistics.mean(po), statistics.pstdev(po) or 1.0
    ma, sa = statistics.mean(pa), statistics.pstdev(pa) or 1.0

    def score(r):
        return (predict(w_ovr, r) - mo) / so - (dot(w_age, age_features(r)) - ma) / sa

    pool = sorted(score(r) for r in rows)
    thr = pool[int(len(pool) * (1 - TOP_SHARE))]
    print(f"Players: {len(rows)}, labelled: {spent()}, flag threshold: {thr:+.2f}")

    flagged = []
    print(" Row  predOVR  predAge  Score  Flag")
    for n, r in enumerate(load_rows(STREAM)):  # decide on each report as it arrives
        s = score(r)
        flag = s >= thr
        if flag:
            flagged.append(n)
            print(f"{n:>4}  {predict(w_ovr, r):>7.1f}  {dot(w_age, age_features(r)):>7.1f}  {s:+.2f}  YES")
    print(f"Flagged {len(flagged)} reports for a closer look")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
