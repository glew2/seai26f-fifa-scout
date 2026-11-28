"""Step 8: which one stat should each youngster work on to raise his OVR most?

Plan:
1. Load the players (step1.load_rows). Spend half the label budget on a
   spread sample along the quality ranking (step2.label_spread), so the
   model sees the whole range of players.
2. Spend the other half round-robin on each youngster and his nearest
   neighbours in face-stat space. A winger and a centre-back gain from
   different stats, so each youngster needs labelled players like him.
3. For each youngster, fit a locally weighted ridge model of OVR on the
   standardized trainable stats (step2.fit_ridge). Labelled players close
   to him get more weight, which is done by scaling their rows by sqrt(w).
4. The gain for a stat is the local slope times a realistic improvement of
   up to 5 points, capped by the room left below 99. The stat with the
   largest gain is the advice.
"""
import json
import math
import statistics

from oracle import label, spent, BudgetSpent
from step1 import load_rows, BUDGET, FACE
from step2 import label_spread, fit_ridge

YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
NOT_STATS = set(FACE) | {"Weak foot", "Skill moves"}
STEP, CAP, LAM = 5.0, 99.0, 5.0


def main():
    rows = load_rows()
    cols = [c for c in rows[0] if c not in NOT_STATS]
    mu = {c: statistics.mean(r[c] for r in rows) for c in rows[0]}
    sd = {c: statistics.pstdev(r[c] for r in rows) or 1.0 for c in rows[0]}

    def z(r, cs):
        return [(r[c] - mu[c]) / sd[c] for c in cs]

    def dist(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(z(a, FACE), z(b, FACE))))

    labels = label_spread(rows, budget=BUDGET // 2)
    near = {y: sorted(range(len(rows)), key=lambda i: dist(rows[y], rows[i])) for y in YOUNG}
    pos = {y: 0 for y in YOUNG}
    full = False
    while not full and spent() < BUDGET:
        for y in YOUNG:
            while near[y][pos[y]] in labels:
                pos[y] += 1
            i = near[y][pos[y]]
            try:
                labels[i] = label(i)
            except BudgetSpent:
                full = True
                break
            if spent() >= BUDGET:
                full = True
                break
    ids = list(labels)
    print(f"Players: {len(rows)}, labelled: {spent()}, stats considered: {len(cols)}")

    advice = {}
    print(" Row   OVR(pred)  Best stat             now  gain")
    for y in YOUNG:
        d = {i: dist(rows[y], rows[i]) for i in ids}
        h = statistics.median(d.values()) or 1.0
        X, t = [], []
        for i in ids:
            s = math.exp(-0.5 * (d[i] / h) ** 2) ** 0.5
            X.append([s] + [s * v for v in z(rows[i], cols)])
            t.append(s * labels[i]["OVR+"])
        w = fit_ridge(X, t, lam=LAM)
        pred = w[0] + sum(a * b for a, b in zip(w[1:], z(rows[y], cols)))
        gain = {c: w[k + 1] / sd[c] * max(0.0, min(STEP, CAP - rows[y][c]))
                for k, c in enumerate(cols)}
        best = max(gain, key=gain.get)
        advice[str(y)] = best
        print(f"{y:>4}  {pred:>9.1f}  {best:<20} {rows[y][best]:>4.0f}  {gain[best]:+.2f}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
