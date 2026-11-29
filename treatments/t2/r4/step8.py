"""Step 8: which one stat should each youngster train to raise his OVR+ the most? (labels <= 50)

Fit the step-2/5 ridge model for OVR+, turn its weights into "OVR points per raw stat point",
then for each youngster pick the stat whose realistic improvement (+5 points, capped at 99;
+1 star for 1-5 star stats, capped at 5) adds the most predicted OVR."""
import csv, json
from oracle import label, spent
from step1 import DATA, BUDGET, load, ridge, zstats
from step2 import cv_error
from step4 import num

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP, CAP = 5.0, 99.0
STAR_COLS = {"Weak foot": (1.0, 5.0), "Skill moves": (1.0, 5.0)}

if __name__ == "__main__":
    head, feats, X = load()
    n, p = len(X), len(feats)
    # same spread-over-proxy labelling and lambda choice as steps 2 and 5
    order = sorted(range(n), key=lambda i: sum(X[i]) / len(X[i]))
    rows = sorted({order[int(q * (n - 1) / (BUDGET - 1))] for q in range(BUDGET)})
    y = [label(i)["OVR+"] for i in rows]
    Xl = [X[i] for i in rows]
    errs = {lam: cv_error(Xl, y, lam) for lam in (0.3, 1.0, 3.0, 10.0, 30.0)}
    lam = min(errs, key=errs.get)
    f = ridge(Xl, y, lam)
    b = f([0.0] * p)
    w = [f([1.0 if k == j else 0.0 for k in range(p)]) - b for j in range(p)]

    with open(DATA, newline="") as fh:
        raw = list(csv.DictReader(fh))
    stats = [zstats([v for v in (num(r[c]) for r in raw) if v is not None]) for c in feats]
    per_point = [w[j] / stats[j][1] for j in range(p)]  # OVR gain per raw stat point

    advice = {}
    print(f"Labelled {spent()} players. Ridge lambda = {lam} (CV RMSE {errs[lam]:.2f}).")
    print(f"{'row':>4} {'pred OVR':>8} {'best stat':>20} {'now':>5} {'+pts':>5} {'OVR gain':>8}")
    for i in YOUNGSTERS:
        best = None
        for j, c in enumerate(feats):
            step, cap = STAR_COLS.get(c, (STEP, CAP))
            v = num(raw[i][c])
            v = stats[j][0] if v is None else v
            inc = max(0.0, min(step, cap - v))
            gain = per_point[j] * inc
            if best is None or gain > best[0]:
                best = (gain, j, v, inc)
        gain, j, v, inc = best
        advice[str(i)] = feats[j]
        print(f"{i:>4} {f(X[i]):>8.1f} {feats[j]:>20} {v:>5.0f} {inc:>5.0f} {gain:>8.2f}")
    print(json.dumps({"advice": advice}))
