"""Step 5: why are the low-rated players low-rated? Blame stats by their pull on predicted OVR+ (labels <= 50)."""
import json
from oracle import label, spent
from step1 import BUDGET, load, ridge
from step2 import cv_error

LOW_FRAC = 0.20  # "low-rated" = bottom 20% of the pool by predicted OVR+

if __name__ == "__main__":
    head, feats, X = load()
    n, p = len(X), len(feats)
    # same spread-over-proxy labelling as step 2
    order = sorted(range(n), key=lambda i: sum(X[i]) / len(X[i]))
    rows = sorted({order[int(q * (n - 1) / (BUDGET - 1))] for q in range(BUDGET)})
    y = [label(i)["OVR+"] for i in rows]
    Xl = [X[i] for i in rows]
    errs = {lam: cv_error(Xl, y, lam) for lam in (0.3, 1.0, 3.0, 10.0, 30.0)}
    lam = min(errs, key=errs.get)
    f = ridge(Xl, y, lam)

    # recover ridge weights from the predictor: w_j = f(e_j) - f(0)
    b = f([0.0] * p)
    w = [f([1.0 if k == j else 0.0 for k in range(p)]) - b for j in range(p)]

    # low-rated group: bottom LOW_FRAC by predicted OVR (labelled rows use true OVR)
    truth = dict(zip(rows, y))
    ovr = [truth.get(i, f(X[i])) for i in range(n)]
    low = sorted(range(n), key=lambda i: ovr[i])[:max(1, int(LOW_FRAC * n))]

    # each stat's average pull on OVR for low players vs. an average player
    pull = [sum(w[j] * X[i][j] for i in low) / len(low) for j in range(p)]
    blame = sorted(range(p), key=lambda j: pull[j])

    print(f"Labelled {spent()} players. Ridge lambda = {lam} (CV RMSE {errs[lam]:.2f}).")
    print(f"Low-rated group: {len(low)} players, mean OVR {sum(ovr[i] for i in low) / len(low):.1f} "
          f"vs pool {sum(ovr) / n:.1f}")
    print(f"{'stat':>20} {'weight':>7} {'low z':>6} {'OVR pull':>8}")
    for j in blame[:10]:
        mz = sum(X[i][j] for i in low) / len(low)
        print(f"{feats[j]:>20} {w[j]:>7.2f} {mz:>6.2f} {pull[j]:>8.2f}")
    top = [feats[j] for j in blame[:3]]
    print("Low-rated players are held back most by:", ", ".join(top))
    print(json.dumps({"stats": top}))
