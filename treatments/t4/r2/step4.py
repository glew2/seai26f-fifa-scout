"""Step 4: flag stream reports worth a closer look, deciding on each one as it arrives (<= 50 labels)."""
import csv, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from oracle import label, spent
from step1 import load, d2h, BUDGET, SEED
from step2 import pick_diverse

STREAM_PATH = "../../../data/stream_reports.csv"
TOP = 0.10  # flag players predicted to be in the best 10% of the labelable pool


def stream(path=STREAM_PATH):
    """Yield (row, free-feature vector) one report at a time, in file order."""
    with open(path, newline="") as f:
        rd = csv.reader(f)
        head = next(rd)
        free = [j for j, h in enumerate(head) if not h.endswith(("+", "-"))]
        for r, row in enumerate(rd):
            yield r, np.array([float(row[j]) for j in free])


def fit_goals(Z, idx, Y, seed=SEED):
    """Ridge + forest per goal (as in step 2); return a predictor of (OVR+, Age-)."""
    models = [(RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z[idx], Y[:, g]),
               RandomForestRegressor(300, random_state=seed).fit(Z[idx], Y[:, g])) for g in range(2)]
    return lambda Zq: [(r.predict(Zq) + f.predict(Zq)) / 2 for r, f in models]


if __name__ == "__main__":
    _, names, X = load()
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    idx = pick_diverse(Z, BUDGET)
    Y = np.array([[label(i)["OVR+"], label(i)["Age-"]] for i in idx])
    print(f"Loaded {len(X)} players; labels bought: {spent()}")
    predict = fit_goals(Z, idx, Y)
    lo, hi = Y.min(0), Y.max(0)
    thr = np.quantile(d2h(*predict(Z), lo, hi), TOP)
    print(f"Flag rule: predicted distance-to-heaven <= {thr:.3f} (best {TOP:.0%} of pool)")

    flagged = []
    for r, x in stream():
        o, a = predict(((x - mu) / sd)[None])
        s = float(d2h(o, a, lo, hi)[0])
        if s <= thr:
            flagged.append(r)
            print(f"  report {r:3d}: FLAG  OVR~{o[0]:5.1f}  Age~{a[0]:4.1f}  d2h {s:.3f}")
    print(f"Flagged {len(flagged)} reports for a closer look.")
    print(json.dumps({"flagged": flagged}))
