"""Step 1: find unusually good young players (high OVR+, low Age-) with <= 50 labels."""
import csv, json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from oracle import label, spent

PATH = "../../../data/scout1000.csv"
BUDGET, N_INIT, BATCH, SEED = 50, 15, 5, 1


def load(path=PATH):
    """Return header, free-column names, and the free-feature matrix (goal columns dropped)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head, data = rows[0], rows[1:]
    free = [j for j, h in enumerate(head) if not h.endswith(("+", "-"))]
    X = np.array([[float(r[j]) for j in free] for r in data])
    return head, [head[j] for j in free], X


def d2h(ovr, age, lo, hi):
    """Distance to heaven: 0 = best (max OVR, min age). Lower is better."""
    o = (np.asarray(ovr) - lo[0]) / (hi[0] - lo[0] + 1e-9)
    a = (np.asarray(age) - lo[1]) / (hi[1] - lo[1] + 1e-9)
    return np.sqrt(((1 - o) ** 2 + a ** 2) / 2)


def scout_young_stars(X, budget=BUDGET, n_init=N_INIT, batch=BATCH, k=1.0, seed=SEED):
    """Active learning: diverse seed labels, then optimistic picks from forest models."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    km = KMeans(n_clusters=n_init, n_init=10, random_state=seed).fit(Z)
    seeds = {int(np.argmin(((Z - c) ** 2).sum(1))) for c in km.cluster_centers_}
    lab = {i: label(i) for i in seeds}
    while spent() < budget:
        idx = np.array(sorted(lab))
        Y = np.array([[lab[i]["OVR+"], lab[i]["Age-"]] for i in idx])
        lo, hi = Y.min(0), Y.max(0)
        rest = np.array([i for i in range(len(X)) if i not in lab])
        preds = []
        for g in range(2):
            rf = RandomForestRegressor(200, random_state=seed, min_samples_leaf=2)
            rf.fit(Z[idx], Y[:, g])
            t = np.stack([e.predict(Z[rest]) for e in rf.estimators_])
            preds.append((t.mean(0), t.std(0)))
        (mo, so), (ma, sa) = preds
        acq = d2h(mo + k * so, ma - k * sa, lo, hi)  # optimistic guess
        for i in rest[np.argsort(acq)][: min(batch, budget - spent())]:
            lab[int(i)] = label(int(i))
    idx = np.array(sorted(lab))
    Y = np.array([[lab[i]["OVR+"], lab[i]["Age-"]] for i in idx])
    score = d2h(Y[:, 0], Y[:, 1], Y.min(0), Y.max(0))
    order = np.argsort(score)
    return [(int(idx[j]), Y[j, 0], Y[j, 1], score[j]) for j in order]


if __name__ == "__main__":
    _, names, X = load()
    print(f"Loaded {len(X)} players with {len(names)} free columns.")
    ranked = scout_young_stars(X)
    print(f"Labels bought: {spent()}")
    print("Top young talents (row, OVR, Age, distance-to-heaven):")
    for r, o, a, s in ranked[:10]:
        print(f"  row {r:4d}  OVR {o:5.1f}  Age {a:4.1f}  d2h {s:.3f}")
    print(json.dumps({"picks": [r for r, *_ in ranked[:10]]}))
