"""Step 1: find unusually good young players (high OVR+, low Age-), labelling at most 50."""
import csv, json, os
from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
GOALS = ("OVR+", "Age-")


def load(path=DATA):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    feats = [c for c in head if c not in GOALS]
    idx = [head.index(c) for c in feats]
    X = []
    for r in body:
        v = []
        for j in idx:
            try:
                v.append(float(r[j]))
            except ValueError:
                v.append(None)
        X.append(v)
    # standardize, fill missing with column mean (=0 after scaling)
    p = len(feats)
    for j in range(p):
        col = [x[j] for x in X if x[j] is not None]
        m = sum(col) / len(col)
        s = (sum((c - m) ** 2 for c in col) / len(col)) ** 0.5 or 1.0
        for x in X:
            x[j] = 0.0 if x[j] is None else (x[j] - m) / s
    return head, feats, X


def ridge(X, y, lam=3.0):
    """Fit y ~ b + Xw by ridge regression; returns a predictor function."""
    n, p = len(X), len(X[0])
    my = sum(y) / n
    A = [[sum(X[k][i] * X[k][j] for k in range(n)) + (lam if i == j else 0.0)
          for j in range(p)] for i in range(p)]
    b = [sum(X[k][i] * (y[k] - my) for k in range(n)) for i in range(p)]
    for c in range(p):  # Gaussian elimination with partial pivoting
        piv = max(range(c, p), key=lambda r: abs(A[r][c]))
        A[c], A[piv], b[c], b[piv] = A[piv], A[c], b[piv], b[c]
        for r in range(c + 1, p):
            f = A[r][c] / A[c][c]
            if f:
                for k in range(c, p):
                    A[r][k] -= f * A[c][k]
                b[r] -= f * b[c]
    w = [0.0] * p
    for c in range(p - 1, -1, -1):
        w[c] = (b[c] - sum(A[c][k] * w[k] for k in range(c + 1, p))) / A[c][c]
    return lambda x: my + sum(wi * xi for wi, xi in zip(w, x))


def zstats(v):
    m = sum(v) / len(v)
    s = (sum((a - m) ** 2 for a in v) / len(v)) ** 0.5 or 1.0
    return m, s


def young_talent_score(ovr, age, ovr_ms, age_ms):
    """Higher = better and younger (standardized OVR minus standardized age)."""
    return (ovr - ovr_ms[0]) / ovr_ms[1] - (age - age_ms[0]) / age_ms[1]


def find_young_talent(X, budget=BUDGET, seed_n=20, batch=5, k=10):
    labels = {}

    def buy(i):
        try:
            labels[i] = label(i)
        except BudgetSpent:
            pass

    n = len(X)
    # free proxy for quality: best of outfield-ish average and overall average
    proxy = [sum(x) / len(x) for x in X]
    order = sorted(range(n), key=lambda i: proxy[i])
    # phase 1: stratified seed across the proxy range, skewed to the top
    for q in range(seed_n):
        frac = 0.3 + 0.7 * q / (seed_n - 1)
        buy(order[min(n - 1, int(frac * (n - 1)))])
    # phase 2: model-guided acquisition
    while len(labels) < budget:
        L = list(labels)
        fo = ridge([X[i] for i in L], [labels[i]["OVR+"] for i in L])
        fa = ridge([X[i] for i in L], [labels[i]["Age-"] for i in L])
        po = [fo(x) for x in X]
        pa = [fa(x) for x in X]
        oms, ams = zstats(po), zstats(pa)
        cand = sorted((i for i in range(n) if i not in labels),
                      key=lambda i: -young_talent_score(po[i], pa[i], oms, ams))
        before = len(labels)
        for i in cand[:min(batch, budget - len(labels))]:
            buy(i)
        if len(labels) == before:
            break
    L = list(labels)
    oms = zstats([labels[i]["OVR+"] for i in L])
    ams = zstats([labels[i]["Age-"] for i in L])
    ranked = sorted(L, key=lambda i: -young_talent_score(
        labels[i]["OVR+"], labels[i]["Age-"], oms, ams))
    return ranked[:k], labels


if __name__ == "__main__":
    head, feats, X = load()
    picks, labels = find_young_talent(X)
    print(f"Labelled {spent()} players. Top young talents:")
    print(f"{'rank':>4} {'row':>5} {'OVR':>6} {'Age':>5}")
    for r, i in enumerate(picks, 1):
        print(f"{r:>4} {i:>5} {labels[i]['OVR+']:>6.1f} {labels[i]['Age-']:>5.1f}")
    print(json.dumps({"picks": picks}))
