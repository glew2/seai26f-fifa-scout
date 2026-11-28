"""Step 5: why are the low-rated players low-rated?

The scout wants to know which stats hold the weakest players back the most.

How it works:
  1. "Low-rated" means the bottom quarter of players by overall rating
     (OVR+). The rest of the players are the comparison group.
  2. Every column except OVR+ is standardized with the mean and sd of all
     1,000 players.
  3. A linear ridge model predicts OVR+ from all the standardized stats.
     The penalty (lambda) is chosen by 5-fold cross-validation with mean
     absolute error (MAE). Ridge spreads credit across stats that move
     together, such as PAC with Acceleration and Sprint Speed.
  4. The rating gap between the two groups is split stat by stat:
         contribution_j = weight_j * (mean_low_j - mean_rest_j)
     The contributions add up to the predicted OVR gap. Blame is minus the
     contribution, in OVR points. A stat gets more blame when it matters
     for OVR and the low-rated players are clearly weaker in it.
  5. Stability check: the analysis is repeated on 20 random 80% subsamples
     with a fixed seed. The script counts how often each stat lands in the
     top 3.
  6. For context, the script also prints the raw gap in each stat's average
     and its correlation with OVR+.
"""
import csv
import json
import os
import random

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
LOW_QUANTILE = 0.25
LAMBDAS = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
FOLDS = 5
N_SUB = 20
SUB_FRAC = 0.8
SEED = 2024
TOP_K = 3


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or all(not c.strip() for c in r):
                continue
            r = r + [""] * (len(header) - len(r))
            rows.append({h: to_float(r[j]) for j, h in enumerate(header)})
    return header, rows


def solve(a, b):
    """Solve a linear system with Gaussian elimination and partial pivoting."""
    n = len(b)
    m = [a[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            m[c][c] = 1e-12
        rowc = m[c]
        piv = rowc[c]
        for r in range(c + 1, n):
            f = m[r][c] / piv
            if f:
                rowr = m[r]
                for k in range(c, n + 1):
                    rowr[k] -= f * rowc[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / m[i][i]
    return x


def gram(X, y, idx):
    p = len(X[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for i in idx:
        x = X[i]
        yi = y[i]
        for a in range(p):
            xa = x[a]
            if xa == 0.0:
                continue
            b[a] += xa * yi
            Aa = A[a]
            for c in range(a, p):
                Aa[c] += xa * x[c]
    for a in range(p):
        for c in range(a):
            A[a][c] = A[c][a]
    return A, b


def ridge(A, b, lam):
    M = [row[:] for row in A]
    for j in range(1, len(b)):  # do not penalize the intercept
        M[j][j] += lam
    return solve(M, b)


def predict(w, x):
    return sum(wi * xi for wi, xi in zip(w, x))


def choose_lambda(X, y):
    n = len(y)
    p = len(X[0])
    folds = [[i for i in range(n) if i % FOLDS == f] for f in range(FOLDS)]
    pieces = [gram(X, y, idx) for idx in folds]
    totA = [[sum(pc[0][a][c] for pc in pieces) for c in range(p)]
            for a in range(p)]
    totb = [sum(pc[1][a] for pc in pieces) for a in range(p)]
    res = {}
    for lam in LAMBDAS:
        err = 0.0
        for f, idx in enumerate(folds):
            A = [[totA[a][c] - pieces[f][0][a][c] for c in range(p)]
                 for a in range(p)]
            b = [totb[a] - pieces[f][1][a] for a in range(p)]
            w = ridge(A, b, lam)
            err += sum(abs(predict(w, X[i]) - y[i]) for i in idx)
        res[lam] = err / n
    best = min(res, key=lambda l: (res[l], l))
    return best, res


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return 0.0
    return sxy / (sxx * syy) ** 0.5


def blame_for(X, y, idx, lam, feats):
    """Fit ridge on idx; split the low-vs-rest OVR gap into per-stat blame."""
    ys = sorted(y[i] for i in idx)
    cut = ys[max(int(len(ys) * LOW_QUANTILE) - 1, 0)]
    low = [i for i in idx if y[i] <= cut]
    rest = [i for i in idx if y[i] > cut]
    A, b = gram(X, y, idx)
    w = ridge(A, b, lam)
    blame = {}
    for j, c in enumerate(feats, start=1):
        ml = sum(X[i][j] for i in low) / len(low)
        mr = sum(X[i][j] for i in rest) / len(rest)
        blame[c] = -w[j] * (ml - mr)
    return blame, w, cut, low, rest


def main():
    header, rows = load(DATA_PATH)
    rows = [r for r in rows if r.get(TARGET) is not None]
    feats = [c for c in header if c != TARGET]
    y = [r[TARGET] for r in rows]
    n = len(rows)

    mean, sd = {}, {}
    for c in feats:
        vals = [r[c] for r in rows if r.get(c) is not None]
        mu = sum(vals) / len(vals) if vals else 0.0
        var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1)
        mean[c], sd[c] = mu, (var ** 0.5) or 1.0
    raw = {c: [r[c] if r.get(c) is not None else mean[c] for r in rows]
           for c in feats}
    X = [[1.0] + [(raw[c][i] - mean[c]) / sd[c] for c in feats]
         for i in range(n)]

    lam, cv = choose_lambda(X, y)
    print(f"Loaded {n} players from {DATA_PATH}")
    print(f"{FOLDS}-fold CV MAE of linear ridge by lambda: " +
          ", ".join(f"{l:g}:{m:.3f}" for l, m in cv.items()))
    print(f"Chosen lambda={lam:g}\n")

    all_idx = list(range(n))
    blame, w, cut, low, rest = blame_for(X, y, all_idx, lam, feats)
    ovr_gap = (sum(y[i] for i in low) / len(low)
               - sum(y[i] for i in rest) / len(rest))
    print(f"Low-rated = bottom {LOW_QUANTILE:.0%} (OVR <= {cut:.0f}): "
          f"{len(low)} players; rest: {len(rest)} players")
    print(f"Actual OVR gap (low minus rest): {ovr_gap:+.2f}; "
          f"explained by model: {-sum(blame.values()):+.2f}\n")

    ranked = sorted(feats, key=lambda c: (-blame[c], c))

    # Stability over random subsamples.
    rng = random.Random(SEED)
    top_counts = {c: 0 for c in feats}
    m = int(n * SUB_FRAC)
    for _ in range(N_SUB):
        idx = sorted(rng.sample(all_idx, m))
        bl, _, _, _, _ = blame_for(X, y, idx, lam, feats)
        for c in sorted(feats, key=lambda c: (-bl[c], c))[:TOP_K]:
            top_counts[c] += 1

    print("Stats most to blame (OVR points lost vs the rest):")
    print(f"{'rank':>4} {'stat':<20} {'blame':>7} {'weight':>7} "
          f"{'low avg':>8} {'rest avg':>9} {'corr':>6} {'top3':>6}")
    for k, c in enumerate(ranked[:12], 1):
        lo_avg = sum(raw[c][i] for i in low) / len(low)
        re_avg = sum(raw[c][i] for i in rest) / len(rest)
        print(f"{k:>4} {c:<20} {blame[c]:>7.2f} {w[feats.index(c) + 1]:>7.2f} "
              f"{lo_avg:>8.1f} {re_avg:>9.1f} {pearson(raw[c], y):>6.2f} "
              f"{top_counts[c]:>3}/{N_SUB}")

    top = ranked[:TOP_K]
    print(f"\nAnswer: low-rated players are held back most by "
          f"{', '.join(top)}.")
    print("(blame = ridge weight x how far below the rest the low group sits; "
          "an association, not proof of cause.)")
    print(json.dumps({"stats": top}))


if __name__ == "__main__":
    main()
