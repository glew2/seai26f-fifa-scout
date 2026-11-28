"""Step 2: Guess a player's overall rating (OVR+) from his stats.

Approach:
  1. Load fifa1000.csv (training) and guess_reports.csv (OVR+ is "?").
  2. Split players into goalkeepers and outfield players. A goalkeeper's
     face stats (PAC..PHY) equal his GK stats (Diving, Handling, ...), so
     that match is used to detect keepers.
  3. Build features: every stat column, plus a few non-linear extras.
     OVR is roughly "the best position rating", so the top face stats help.
  4. Fit a ridge regression (standardized features, least squares with a
     small penalty) for each group. The penalty is chosen by 5-fold
     cross-validation. Plain Python only.
  5. Report the cross-validated error, then guess OVR+ for each new player.
"""
import csv
import json
import os
import random
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")
TARGET = "OVR+"
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
LAMBDAS = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
FOLDS = 5
MIN_GROUP = 30


def to_num(v):
    if v is None:
        return None
    v = v.strip()
    if v in ("", "?"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in reader.fieldnames if c is not None]
        rows = []
        for r in reader:
            rows.append({k.strip(): to_num(v) for k, v in r.items() if k is not None})
    return cols, rows


def is_gk(r):
    pairs = list(zip(FACE[:5], GKS))
    hits = 0
    for a, b in pairs:
        x, y = r.get(a), r.get(b)
        if x is not None and y is not None and abs(x - y) < 0.5:
            hits += 1
    return hits >= 4


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        p = M[col][col]
        if abs(p) < 1e-12:
            continue
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col] / p
                rowc = M[col]
                rowr = M[r]
                for c in range(col, n + 1):
                    rowr[c] -= f * rowc[c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


class Ridge:
    def __init__(self, lam):
        self.lam = lam

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.mu = [statistics.fmean(X[i][j] for i in range(n)) for j in range(d)]
        self.sd = []
        for j in range(d):
            s = statistics.pstdev([X[i][j] for i in range(n)])
            self.sd.append(s if s > 1e-9 else 1.0)
        Z = [[(row[j] - self.mu[j]) / self.sd[j] for j in range(d)] for row in X]
        self.ym = statistics.fmean(y)
        yc = [v - self.ym for v in y]
        A = [[0.0] * d for _ in range(d)]
        b = [0.0] * d
        for zi, yi in zip(Z, yc):
            for j in range(d):
                zj = zi[j]
                if zj == 0.0:
                    continue
                b[j] += zj * yi
                Aj = A[j]
                for k in range(j, d):
                    Aj[k] += zj * zi[k]
        for j in range(d):
            for k in range(j):
                A[j][k] = A[k][j]
            A[j][j] += self.lam
        self.w = solve(A, b)
        return self

    def predict(self, X):
        out = []
        for row in X:
            s = self.ym
            for j, w in enumerate(self.w):
                s += w * (row[j] - self.mu[j]) / self.sd[j]
            out.append(s)
        return out


def features(r, cols, means):
    vals = []
    for c in cols:
        v = r.get(c)
        vals.append(means[c] if v is None else v)
    get = dict(zip(cols, vals))
    face = sorted((get.get(c, 0.0) for c in FACE), reverse=True)
    extra = [
        face[0],
        (face[0] + face[1]) / 2,
        (face[0] + face[1] + face[2]) / 3,
        face[0] ** 2 / 100.0,
        get.get("Age-", 25.0) ** 2 / 100.0,
        get.get("Reactions", 50.0) * get.get("Composure", 50.0) / 100.0,
    ]
    return vals + extra


def cv_predict(X, y, lam, seed=0):
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    preds = [0.0] * len(X)
    for f in range(FOLDS):
        test = idx[f::FOLDS]
        ts = set(test)
        train = [i for i in idx if i not in ts]
        m = Ridge(lam).fit([X[i] for i in train], [y[i] for i in train])
        p = m.predict([X[i] for i in test])
        for i, v in zip(test, p):
            preds[i] = v
    return preds


def mae(a, b):
    return statistics.fmean(abs(x - y) for x, y in zip(a, b))


def fit_group(name, X, y):
    best = None
    for lam in LAMBDAS:
        p = cv_predict(X, y, lam)
        e = mae(p, y)
        if best is None or e < best[0]:
            best = (e, lam, p)
    e, lam, p = best
    rmse = statistics.fmean((a - b) ** 2 for a, b in zip(p, y)) ** 0.5
    print(f"  {name:<9} n={len(y):>4}  best lambda={lam:<6}  CV MAE={e:.2f}  CV RMSE={rmse:.2f}")
    return Ridge(lam).fit(X, y), p


def main():
    cols, train = load(DATA)
    gcols, guess = load(GUESS)
    feat_cols = [c for c in cols if c != TARGET]
    train = [r for r in train if r.get(TARGET) is not None]

    means = {}
    for c in feat_cols:
        vs = [r[c] for r in train if r.get(c) is not None]
        means[c] = statistics.fmean(vs) if vs else 0.0

    print(f"Loaded {len(train)} training players from {DATA}")
    print(f"Loaded {len(guess)} players to guess from {GUESS}")

    tr_gk = [is_gk(r) for r in train]
    gs_gk = [is_gk(r) for r in guess]
    n_gk = sum(tr_gk)
    split = n_gk >= MIN_GROUP and len(train) - n_gk >= MIN_GROUP
    print(f"Goalkeepers detected: {n_gk} in training, {sum(gs_gk)} to guess")

    def fx(r, gk):
        v = features(r, feat_cols, means)
        if not split:
            v.append(1.0 if gk else 0.0)
        return v

    Xtr = [fx(r, g) for r, g in zip(train, tr_gk)]
    ytr = [r[TARGET] for r in train]
    Xgs = [fx(r, g) for r, g in zip(guess, gs_gk)]

    print("\nCross-validated accuracy (5 folds):")
    guesses = [0.0] * len(guess)
    if split:
        groups = [("keepers", True), ("outfield", False)]
        all_cv = [0.0] * len(train)
        for name, flag in groups:
            ti = [i for i, g in enumerate(tr_gk) if g == flag]
            model, p = fit_group(name, [Xtr[i] for i in ti], [ytr[i] for i in ti])
            for i, v in zip(ti, p):
                all_cv[i] = v
            gi = [i for i, g in enumerate(gs_gk) if g == flag]
            if gi:
                for i, v in zip(gi, model.predict([Xgs[i] for i in gi])):
                    guesses[i] = v
        print(f"  overall   CV MAE={mae(all_cv, ytr):.2f}")
    else:
        model, _ = fit_group("all", Xtr, ytr)
        guesses = model.predict(Xgs)

    lo, hi = min(ytr) - 5, max(ytr) + 5
    guesses = [round(min(max(g, lo), hi), 1) for g in guesses]

    print("\nGuessed overall ratings (first 20 rows):")
    print(f"{'row':>4} {'GK':>3} {'age':>4} {'guess':>6}  " + " ".join(f"{c:>4}" for c in FACE))
    for i in range(min(20, len(guess))):
        r = guess[i]
        age = r.get("Age-")
        print(f"{i:>4} {'Y' if gs_gk[i] else '':>3} {int(age) if age is not None else '?':>4}"
              f" {guesses[i]:>6.1f}  "
              + " ".join(f"{int(r[c]) if r.get(c) is not None else '?':>4}" for c in FACE))
    if guesses:
        print(f"\nGuesses: n={len(guesses)}, mean={statistics.fmean(guesses):.1f}, "
              f"min={min(guesses):.1f}, max={max(guesses):.1f}")

    print(json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
