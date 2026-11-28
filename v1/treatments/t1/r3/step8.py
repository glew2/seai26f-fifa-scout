"""Step 8: Which one stat should each youngster work on to raise his rating most?

Approach:
  1. Load fifa1000.csv. Row numbers count data rows from 0.
  2. Overall rating (OVR+) is built from a player's detailed attributes, with
     weights that depend on his position. A striker's rating leans on
     Finishing, while a centre-back's leans on tackling. So one global
     formula would give the wrong advice. Instead, each youngster gets a
     LOCAL model:
       - Keepers and outfield players are kept apart. Keepers are detected
         as in earlier steps: their face stats equal their GK stats.
         For outfield players, the GK columns are ignored.
       - Take the K most similar players in the same group. Similarity is
         the distance between standardized detailed attributes, so the
         neighbours tend to play the same role.
       - Fit a ridge regression of OVR on the detailed attributes within
         that neighbourhood. Age, weak foot and skill moves are included
         as controls only.
  3. Candidate stats are the trainable detailed attributes (Finishing,
     Reactions, ...). The face stats (PAC..PHY) are left out because they
     are only summaries of the detailed ones. Age, weak foot and skill moves
     are also left out.
  4. Gain from a stat = local weight (OVR points per attribute point) x a
     realistic training step of STEP points. The step is capped at the room
     left below 99. The stat with the largest gain is the advice.
  5. A bootstrap of each local fit shows how often the same stat wins.
     A leave-one-out check compares the local model's accuracy with a
     single global model.
"""
import csv
import json
import os
import random
import statistics

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
FACE6 = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
FACE5 = FACE6[:5]
GKS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
STARS = ["Weak foot", "Skill moves"]
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
K = 150
STEP = 5.0
CAP = 99.0
LAMBDAS = [0.3, 1.0, 3.0, 10.0, 30.0]
FOLDS = 5
BOOT = 30
CHECK_N = 120
SEED = 0


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in reader.fieldnames if c is not None]
        rows = []
        for r in reader:
            row = {}
            for k, v in r.items():
                if k is None or v is None:
                    continue
                try:
                    row[k.strip()] = float(v.strip())
                except ValueError:
                    pass
            rows.append(row)
    return cols, rows


def is_gk(r):
    hits = 0
    for a, b in zip(FACE5, GKS):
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
        rowc = M[col]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col] / p
                rowr = M[r]
                for c in range(col, n + 1):
                    rowr[c] -= f * rowc[c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def ridge(X, y, lam):
    """Fit ridge on raw X (standardized inside).
    Returns (intercept, raw weights per original unit)."""
    n, d = len(X), len(X[0])
    mu = [sum(r[j] for r in X) / n for j in range(d)]
    sd = []
    for j in range(d):
        s = (sum((r[j] - mu[j]) ** 2 for r in X) / n) ** 0.5
        sd.append(s if s > 1e-9 else 1.0)
    ym = sum(y) / n
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for r, yi in zip(X, y):
        z = [(r[j] - mu[j]) / sd[j] for j in range(d)]
        yc = yi - ym
        for j in range(d):
            zj = z[j]
            if zj == 0.0:
                continue
            b[j] += zj * yc
            Aj = A[j]
            for k in range(j, d):
                Aj[k] += zj * z[k]
    for j in range(d):
        for k in range(j):
            A[j][k] = A[k][j]
        A[j][j] += lam
    w = solve(A, b)
    wr = [w[j] / sd[j] for j in range(d)]
    a0 = ym - sum(wr[j] * mu[j] for j in range(d))
    return a0, wr


def predict(a0, w, x):
    return a0 + sum(wj * xj for wj, xj in zip(w, x))


def cv_mae(X, y, lam):
    idx = list(range(len(X)))
    random.Random(SEED).shuffle(idx)
    errs = []
    for f in range(FOLDS):
        test = idx[f::FOLDS]
        ts = set(test)
        tr = [i for i in idx if i not in ts]
        a0, w = ridge([X[i] for i in tr], [y[i] for i in tr], lam)
        errs.extend(abs(predict(a0, w, X[i]) - y[i]) for i in test)
    return statistics.fmean(errs)


class Group:
    def __init__(self, name, members, rows, cands, controls):
        self.name = name
        self.members = members
        self.cands = cands
        self.feats = cands + controls
        self.X = {i: [rows[i][c] for c in self.feats] for i in members}
        self.y = {i: rows[i][TARGET] for i in members}
        nc = len(cands)
        self.mu = [statistics.fmean(self.X[i][j] for i in members) for j in range(nc)]
        self.sd = [statistics.pstdev([self.X[i][j] for i in members]) or 1.0
                   for j in range(nc)]
        Xs = [self.X[i] for i in members]
        ys = [self.y[i] for i in members]
        best = None
        for lam in LAMBDAS:
            e = cv_mae(Xs, ys, lam)
            if best is None or e < best[0]:
                best = (e, lam)
        self.global_mae, self.lam = best
        self.k = min(K, len(members))

    def neighbours(self, i, exclude_self=False):
        xi = self.X[i]
        nc = len(self.cands)
        dist = []
        for j in self.members:
            if exclude_self and j == i:
                continue
            xj = self.X[j]
            d = sum(((xi[t] - xj[t]) / self.sd[t]) ** 2 for t in range(nc))
            dist.append((d, j))
        dist.sort()
        return [j for _, j in dist[:self.k]]

    def local_fit(self, nb):
        return ridge([self.X[j] for j in nb], [self.y[j] for j in nb], self.lam)

    def gains(self, i, w):
        out = []
        for t, c in enumerate(self.cands):
            step = max(0.0, min(STEP, CAP - self.X[i][t]))
            out.append((w[t] * step, c, self.X[i][t], w[t]))
        return out


def best_stat(gains):
    return max(gains, key=lambda g: (g[0], -len(g[1])))


def main():
    cols, rows = load(DATA)
    n = len(rows)
    print(f"Loaded {n} players from {DATA}")

    detailed = [c for c in cols if c not in [TARGET, AGE] + FACE6 + STARS + GKS]
    controls = [c for c in [AGE] + STARS if c in cols]
    gk_cands = detailed + [c for c in GKS if c in cols]
    need_out = [TARGET] + detailed + controls
    need_gk = [TARGET] + gk_cands + controls

    gk_flag = [is_gk(r) for r in rows]
    gk_members = [i for i in range(n) if gk_flag[i]
                  and all(rows[i].get(c) is not None for c in need_gk)]
    out_members = [i for i in range(n) if not gk_flag[i]
                   and all(rows[i].get(c) is not None for c in need_out)]
    print(f"Goalkeepers: {len(gk_members)}; outfield players: {len(out_members)}")

    groups = {}
    groups["outfield"] = Group("outfield", out_members, rows, detailed, controls)
    if len(gk_members) >= 30:
        groups["keeper"] = Group("keeper", gk_members, rows, gk_cands, controls)
    else:
        # Too few keepers: one model on everyone, with GK stats as candidates.
        allm = [i for i in range(n) if all(rows[i].get(c) is not None for c in need_gk)]
        groups["outfield"] = Group("all", allm, rows, gk_cands, controls)
        groups["keeper"] = groups["outfield"]

    # Accuracy check: local model (leave-one-out) vs global model CV.
    print("\nModel accuracy (mean absolute error in OVR points):")
    rng = random.Random(SEED)
    for key, g in groups.items():
        sample = g.members[:] if len(g.members) <= CHECK_N else rng.sample(g.members, CHECK_N)
        errs = []
        for i in sample:
            a0, w = g.local_fit(g.neighbours(i, exclude_self=True))
            errs.append(abs(predict(a0, w, g.X[i]) - g.y[i]))
        print(f"  {g.name:<9} global ridge CV MAE={g.global_mae:.2f}  "
              f"local ridge (K={g.k}) leave-one-out MAE={statistics.fmean(errs):.2f}  "
              f"lambda={g.lam}")
        if key == "keeper" and g is groups["outfield"]:
            break

    advice = {}
    print(f"\nAdvice: the stat whose +{STEP:.0f} point gain (capped at {CAP:.0f}) "
          f"raises predicted OVR the most")
    for i in YOUNGSTERS:
        if i >= n:
            print(f"\nRow {i}: not in the data")
            continue
        r = rows[i]
        g = groups["keeper"] if gk_flag[i] else groups["outfield"]
        if i not in g.X:
            print(f"\nRow {i}: missing values, skipped")
            continue
        nb = g.neighbours(i)
        a0, w = g.local_fit(nb)
        gains = g.gains(i, w)
        top = sorted(gains, key=lambda t: -t[0])[:3]
        choice = best_stat(gains)[1]
        advice[str(i)] = choice

        brng = random.Random(SEED + i)
        wins = 0
        for _ in range(BOOT):
            s = [nb[brng.randrange(len(nb))] for _ in nb]
            b0, bw = g.local_fit(s)
            if best_stat(g.gains(i, bw))[1] == choice:
                wins += 1

        pred = predict(a0, w, g.X[i])
        age = r.get(AGE)
        print(f"\nRow {i}: age {int(age) if age is not None else '?'}, "
              f"OVR {int(r[TARGET])} (model {pred:.1f}), "
              f"{'goalkeeper' if gk_flag[i] else 'outfield'}; "
              + " ".join(f"{c} {int(r.get(c, 0))}" for c in FACE6))
        print(f"  {'stat':<20} {'now':>5} {'pts/pt':>7} {'+OVR':>6}")
        for gain, c, now, wt in top:
            print(f"  {c:<20} {now:>5.0f} {wt:>+7.3f} {gain:>+6.2f}")
        print(f"  -> work on {choice} (wins in {wins}/{BOOT} bootstrap refits)")

    print("\n'pts/pt' = OVR points per attribute point among similar players;"
          f" '+OVR' = expected rise from +{STEP:.0f} in that stat.")
    print("Note: this is from a rating model fitted to similar players, not a guarantee.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
