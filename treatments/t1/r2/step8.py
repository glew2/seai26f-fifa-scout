"""step8.py - "Which one stat should this youngster work on to raise his rating the most?"

The youngsters are scout1000.csv rows 8, 263, 311, 398, 433, 443, 466, 477, 501, 899.

Approach (at most 50 labels):
1. Choose whom to label, using the free columns only:
   - the 10 youngsters themselves, so the model is anchored at their profiles,
   - their 2 nearest neighbours each in standardised feature space (up to 20),
     which helps the model learn the local slope around each youngster,
   - the rest by farthest-first traversal, so the model also covers the whole
     space of profiles.
2. Fit a kernel ridge model of OVR+ on the standardised free columns. The kernel
   (linear, RBF, or linear + RBF) and the penalty are chosen by leave-one-out error.
3. Learn how the face stats (PAC, SHO, PAS, DRI, DEF, PHY) depend on the trainable
   detailed attributes. This uses linear fits over all 1,000 players and needs no
   labels. Goalkeepers and outfield players are fitted separately. This way,
   training e.g. Sprint Speed also moves PAC by the right amount.
4. For each youngster and each trainable attribute (0-99 scale), simulate training
   it by +STEP points, capped at 99. The linked face stats move with it. The gain
   is the model's predicted OVR after training minus the predicted OVR before.
   The attribute with the largest gain is the advice.
"""
import csv
import json
import math
import os
import sys

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
NEIGH_K = 2
STEP = 5.0
FACE = ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY")
NON_TRAINABLE = ("Weak foot", "Skill moves")


def to_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load():
    with open(DATA, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = [row for row in r if row]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    feats = [h for h in header if h not in goals]
    idx = {h: i for i, h in enumerate(header)}
    X = [[to_float(row[idx[h]]) if idx[h] < len(row) else None for h in feats]
         for row in rows]
    for j in range(len(feats)):
        vals = [x[j] for x in X if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        for x in X:
            if x[j] is None:
                x[j] = m
    return feats, X


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def sqdist(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


def invert(A):
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            piv = 1e-12
        inv = 1.0 / piv
        M[c] = [v * inv for v in M[c]]
        for r in range(n):
            if r != c:
                f = M[r][c]
                if f:
                    Mr, Mc = M[r], M[c]
                    for k in range(2 * n):
                        Mr[k] -= f * Mc[k]
    return [row[n:] for row in M]


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / piv
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def fit_best(Zt, y):
    n, d = len(Zt), len(Zt[0])
    ym = sum(y) / n
    yc = [t - ym for t in y]
    lin = [[dot(Zt[i], Zt[j]) + 1.0 for j in range(n)] for i in range(n)]
    sq = [[sqdist(Zt[i], Zt[j]) for j in range(n)] for i in range(n)]
    configs = [("lin", None)]
    for g in (0.1 / d, 0.3 / d, 1.0 / d, 3.0 / d):
        configs += [("rbf", g), ("mix", g)]
    best = None
    for kind, g in configs:
        if kind == "lin":
            K0 = lin
        elif kind == "rbf":
            K0 = [[math.exp(-g * sq[i][j]) for j in range(n)] for i in range(n)]
        else:
            K0 = [[lin[i][j] + 25.0 * math.exp(-g * sq[i][j]) for j in range(n)]
                  for i in range(n)]
        for lam in (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
            K = [[K0[i][j] + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
            Kinv = invert(K)
            alpha = [dot(Kinv[i], yc) for i in range(n)]
            loo = sum((alpha[i] / Kinv[i][i]) ** 2 for i in range(n)) / n
            if best is None or loo < best[0]:
                best = (loo, kind, g, lam, alpha)
    loo, kind, g, lam, alpha = best
    if kind == "lin":
        kern = lambda a, b: dot(a, b) + 1.0
    elif kind == "rbf":
        kern = lambda a, b: math.exp(-g * sqdist(a, b))
    else:
        kern = lambda a, b: dot(a, b) + 1.0 + 25.0 * math.exp(-g * sqdist(a, b))

    def predict(z):  # unclipped, so small changes are not flattened
        return ym + sum(a * kern(zt, z) for a, zt in zip(alpha, Zt))

    return predict, (kind, g, lam, math.sqrt(loo))


def fit_linkage(X, rows, face_j, sub_j):
    """For each face stat: linear coefficients on the detailed attributes (raw scale)."""
    m = len(rows)
    ds = len(sub_j)
    mu = [sum(X[i][j] for i in rows) / m for j in sub_j]
    A = [[0.0] * ds for _ in range(ds)]
    for i in rows:
        v = [X[i][j] - mu[k] for k, j in enumerate(sub_j)]
        for a in range(ds):
            va = v[a]
            if va:
                Aa = A[a]
                for b in range(ds):
                    Aa[b] += va * v[b]
    for a in range(ds):
        A[a][a] += 1e-3 * m + 1e-6
    link = {}
    for f in face_j:
        fm = sum(X[i][f] for i in rows) / m
        b = [0.0] * ds
        for i in rows:
            t = X[i][f] - fm
            for k, j in enumerate(sub_j):
                b[k] += (X[i][j] - mu[k]) * t
        link[f] = solve(A, b)
    return link


def main():
    feats, X = load()
    n, d = len(X), len(feats)
    mu = [sum(x[j] for x in X) / n for j in range(d)]
    sd = [math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / n) or 1.0 for j in range(d)]

    def std(x):
        return [(x[j] - mu[j]) / sd[j] for j in range(d)]

    Z = [std(x) for x in X]
    youngsters = [i for i in YOUNGSTERS if 0 <= i < n]

    # ---- 1. choose whom to label ----
    chosen = []
    for i in youngsters:
        if i not in chosen:
            chosen.append(i)
    for i in youngsters:
        near = sorted((sqdist(Z[i], Z[t]), t) for t in range(n) if t != i)
        added = 0
        for _, t in near:
            if added >= NEIGH_K:
                break
            if t not in chosen:
                chosen.append(t)
                added += 1
    chosen = chosen[:BUDGET]
    mind = [min(sqdist(Z[i], Z[c]) for c in chosen) for i in range(n)]
    while len(chosen) < BUDGET:
        i = max(range(n), key=lambda t: mind[t])
        if mind[i] <= 0:
            break
        chosen.append(i)
        for t in range(n):
            dd = sqdist(Z[t], Z[i])
            if dd < mind[t]:
                mind[t] = dd

    labels, ages = {}, {}
    for i in chosen:
        if spent() >= BUDGET:
            break
        try:
            lab = label(i)
        except BudgetSpent:
            break
        o = to_float(lab.get("OVR+"))
        if o is not None:
            labels[i] = o
            ages[i] = to_float(lab.get("Age-"))

    ids = list(labels)
    pred, info = fit_best([Z[i] for i in ids], [labels[i] for i in ids])

    # ---- 2. face-stat linkage (free columns only) ----
    fi = {h: j for j, h in enumerate(feats)}
    face_j = [fi[h] for h in FACE if h in fi]
    gk_j = [j for j, h in enumerate(feats) if h.startswith("GK")]
    sub_j = [j for j in range(d) if j not in face_j and feats[j] not in NON_TRAINABLE]
    trainable = [j for j in sub_j
                 if min(x[j] for x in X) >= 0 and max(x[j] for x in X) <= 100]

    def is_gk(x):
        if not gk_j or not face_j:
            return False
        gk = sum(x[j] for j in gk_j) / len(gk_j)
        top = sorted(x[j] for j in face_j)[-4:]
        return gk > sum(top) / len(top) - 5 and gk >= 50

    gk_rows = [i for i in range(n) if is_gk(X[i])]
    of_rows = [i for i in range(n) if not is_gk(X[i])]
    links = {}
    for name, rows in (("gk", gk_rows), ("of", of_rows)):
        rows = rows if len(rows) >= len(sub_j) + 5 else list(range(n))
        links[name] = fit_linkage(X, rows, face_j, sub_j) if face_j else {}
    sub_pos = {j: k for k, j in enumerate(sub_j)}

    # ---- 3. advice per youngster ----
    print(f"Labelled {spent()} players (budget {BUDGET}).")
    print(f"OVR model: kernel={info[0]} gamma={info[1]} lambda={info[2]} "
          f"LOO RMSE={info[3]:.2f}")
    print(f"Simulated training: +{STEP:.0f} points on one attribute (capped at 99), "
          f"linked face stats move with it.")
    print()
    advice = {}
    for i in youngsters:
        x = X[i]
        link = links["gk" if is_gk(x) else "of"]
        base = pred(Z[i])
        gains = []
        for j in trainable:
            delta = min(STEP, 99.0 - x[j])
            if delta <= 0:
                gains.append((0.0, j, 0.0))
                continue
            x2 = x[:]
            x2[j] += delta
            for f in face_j:
                c = link.get(f, [0.0] * len(sub_j))[sub_pos[j]]
                x2[f] = max(0.0, min(99.0, x2[f] + c * delta))
            gains.append((pred(std(x2)) - base, j, delta))
        gains.sort(key=lambda t: -t[0])
        best_j = gains[0][1]
        advice[str(i)] = feats[best_j]
        true_o = labels.get(i)
        age = ages.get(i)
        tag = (f"true OVR {true_o:.0f}, age {age:.0f}" if true_o is not None and age is not None
               else "unlabelled")
        print(f"Row {i:>4} ({'GK' if is_gk(x) else 'outfield'}; {tag}; "
              f"model OVR {base:.1f}):")
        for g, j, dl in gains[:3]:
            print(f"    {feats[j]:<20} now {x[j]:>5.0f}  +{dl:.0f} -> {g:+.2f} OVR")
        print(f"  => work on {feats[best_j]}")
    print()
    sys.stdout.flush()
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
