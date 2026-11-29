"""Step 7: the best trade-offs between how good a player is and how young he is.

"Best trade-off" means the Pareto front: a player is on the front if no other
player is both at least as good (OVR+ >= his) and at least as young
(Age- <= his), and strictly better in at least one of the two.

Approach:
1. Read the free columns for all 1,000 players. Add the step 2 extra
   features (best main rating, top-3 mean, GK mean, GK-outfield gap, ...).
2. Spend the 50-label budget in two phases.
   - First, a spread-out farthest-point sample, so the models see the whole range.
   - Then, small active batches aimed at the front. Extra-trees models predict
     OVR+ and Age- with a per-tree spread. Each unlabelled player gets an
     optimistic point: higher OVR and younger age by the uncertainty bonus.
     We label the players whose optimistic point adds the most hypervolume
     to the current labelled front. If none adds any, fall back to the
     step 1 score: z(OVR) - z(Age) with the same bonus.
3. The final front uses only players whose labels we bought, with their true
   OVR+ and Age-. Predicted values never decide membership.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_INIT = 16
BATCH = 4
SEED = 0
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(s):
    try:
        return float(str(s).strip())
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    feats = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[num(r[pos[c]]) if pos[c] < len(r) else np.nan for c in feats]
                  for r in rows[1:]], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    bad = np.isnan(X)
    X[bad] = np.take(med, np.where(bad)[1])
    return feats, X


def engineer(X, feats):
    idx = {f: i for i, f in enumerate(feats)}
    extra = []
    m = [idx[c] for c in MAIN if c in idx]
    g = [idx[c] for c in GK if c in idx]
    if m:
        M = X[:, m]
        srt = np.sort(M, axis=1)[:, ::-1]
        extra += [M.max(1), srt[:, :3].mean(1), M.mean(1)]
    if g:
        G = X[:, g]
        extra += [G.mean(1)]
        if m:
            extra += [G.mean(1) - X[:, m].mean(1)]
    srt_all = np.sort(X, axis=1)[:, ::-1]
    extra += [srt_all[:, :10].mean(1)]
    return np.column_stack([X] + extra)


def farthest_points(Z, k, start):
    chosen = [start]
    d = np.linalg.norm(Z - Z[start], axis=1)
    while len(chosen) < k:
        j = int(np.argmax(d))
        if j in chosen:
            break
        chosen.append(j)
        d = np.minimum(d, np.linalg.norm(Z - Z[j], axis=1))
    return chosen


def pareto_mask(ovr, age):
    """True where no other point has ovr >= and age <= with one strict."""
    n = len(ovr)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dom = (ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i]))
        if dom.any():
            keep[i] = False
    return keep


def hypervolume(pts, ref):
    """2-D hypervolume, maximizing both coordinates, w.r.t. ref (worse corner)."""
    pts = [p for p in pts if p[0] > ref[0] and p[1] > ref[1]]
    if not pts:
        return 0.0
    pts.sort(key=lambda p: -p[0])
    hv, best2 = 0.0, ref[1]
    for f1, f2 in pts:
        if f2 > best2:
            hv += (f1 - ref[0]) * (f2 - best2)
            best2 = f2
    return hv


def main():
    feats, X = load(PATH)
    n = len(X)
    F = engineer(X, feats)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    print(f"Loaded {n} players, {len(feats)} free columns ({F.shape[1]} with extras).")

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # Phase 1: spread-out sample.
    mcols = [feats.index(c) for c in MAIN if c in feats]
    start = int(np.argmax(X[:, mcols].mean(1))) if mcols else 0
    for i in farthest_points(Z, N_INIT, start):
        if not buy(i):
            break
    print(f"Diverse sample labelled: {len(labels)}")

    # Phase 2: active batches aimed at the Pareto front.
    rnd = 0
    while len(labels) < BUDGET and spent() < BUDGET:
        rnd += 1
        idx = np.array(sorted(labels))
        preds = []
        for k in (0, 1):
            y = np.array([labels[i][k] for i in idx])
            m = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2,
                                    random_state=SEED + rnd, n_jobs=-1).fit(Z[idx], y)
            pt = np.stack([t.predict(Z) for t in m.estimators_])
            preds.append((pt.mean(0), pt.std(0)))
        (mo, so), (ma, sa) = preds
        kappa = 1.0 if len(labels) < 38 else 0.5
        oo = mo + kappa * so          # optimistic OVR
        oa = ma - kappa * sa          # optimistic (younger) age

        lo = np.array([labels[i][0] for i in idx])
        la = np.array([labels[i][1] for i in idx])
        ref = (min(lo.min(), oo.min()) - 1.0, -(max(la.max(), oa.max()) + 1.0))
        cur = [(o, -a) for o, a in zip(lo, la)]
        front_pts = [cur[j] for j in np.where(pareto_mask(lo, la))[0]]
        base = hypervolume(front_pts, ref)

        hvi = np.full(n, -np.inf)
        for i in range(n):
            if i in labels:
                continue
            p = (oo[i], -oa[i])
            # Quick skip: dominated by the current front.
            if any(f[0] >= p[0] and f[1] >= p[1] for f in front_pts):
                hvi[i] = 0.0
                continue
            hvi[i] = hypervolume(front_pts + [p], ref) - base

        fallback = ((oo - mo.mean()) / (mo.std() or 1.0)
                    - (oa - ma.mean()) / (ma.std() or 1.0))
        # Primary key: hypervolume gain; tie-break by optimistic star score.
        key = np.where(np.isfinite(hvi), hvi, -np.inf)
        order = np.lexsort((-fallback, -key))
        order = [int(i) for i in order if int(i) not in labels]
        take = min(BATCH, BUDGET - len(labels))
        got = sum(1 for i in order[:take] if buy(i))
        n_pos = int(np.sum(hvi > 0))
        print(f"Round {rnd}: +{got} (total {len(labels)}, oracle spent {spent()}, "
              f"{n_pos} candidates could extend the front)")
        if got == 0:
            break

    # Final front on true labelled values.
    idx = np.array(sorted(labels))
    ovr = np.array([labels[i][0] for i in idx])
    age = np.array([labels[i][1] for i in idx])
    pm = pareto_mask(ovr, age)
    fidx = idx[pm]
    fo, fa = ovr[pm], age[pm]
    order = np.lexsort((-fo, fa))  # youngest first, then higher OVR
    front = [int(fidx[j]) for j in order]

    print("\nBest trade-offs between rating and youth (true labelled values).")
    print("No other labelled player is both better-rated and younger than these:")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for j in order:
        print(f"{fidx[j]:>5} {fo[j]:>6.1f} {fa[j]:>5.1f}")
    print(f"\nFront size: {len(front)} of {len(idx)} labelled players. "
          f"Moving along the list, each extra year of age buys a higher rating.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"front": front}))


if __name__ == "__main__":
    main()
