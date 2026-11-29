"""step7.py - The best trade-offs between how good a player is and how young he is.

OVR+ (higher is better) and Age- (lower is better) are hidden and must be bought
from the label oracle (max 50 rows per run).

The "best trade-offs" are the Pareto front: players for whom no other player is
at least as good AND at least as young, and strictly better on one of the two.

Plan:
  1. Read the free columns and add role-aware features (best face stat, top-3
     mean, goalkeeper mean, and so on), as in the earlier steps.
  2. Spend 20 labels on a starting sample:
       - 12 on a diverse k-means sample,
       - 8 on the players with the strongest best-role stats (likely high OVR).
  3. Spend the other 30 labels in batches of 5 aimed at the front. A random
     forest + ridge blend predicts OVR+ and Age-. Each candidate gets an
     optimistic point (OVR a bit higher, age a bit lower, by the forest
     spread). We buy the players whose optimistic point adds the most
     hypervolume to the current front of labelled players. Inside a batch,
     each chosen player's predicted point is added to the front before picking
     the next one, so the batch spreads out along the front.
  4. The answer uses true labels only: the non-dominated labelled players,
     listed from highest rated to youngest.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_KM = 12
N_TOP = 8
BATCH = 5
SEED = 0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    names = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[to_float(r[pos[c]]) if pos[c] < len(r) else np.nan for c in names]
                  for r in rows[1:]], dtype=float)
    return names, X


def engineer(X, names):
    def cols(lst):
        return [names.index(c) for c in lst if c in names]

    extra = []
    fc = cols(FACE)
    F = None
    if fc:
        F = np.sort(X[:, fc], axis=1)[:, ::-1]
        extra += [F[:, 0], F[:, :2].mean(1), F[:, :3].mean(1), F.mean(1)]
    gc = cols(GK)
    if gc:
        g = X[:, gc].mean(1)
        extra += [g, np.maximum(g, F[:, :3].mean(1) if F is not None else g)]
    oc = [i for i, c in enumerate(names) if c not in FACE and c not in GK
          and c not in ("Weak foot", "Skill moves")]
    if oc:
        O = np.sort(X[:, oc], axis=1)[:, ::-1]
        extra += [O[:, :10].mean(1), O[:, :15].mean(1)]
    rc = cols(["Reactions", "Composure"])
    if rc:
        extra.append(X[:, rc].mean(1))
    return np.column_stack([X] + extra) if extra else X


def pareto_mask(ovr, age):
    """True for points not dominated (maximize ovr, minimize age)."""
    n = len(ovr)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dom = (ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i]))
        if dom.any():
            keep[i] = False
    return keep


def hypervolume(pts):
    """2-D hypervolume of points (both maximized) above reference (0, 0)."""
    pts = [p for p in pts if p[0] > 0 and p[1] > 0]
    if not pts:
        return 0.0
    pts = sorted(pts, key=lambda p: -p[0])
    hv, best_y = 0.0, 0.0
    for x, y in pts:
        if y > best_y:
            hv += x * (y - best_y)
            best_y = y
    return hv


def main():
    names, X = load(PATH)
    n = len(X)
    print(f"Loaded {n} players with {len(names)} free columns.")
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    r, c = np.where(np.isnan(X))
    X[r, c] = mu[c]

    XF = engineer(X, names)
    Xs = StandardScaler().fit_transform(XF)
    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            res = label(i)
        except BudgetSpent:
            return False
        o, a = to_float(res.get("OVR+")), to_float(res.get("Age-"))
        if np.isnan(o) or np.isnan(a):
            return False
        labels[i] = (o, a)
        return True

    def fit_predict(idx):
        yo = np.array([labels[i][0] for i in idx])
        ya = np.array([labels[i][1] for i in idx])
        out = {}
        for key, y in (("o", yo), ("a", ya)):
            rf = RandomForestRegressor(n_estimators=200, random_state=SEED,
                                       min_samples_leaf=2, n_jobs=-1).fit(Xs[idx], y)
            rg = make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(Xs[idx], y)
            trees = np.stack([t.predict(Xs) for t in rf.estimators_])
            out[key] = (0.5 * trees.mean(0) + 0.5 * rg.predict(Xs), trees.std(0))
        return out, yo, ya

    # --- Starting sample: diverse + strong best-role players ---
    km = KMeans(n_clusters=N_KM, n_init=10, random_state=SEED).fit(Xs)
    for cen in km.cluster_centers_:
        d = ((Xs - cen) ** 2).sum(1)
        for i in np.argsort(d):
            if int(i) not in labels:
                buy(i)
                break
    fc = [names.index(c) for c in FACE if c in names]
    gc = [names.index(c) for c in GK if c in names]
    if fc:
        top3 = np.sort(X[:, fc], axis=1)[:, ::-1][:, :3].mean(1)
        role = np.maximum(top3, X[:, gc].mean(1)) if gc else top3
    else:
        role = Xs.mean(1)
    target = N_KM + N_TOP
    for i in np.argsort(-role):
        if len(labels) >= target or spent() >= BUDGET:
            break
        buy(i)
    print(f"Starting sample labelled: {spent()}")

    # --- Active learning: expected hypervolume gain on the front ---
    while spent() < BUDGET:
        idx = np.array(sorted(labels))
        p, yo, ya = fit_predict(idx)
        mo, so = p["o"]
        ma, sa = p["a"]
        lo_o = min(yo.min(), mo.min()) - 1.0
        hi_o = max(yo.max(), mo.max()) + 1.0
        lo_a = min(ya.min(), ma.min()) - 1.0
        hi_a = max(ya.max(), ma.max()) + 1.0

        def norm(o, a):
            return ((np.asarray(o) - lo_o) / (hi_o - lo_o),
                    (hi_a - np.asarray(a)) / (hi_a - lo_a))

        k = 1.0 * (1 - spent() / BUDGET) + 0.3
        opt_x, opt_y = norm(mo + k * so, ma - k * sa)
        mean_x, mean_y = norm(mo, ma)
        fx, fy = norm(yo, ya)
        front = [(float(a), float(b)) for a, b in zip(fx, fy)]
        base_hv = hypervolume(front)

        bought = 0
        chosen = set(int(i) for i in idx)
        while bought < BATCH and spent() < BUDGET:
            pm = pareto_mask(-np.array([q[0] for q in front]),
                             -np.array([q[1] for q in front])) if False else None
            gains = np.full(n, -np.inf)
            for i in range(n):
                if i in chosen:
                    continue
                gains[i] = hypervolume(front + [(float(opt_x[i]), float(opt_y[i]))]) - base_hv
            if not np.isfinite(gains).any():
                break
            if np.nanmax(gains) <= 1e-12:
                # Nothing improves the front optimistically: fall back to uncertainty.
                u = so / max(so.max(), 1e-9) + sa / max(sa.max(), 1e-9)
                u[list(chosen)] = -np.inf
                pick = int(np.argmax(u))
            else:
                pick = int(np.argmax(gains))
            chosen.add(pick)
            if buy(pick):
                bought += 1
                front.append((float(mean_x[pick]), float(mean_y[pick])))
                base_hv = hypervolume(front)
        if bought == 0:
            break
        print(f"Labelled so far: {spent()}")
    print(f"Labels used: {spent()} / {BUDGET}")

    # --- Pareto front of labelled players (true values) ---
    idx = np.array(sorted(labels))
    yo = np.array([labels[i][0] for i in idx])
    ya = np.array([labels[i][1] for i in idx])
    pm = pareto_mask(yo, ya)
    f_idx = idx[pm]
    order = np.lexsort((ya[pm], -yo[pm]))  # highest OVR first, then youngest
    front_rows = [int(f_idx[j]) for j in order]

    print(f"\nLabelled players: OVR {yo.min():.0f}-{yo.max():.0f}, "
          f"age {ya.min():.0f}-{ya.max():.0f}")
    print("Best trade-offs between rating and youth (no one is both better and younger):")
    print(f"{'#':>3} {'row':>5} {'OVR':>6} {'Age':>5}")
    for r_, i in enumerate(front_rows, 1):
        o, a = labels[i]
        print(f"{r_:>3} {i:>5} {o:>6.1f} {a:>5.1f}")
    print("Read the list top to bottom: each step down trades some rating for a younger player.")

    print(json.dumps({"front": front_rows}))


if __name__ == "__main__":
    main()
