"""step7.py - The best trade-offs between how good a player is and how young he is.

"Best trade-off" means Pareto-optimal: no other player is both at least as
good (OVR+) AND at least as young (Age-), and strictly better in one of them.
Moving along this front, each step to a younger player costs some rating.

Strategy (label budget: 50 players):
  1. Read the free columns and add summary features (best face stat, top-3
     mean, keeper mean, best role score).
  2. Label 50 players in two parts:
       - 20 for coverage: the player nearest each of 20 KMeans centres.
       - 30 targeted at the front. Fit forests for OVR and Age, then give each
         unlabelled player an optimistic point: OVR raised and Age lowered by
         part of the forest spread. Score each player by how much that point
         would grow the area (hypervolume) dominated by the current true
         front. Pick greedily in batches of 5. After each pick, add its
         expected point to the front so the batch spreads along the front.
  3. Report the Pareto front of the labelled players, using true labels,
     sorted from youngest to best rated.
  4. Also list unlabelled players the model thinks may lie near the front,
     as a guide for which players to check next.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_SEED = 20
BATCH = 5
SEED = 0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(v):
    v = v.strip()
    if v in ("", "?"):
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free_idx = [j for j, h in enumerate(header) if h not in goals]
    X = np.array([[num(r[j]) if j < len(r) else np.nan for j in free_idx]
                  for r in data], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return [header[j] for j in free_idx], X


def engineer(X, cols):
    ci = {c: j for j, c in enumerate(cols)}
    face = X[:, [ci[c] for c in FACE if c in ci]]
    gk = X[:, [ci[c] for c in GK if c in ci]]
    srt = np.sort(face, axis=1)[:, ::-1]
    best = srt[:, 0]
    top3 = srt[:, :3].mean(1)
    gk_mean = gk.mean(1) if gk.shape[1] else np.zeros(len(X))
    role = np.maximum(top3, gk_mean)
    return np.column_stack([X, best, top3, gk_mean, role])


def pareto_mask(ovr, age):
    """True for points not dominated (max OVR, min Age). Ties are kept."""
    ovr, age = np.asarray(ovr), np.asarray(age)
    keep = np.ones(len(ovr), dtype=bool)
    for i in range(len(ovr)):
        dom = (ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i]))
        if dom.any():
            keep[i] = False
    return keep


def hypervolume(pts, ref):
    """2D area dominated by pts (maximise both coords) above reference ref."""
    if len(pts) == 0:
        return 0.0
    p = np.array(pts, dtype=float)
    p = p[(p[:, 0] > ref[0]) & (p[:, 1] > ref[1])]
    if len(p) == 0:
        return 0.0
    p = p[np.argsort(-p[:, 0])]
    hv, best_y = 0.0, ref[1]
    for x, y in p:
        if y > best_y:
            hv += (x - ref[0]) * (y - best_y)
            best_y = y
    return hv


def main():
    cols, X = load(PATH)
    n = len(X)
    Xf = engineer(X, cols)
    Z = StandardScaler().fit_transform(Xf)
    print(f"Loaded {n} players, {len(cols)} free columns.")

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # ---- 1. coverage labels ---------------------------------------------
    km = KMeans(n_clusters=N_SEED, n_init=10, random_state=SEED).fit(Z)
    for c in km.cluster_centers_:
        for i in np.argsort(np.linalg.norm(Z - c, axis=1)):
            if int(i) not in labels:
                buy(i)
                break
    print(f"Coverage labels: {len(labels)}")

    # ---- 2. targeted labels: optimistic hypervolume gain ------------------
    rnd = 0
    while spent() < BUDGET:
        rnd += 1
        L = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in L])
        ya = np.array([labels[i][1] for i in L])
        rf_o = RandomForestRegressor(n_estimators=150, random_state=SEED + rnd,
                                     n_jobs=-1).fit(Z[L], yo)
        rf_a = RandomForestRegressor(n_estimators=150, min_samples_leaf=2,
                                     random_state=SEED + rnd, n_jobs=-1).fit(Z[L], ya)
        to = np.stack([t.predict(Z) for t in rf_o.estimators_])
        ta = np.stack([t.predict(Z) for t in rf_a.estimators_])
        mo, so = to.mean(0), to.std(0)
        ma, sa = ta.mean(0), ta.std(0)
        kappa = 1.0 * (1 - spent() / BUDGET) + 0.3
        opt_o, opt_a = mo + kappa * so, ma - kappa * sa

        # reference point a little below the worst seen values
        ref = (min(yo.min(), mo.min()) - 1.0, -(max(ya.max(), ma.max()) + 1.0))
        front = [(o, -a) for o, a in zip(yo, ya)]
        base = hypervolume(front, ref)
        cand = np.array([i for i in range(n) if i not in labels])
        before = spent()
        for _ in range(min(BATCH, BUDGET - spent())):
            gains = np.array([hypervolume(front + [(opt_o[i], -opt_a[i])], ref) - base
                              for i in cand])
            # tie-break: closeness to the front by optimistic utility
            tb = (opt_o[cand] - opt_o[cand].min()) / max(np.ptp(opt_o[cand]), 1e-9) \
                - (opt_a[cand] - opt_a[cand].min()) / max(np.ptp(opt_a[cand]), 1e-9)
            k = int(np.lexsort((-tb, -gains))[0])
            i = int(cand[k])
            buy(i)
            front.append((mo[i], -ma[i]))  # expected point, spreads the batch
            base = hypervolume(front, ref)
            cand = np.delete(cand, k)
        print(f"Targeted round {rnd}: kappa={kappa:.2f}, spent={spent()}")
        if spent() == before:
            break

    # ---- 3. Pareto front on true labels -----------------------------------
    L = np.array(sorted(labels))
    yo = np.array([labels[i][0] for i in L])
    ya = np.array([labels[i][1] for i in L])
    pm = pareto_mask(yo, ya)
    fr = L[pm]
    fo, fa = yo[pm], ya[pm]
    order = np.lexsort((-fo, fa))  # youngest first
    print(f"\nLabelled {len(L)} players: OVR {yo.min():.0f}-{yo.max():.0f}, "
          f"Age {ya.min():.0f}-{ya.max():.0f}")
    print("\nBest trade-offs (Pareto front, true labels), youngest first:")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}  note")
    prev = None
    for j in order:
        note = ""
        if prev is not None:
            d_o, d_a = fo[j] - prev[0], fa[j] - prev[1]
            note = f"+{d_o:.0f} OVR for +{d_a:.0f} yr" if d_a > 0 else "tie on age"
        print(f"{int(fr[j]):>5} {fo[j]:>6.1f} {fa[j]:>5.1f}  {note}")
        prev = (fo[j], fa[j])

    # ---- 4. unlabelled players the model thinks may be near the front -----
    rf_o = RandomForestRegressor(n_estimators=300, random_state=SEED,
                                 n_jobs=-1).fit(Z[L], yo)
    rf_a = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                 random_state=SEED, n_jobs=-1).fit(Z[L], ya)
    po, pa = rf_o.predict(Z), rf_a.predict(Z)
    un = np.array([i for i in range(n) if i not in labels])
    near = []
    for i in un:
        dom = np.any((fo >= po[i]) & (fa <= pa[i]) & ((fo > po[i]) | (fa < pa[i])))
        if not dom:
            near.append(int(i))
    near = sorted(near, key=lambda i: pa[i])[:10]
    if near:
        print("\nUnlabelled players the model places on/near the front (worth checking):")
        for i in near:
            print(f"  row {i:>4}: predicted OVR {po[i]:.1f}, Age {pa[i]:.1f}")
    print("\nNote: the front uses only the 50 bought labels; other pool players "
          "could also sit on the true front.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"front": [int(fr[j]) for j in order]}))


if __name__ == "__main__":
    main()
