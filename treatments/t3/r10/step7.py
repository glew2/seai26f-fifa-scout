"""
step7.py - "Show me the best trade-offs between how good a player is and how
            young he is"

Approach (budget-aware Pareto-front search):
  1. Read the free columns for all 1,000 players and standardise them.
     OVR+ (maximize) and Age- (minimize) are hidden and cost one label each.
  2. Spend the 50 labels in two parts:
       - 20 on a diverse seed set (pool player nearest each k-means centre),
       - 30 in active batches of 5. Extra-trees ensembles predict OVR and
         Age for every unlabelled player, with a spread from the per-tree
         predictions. Each candidate gets an optimistic point: OVR +
         kappa*sd and Age - kappa*sd. We score it by how much that point
         would add to the hypervolume of the current true Pareto front.
         Batches are filled greedily. After each pick, its optimistic point
         joins the front, so the batch spreads along the trade-off curve
         instead of piling up in one spot.
  3. The answer is the Pareto front of the labelled players, using their
     TRUE labels. A player is on the front if no other labelled player is
     at least as good on both goals and strictly better on one. So every
     player on the list has a bought label behind him.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

BUDGET = 50
SEED_N = 20
BATCH = 5
RNG = 42


def find_csv():
    rel = os.path.join("..", "..", "..", "data", "scout1000.csv")
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(p):
            return p
    return rel


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    free_idx = [i for i, h in enumerate(header)
                if not (h.endswith("+") or h.endswith("-"))]

    def num(r, i):
        v = r[i].strip() if i < len(r) else ""
        try:
            return float(v) if v not in ("", "?") else np.nan
        except ValueError:
            return np.nan

    X = np.array([[num(r, i) for i in free_idx] for r in data], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    rr, cc = np.where(np.isnan(X))
    X[rr, cc] = med[cc]
    return [header[i] for i in free_idx], X


class Labeller:
    def __init__(self):
        self.y = {}

    def get(self, i):
        i = int(i)
        if i in self.y:
            return self.y[i]
        if len(self.y) >= BUDGET:
            return None
        try:
            r = label(i)
        except BudgetSpent:
            return None
        self.y[i] = (float(r["OVR+"]), float(r["Age-"]))
        return self.y[i]


def pareto_mask(ovr, age):
    """True for points no other point dominates (max OVR, min Age)."""
    ovr, age = np.asarray(ovr), np.asarray(age)
    n = len(ovr)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dom = (ovr >= ovr[i]) & (age <= age[i]) & ((ovr > ovr[i]) | (age < age[i]))
        if dom.any():
            keep[i] = False
    return keep


def hv2d(P, ref):
    """Hypervolume of 2-D points P (both minimised) w.r.t. reference ref."""
    P = P[(P[:, 0] < ref[0]) & (P[:, 1] < ref[1])]
    if len(P) == 0:
        return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    hv, best_y = 0.0, ref[1]
    for k in range(len(P)):
        x, y = P[k]
        if y < best_y:
            nx = ref[0]
            # width runs until the next point that lowers y further
            for m in range(k + 1, len(P)):
                if P[m, 1] < y:
                    nx = P[m, 0]
                    break
            hv += (nx - x) * (best_y - y) if False else 0.0
            best_y_old = best_y
            best_y = y
            hv += (ref[0] - x) * (best_y_old - y)
    return hv


def main():
    path = find_csv()
    names, X = load(path)
    n = len(X)
    print(f"Loaded {n} players, {len(names)} free columns from {path}")
    Xs = StandardScaler().fit_transform(X)
    lab = Labeller()

    # ---- diverse seeds ----
    km = KMeans(n_clusters=SEED_N, n_init=4, random_state=RNG).fit(Xs)
    seeds = []
    for c in km.cluster_centers_:
        for j in np.argsort(((Xs - c) ** 2).sum(1)):
            if int(j) not in seeds:
                seeds.append(int(j))
                break
    for j in seeds:
        lab.get(j)
    print(f"Seed labels bought: {len(lab.y)}")

    # ---- active batches by optimistic hypervolume improvement ----
    it = 0
    while len(lab.y) < BUDGET:
        it += 1
        idx = np.array(sorted(lab.y))
        Y = np.array([lab.y[i] for i in idx])
        stats = []
        for k in range(2):
            m = ExtraTreesRegressor(n_estimators=150, random_state=RNG + it,
                                    n_jobs=-1).fit(Xs[idx], Y[:, k])
            per = np.stack([t.predict(Xs) for t in m.estimators_])
            stats.append((per.mean(0), per.std(0)))
        (mo, so), (ma, sa) = stats
        kappa = 1.0 * (1 - len(lab.y) / BUDGET) + 0.3
        oo, oa = mo + kappa * so, ma - kappa * sa

        lo_o = min(oo.min(), Y[:, 0].min()); hi_o = max(oo.max(), Y[:, 0].max())
        lo_a = min(oa.min(), Y[:, 1].min()); hi_a = max(oa.max(), Y[:, 1].max())
        so_ = max(hi_o - lo_o, 1e-9); sa_ = max(hi_a - lo_a, 1e-9)

        def to_min(o, a):  # both minimised, in [0, 1]
            return np.column_stack([(hi_o - np.asarray(o)) / so_,
                                    (np.asarray(a) - lo_a) / sa_])

        ref = np.array([1.1, 1.1])
        front = to_min(Y[:, 0], Y[:, 1])[pareto_mask(Y[:, 0], Y[:, 1])]
        cand_pts = to_min(oo, oa)
        unl = np.setdiff1d(np.arange(n), idx)

        take = min(BATCH, BUDGET - len(lab.y))
        chosen = []
        for _ in range(take):
            base = hv2d(front, ref)
            # quick filter: only points not dominated by the current front
            pool = [j for j in unl if j not in chosen]
            pts = cand_pts[pool]
            nd = np.array([not np.any((front[:, 0] <= p[0]) & (front[:, 1] <= p[1]))
                           for p in pts])
            if nd.any():
                cands = [pool[t] for t in np.where(nd)[0]]
                gains = np.array([hv2d(np.vstack([front, cand_pts[j]]), ref) - base
                                  for j in cands])
                j = cands[int(np.argmax(gains))]
            else:
                # fall back: closest to front by optimistic distance to ideal
                dist = np.sqrt((pts ** 2).sum(1))
                j = pool[int(np.argmin(dist))]
            chosen.append(int(j))
            front = np.vstack([front, cand_pts[j]])
        got = [lab.get(j) for j in chosen]
        print(f"Active iter {it}: labelled {chosen} -> "
              + ", ".join(f"(OVR {g[0]:.0f}, Age {g[1]:.0f})" for g in got if g))
        if any(g is None for g in got):
            break

    # ---- final Pareto front on true labels ----
    idx = np.array(sorted(lab.y))
    Y = np.array([lab.y[i] for i in idx])
    pm = pareto_mask(Y[:, 0], Y[:, 1])
    fr = idx[pm]
    FY = Y[pm]
    order = np.lexsort((FY[:, 1], -FY[:, 0]))  # best OVR first
    fr, FY = fr[order], FY[order]

    print(f"\nLabels spent: {spent()} / {BUDGET}; labelled OVR "
          f"{Y[:,0].min():.0f}-{Y[:,0].max():.0f}, Age "
          f"{Y[:,1].min():.0f}-{Y[:,1].max():.0f}")
    print("Best trade-offs between rating and youth (Pareto front, true labels).")
    print("Going down the list, each player is younger but rated lower:")
    print(f"{'#':>3} {'row':>5} {'OVR':>5} {'Age':>5}")
    for r, (i, (o, a)) in enumerate(zip(fr, FY), 1):
        print(f"{r:>3} {int(i):>5} {o:>5.0f} {a:>5.0f}")
    print(f"{len(fr)} players on the front; no other labelled player is both "
          f"better and younger than any of them.")

    print(json.dumps({"front": [int(i) for i in fr]}))


if __name__ == "__main__":
    main()
