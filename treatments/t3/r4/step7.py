"""step7.py - The best trade-offs between how good a player is and how young he is.

"Best trade-off" means Pareto-optimal: a player is on the front if no other player is
at least as good (OVR+ >=) AND at least as young (Age- <=), and strictly better in one.

Approach (label budget: 50 players):
  1. Read the free columns, add position-agnostic features, and standardise them.
  2. Choose labels in two stages:
       - 20 diverse seeds: the pool player nearest each k-means centre.
       - 30 active-learning picks aimed at the front. Ridge + random-forest models
         (averaged) predict OVR+ and Age- with an uncertainty. Each unlabelled player
         gets an optimistic point (OVR + k*sd, Age - k*sd). Its gain is how far that
         point lies beyond the current labelled front (additive epsilon indicator, in
         labelled standard deviations). Batches of 5 are picked greedily; each pick is
         added to a temporary front so a batch spreads along the front.
  3. The answer is the Pareto front of the labelled players, using their TRUE labels.
     Every reported player is verified, never guessed. For context, the script also
     lists unlabelled players whose predictions would put them on the front.
"""
import csv
import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED_N = 20
BATCH = 5
RNG = 0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(v):
    try:
        return float(v)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = rows[0]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat_idx = [i for i in range(len(header)) if i not in goal_idx]
    X = np.array([[num(r[i]) if i < len(r) else np.nan for i in feat_idx]
                  for r in rows[1:]], dtype=float)
    col_mean = np.nanmean(X, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    rr, cc = np.where(np.isnan(X))
    X[rr, cc] = col_mean[cc]
    return [header[i] for i in feat_idx], X


def engineer(X, feats):
    pos = {f: k for k, f in enumerate(feats)}
    extra = []
    face = [pos[f] for f in FACE if f in pos]
    if face:
        s = -np.sort(-X[:, face], axis=1)
        extra.append(s)
        extra.append(s[:, :3].mean(1, keepdims=True))
    gk = [pos[f] for f in GK if f in pos]
    if gk:
        extra.append(X[:, gk].max(1, keepdims=True))
        extra.append(X[:, gk].mean(1, keepdims=True))
    return np.hstack([X] + extra) if extra else X


labels = {}


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if spent() >= BUDGET:
        return False
    try:
        labels[i] = label(i)
        return True
    except BudgetSpent:
        return False


class Model:
    """Average of ridge and random forest; the forest also gives an uncertainty."""

    def fit(self, X, y):
        self.r = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(X, y)
        self.f = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                       random_state=RNG).fit(X, y)
        return self

    def predict(self, X, with_std=False):
        trees = np.stack([t.predict(X) for t in self.f.estimators_])
        m = 0.5 * (self.r.predict(X) + trees.mean(0))
        return (m, trees.std(0)) if with_std else m


def labelled_arrays():
    idx = np.array(sorted(labels))
    yo = np.array([labels[i]["OVR+"] for i in idx], dtype=float)
    ya = np.array([labels[i]["Age-"] for i in idx], dtype=float)
    return idx, yo, ya


def pareto_mask(o, a):
    """True where (o, a) is non-dominated: maximise o, minimise a."""
    n = len(o)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dom = (o >= o[i]) & (a <= a[i]) & ((o > o[i]) | (a < a[i]))
        if dom.any():
            keep[i] = False
    return keep


def gain(o, a, fo, fa, so, sa):
    """Additive epsilon: how far each point (o, a) lies beyond the front (fo, fa).
    Positive means the point is not dominated by any front point."""
    if len(fo) == 0:
        return np.full(len(o), np.inf)
    d = np.maximum((o[:, None] - fo[None, :]) / so, (fa[None, :] - a[:, None]) / sa)
    return d.min(axis=1)


def main():
    feats, X = load(PATH)
    n = len(X)
    Ps = StandardScaler().fit_transform(engineer(X, feats))
    print(f"Loaded {n} players, {len(feats)} free columns.")

    # 1. Diverse seeds.
    km = KMeans(n_clusters=min(SEED_N, n), n_init=5, random_state=RNG).fit(Ps)
    for c in km.cluster_centers_:
        d = np.linalg.norm(Ps - c, axis=1)
        for j in np.argsort(d):
            if int(j) not in labels:
                buy(j)
                break
    print(f"Seed labels bought: {spent()}")

    # 2. Active learning toward the front.
    while spent() < BUDGET:
        idx, yo, ya = labelled_arrays()
        mo, ma = Model().fit(Ps[idx], yo), Model().fit(Ps[idx], ya)
        po, uo = mo.predict(Ps, with_std=True)
        pa, ua = ma.predict(Ps, with_std=True)
        so, sa = max(yo.std(), 1e-9), max(ya.std(), 1e-9)
        remaining = BUDGET - spent()
        kappa = 1.0 if remaining > 10 else 0.5
        oo, oa = po + kappa * uo, pa - kappa * ua
        fm = pareto_mask(yo, ya)
        fo, fa = list(yo[fm]), list(ya[fm])
        cand = np.array([j for j in range(n) if j not in labels])
        got = 0
        for _ in range(min(BATCH, remaining)):
            if len(cand) == 0:
                break
            g = gain(oo[cand], oa[cand], np.array(fo), np.array(fa), so, sa)
            k = int(np.argmax(g))
            j = int(cand[k])
            if buy(j):
                got += 1
            fo.append(po[j])   # believe the prediction to spread the batch
            fa.append(pa[j])
            cand = np.delete(cand, k)
        if got == 0:
            break
        print(f"Labels bought: {spent()}")
    print(f"Labels bought: {spent()} / {BUDGET}")

    # 3. True Pareto front of labelled players.
    idx, yo, ya = labelled_arrays()
    fm = pareto_mask(yo, ya)
    order = np.argsort(-yo[fm], kind="mergesort")
    f_rows = idx[fm][order]
    f_o, f_a = yo[fm][order], ya[fm][order]
    print(f"\nLabelled OVR {yo.min():.0f}..{yo.max():.0f}, Age {ya.min():.0f}..{ya.max():.0f}")
    print("Best trade-offs (Pareto front, verified labels), best rating first:")
    print(f"{'row':>5} {'OVR':>6} {'Age':>5}")
    for r, o, a in zip(f_rows, f_o, f_a):
        print(f"{int(r):>5} {o:>6.1f} {a:>5.1f}")
    print("Read it as: to get a higher rating you must accept an older player, "
          "and vice versa.")

    # Context: unlabelled players the model thinks might also belong.
    mo, ma = Model().fit(Ps[idx], yo), Model().fit(Ps[idx], ya)
    po, pa = mo.predict(Ps), ma.predict(Ps)
    so, sa = max(yo.std(), 1e-9), max(ya.std(), 1e-9)
    unl = np.array([j for j in range(n) if j not in labels])
    g = gain(po[unl], pa[unl], f_o, f_a, so, sa)
    maybe = unl[g > 0][np.argsort(-g[g > 0])][:5]
    if len(maybe):
        print("\nUnlabelled players predicted near/over the front (unverified, not in answer):")
        for j in maybe:
            print(f"  row {int(j):>4}: predicted OVR {po[j]:.1f}, age {pa[j]:.1f}")

    print(json.dumps({"front": [int(r) for r in f_rows]}))


if __name__ == "__main__":
    main()
