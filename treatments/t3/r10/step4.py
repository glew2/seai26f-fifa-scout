"""
step4.py - "As new scouting reports come in one at a time, tell me right away
            if each player is worth a closer look"

Approach (train on the pool, then decide online):
  1. Read the free columns of the 1,000 labellable players and add the same
     summary features as step 2 (best face stats, top-3 average, goalkeeper
     block, best outfield attributes). Only scout1000.csv is used up front;
     stream reports are read later, one at a time.
  2. Spend the 50 labels in two parts:
       - 30 on a diverse seed set (pool player nearest each k-means centre),
       - 20 in active batches of 5. Tree ensembles score each unlabelled
         player with an optimistic (UCB) "distance to heaven" (high OVR,
         low age). The most promising players get labelled. This sharpens
         the models where "worth a look" decisions are made.
  3. Fit models for OVR+ and Age-. Each is a blend of ridge and extra-trees,
     with the blend weight chosen by 10-fold cross-validation on the labels.
  4. Fix the scale of distance to heaven (d2h) from the pool: true labels
     where bought, predictions elsewhere. Set the starting cut-off at the
     best 10% of pool d2h.
  5. Stream: for each report in file order, predict OVR and Age, compute
     d2h, and decide right away. Flag the player if d2h <= the current
     cut-off. The cut-off is the 10th percentile of pool d2h plus the d2h
     of the reports seen so far, including this one. No later report is
     ever used for an earlier decision.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

BUDGET = 50
SEED_N = 30
BATCH = 5
RNG = 42
TOP_FRAC = 0.10


def find_file(name):
    rel = os.path.join("..", "..", "..", "data", name)
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(p):
            return p
    return rel


def read_csv(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def free_names(header):
    return [h for h in header if not (h.endswith("+") or h.endswith("-"))]


def row_to_vec(header, row, names):
    pos = {h: i for i, h in enumerate(header)}
    out = []
    for n in names:
        i = pos.get(n)
        v = row[i].strip() if i is not None and i < len(row) else ""
        try:
            out.append(float(v) if v not in ("", "?") else np.nan)
        except ValueError:
            out.append(np.nan)
    return np.array(out, dtype=float)


def impute(X, med):
    X = np.array(X, dtype=float, copy=True)
    if X.ndim == 1:
        m = np.isnan(X)
        X[m] = med[m]
        return X
    r, c = np.where(np.isnan(X))
    X[r, c] = med[c]
    return X


def engineer(X, names):
    X = np.atleast_2d(X)
    col = {n: i for i, n in enumerate(names)}
    face = [col[n] for n in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY") if n in col]
    gk = [col[n] for n in names if n.startswith("GK")]
    extra = []
    if face:
        F = np.sort(X[:, face], axis=1)[:, ::-1]
        extra += [F[:, 0], F[:, :3].mean(1), F.mean(1)]
    if gk:
        G = X[:, gk]
        extra += [G.mean(1), G.max(1)]
    if face and gk:
        extra += [np.maximum(F[:, :3].mean(1), G.mean(1))]
    outfield = [i for i in range(X.shape[1]) if i not in face + gk]
    if outfield:
        O = np.sort(X[:, outfield], axis=1)[:, ::-1]
        extra += [O[:, :5].mean(1), O[:, :10].mean(1)]
    return np.column_stack([X] + extra) if extra else X


def d2h(ovr, age, lo_o, hi_o, lo_a, hi_a):
    no = np.clip((np.asarray(ovr) - lo_o) / max(hi_o - lo_o, 1e-9), 0, 1)
    na = np.clip((np.asarray(age) - lo_a) / max(hi_a - lo_a, 1e-9), 0, 1)
    return np.sqrt(((1 - no) ** 2 + na ** 2) / 2)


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


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def trees(seed=RNG, n=150):
    return ExtraTreesRegressor(n_estimators=n, random_state=seed, n_jobs=-1)


class BlendModel:
    """Ridge + extra-trees blend, weight chosen by k-fold CV."""

    def fit(self, X, y):
        k = min(10, len(y))
        pr, pt = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in KFold(k, shuffle=True, random_state=RNG).split(X):
            pr[te] = ridge().fit(X[tr], y[tr]).predict(X[te])
            pt[te] = trees(n=100).fit(X[tr], y[tr]).predict(X[te])
        best = (np.inf, 1.0)
        for w in np.linspace(0, 1, 11):
            mae = np.abs(w * pr + (1 - w) * pt - y).mean()
            best = min(best, (mae, w))
        self.mae, self.w = best
        self.r = ridge().fit(X, y)
        self.t = trees().fit(X, y)
        self.lo, self.hi = y.min() - 10, y.max() + 10
        return self

    def predict(self, X):
        X = np.atleast_2d(X)
        p = self.w * self.r.predict(X) + (1 - self.w) * self.t.predict(X)
        return np.clip(p, self.lo, self.hi)


def main():
    # ---------- pool ----------
    ph, prow = read_csv(find_file("scout1000.csv"))
    names = free_names(ph)
    Xp = np.array([row_to_vec(ph, r, names) for r in prow])
    med = np.nanmedian(Xp, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xp = impute(Xp, med)
    Fp = engineer(Xp, names)
    sc = StandardScaler().fit(Fp)
    Sp = sc.transform(Fp)
    n = len(Fp)
    print(f"Pool: {n} players, {Fp.shape[1]} features")

    lab = Labeller()

    # ---------- diverse seeds ----------
    km = KMeans(n_clusters=SEED_N, n_init=4, random_state=RNG).fit(Sp)
    seeds = []
    for c in km.cluster_centers_:
        for j in np.argsort(((Sp - c) ** 2).sum(1)):
            if int(j) not in seeds:
                seeds.append(int(j))
                break
    for j in seeds:
        lab.get(j)
    print(f"Seed labels bought: {len(lab.y)}")

    # ---------- active batches toward "heaven" ----------
    it = 0
    while len(lab.y) < BUDGET:
        it += 1
        idx = np.array(sorted(lab.y))
        Y = np.array([lab.y[i] for i in idx])
        stats = []
        for k in range(2):
            m = trees(seed=RNG + it).fit(Sp[idx], Y[:, k])
            per = np.stack([t.predict(Sp) for t in m.estimators_])
            stats.append((per.mean(0), per.std(0)))
        (mo, so), (ma, sa) = stats
        lo_o, hi_o = min(mo.min(), Y[:, 0].min()), max(mo.max(), Y[:, 0].max())
        lo_a, hi_a = min(ma.min(), Y[:, 1].min()), max(ma.max(), Y[:, 1].max())
        kappa = 1.0 * (1 - len(lab.y) / BUDGET) + 0.2
        score = d2h(mo + kappa * so, ma - kappa * sa, lo_o, hi_o, lo_a, hi_a)
        score[idx] = np.inf
        take = min(BATCH, BUDGET - len(lab.y))
        chosen = [int(j) for j in np.argsort(score)[:take]]
        got = [lab.get(j) for j in chosen]
        print(f"Active iter {it}: labelled {chosen}")
        if any(g is None for g in got):
            break

    idx = np.array(sorted(lab.y))
    Y = np.array([lab.y[i] for i in idx])
    print(f"Labels spent: {spent()} / {BUDGET}; OVR {Y[:,0].min():.0f}-"
          f"{Y[:,0].max():.0f}, Age {Y[:,1].min():.0f}-{Y[:,1].max():.0f}")

    # ---------- final models ----------
    m_ovr = BlendModel().fit(Fp[idx], Y[:, 0])
    m_age = BlendModel().fit(Fp[idx], Y[:, 1])
    print(f"OVR model: ridge weight {m_ovr.w:.1f}, CV MAE {m_ovr.mae:.2f}")
    print(f"Age model: ridge weight {m_age.w:.1f}, CV MAE {m_age.mae:.2f}")

    # ---------- pool reference distribution ----------
    po, pa = m_ovr.predict(Fp), m_age.predict(Fp)
    po[idx], pa[idx] = Y[:, 0], Y[:, 1]
    lo_o, hi_o = np.percentile(po, 1), np.percentile(po, 99)
    lo_a, hi_a = np.percentile(pa, 1), np.percentile(pa, 99)
    pool_d = d2h(po, pa, lo_o, hi_o, lo_a, hi_a)
    base_cut = float(np.quantile(pool_d, TOP_FRAC))
    print(f"Starting cut-off (best {TOP_FRAC:.0%} of pool d2h): {base_cut:.3f}")

    # ---------- stream: one report at a time ----------
    sh, srows = read_csv(find_file("stream_reports.csv"))
    seen_d = []
    flagged = []
    print(f"\nStreaming {len(srows)} reports...")
    print(f"{'row':>4} {'predOVR':>8} {'predAge':>8} {'d2h':>6} {'cut':>6}  decision")
    for r, row in enumerate(srows):
        x = impute(row_to_vec(sh, row, names), med)
        f = engineer(x[None, :], names)
        o = float(m_ovr.predict(f)[0])
        a = float(m_age.predict(f)[0])
        d = float(d2h(o, a, lo_o, hi_o, lo_a, hi_a))
        seen_d.append(d)
        cut = float(np.quantile(np.concatenate([pool_d, seen_d]), TOP_FRAC))
        look = d <= cut
        if look:
            flagged.append(r)
        print(f"{r:>4} {o:>8.1f} {a:>8.1f} {d:>6.3f} {cut:>6.3f}  "
              f"{'LOOK CLOSER' if look else '-'}")

    print(f"\nFlagged {len(flagged)} of {len(srows)} reports for a closer look.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
