"""
step6.py - "Give me a simple rule of thumb for spotting a future star"

Approach:
  1. Read the free columns for all 1,000 players. OVR+ and Age- are hidden.
  2. Spend the 50 labels in two parts:
       - 25 on a diverse seed set (pool player nearest each k-means centre),
       - 25 in active batches of 5. Tree ensembles score unlabelled players
         by an optimistic (UCB) "distance to heaven" (high OVR, low age).
         The most promising players get labelled, so the star end of the
         pool is well covered.
  3. Fit models for OVR and Age (ridge + extra-trees average). Predict both
     for the whole pool, using true labels where we bought them. A "future
     star" is a player in the best 10% of the pool by distance to heaven.
  4. Search for a hand-usable rule: at most 3 conditions, all must hold.
     Each condition is one free column compared with a whole number by
     <= or >=. Candidate thresholds come from the pool's percentiles.
     Beam search scores rules by F0.5, so precision counts more than
     recall, and a rule must cover at least 2% of the pool. A longer rule
     is kept only if it beats the shorter one by a clear margin.
  5. Report how the rule does on the pool (precision, recall, lift) and
     check it against the bought true labels.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

BUDGET = 50
SEED_N = 25
BATCH = 5
RNG = 42
STAR_FRAC = 0.10
MIN_COV = 0.02
BEAM = 12
BETA = 0.5
MAX_COND = 3
GAIN = 0.01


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


def fbeta(tp, cov, npos):
    tp = np.asarray(tp, dtype=float)
    cov = np.asarray(cov, dtype=float)
    prec = np.where(cov > 0, tp / np.maximum(cov, 1), 0.0)
    rec = tp / max(npos, 1)
    b2 = BETA ** 2
    den = b2 * prec + rec
    return np.where(den > 0, (1 + b2) * prec * rec / np.where(den > 0, den, 1), 0.0)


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

    # ---- active batches toward heaven ----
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

    # ---- predict OVR and Age for the pool ----
    preds = []
    for k in range(2):
        r = make_pipeline(StandardScaler(),
                          RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(X[idx], Y[:, k])
        t = ExtraTreesRegressor(n_estimators=300, random_state=RNG,
                                n_jobs=-1).fit(X[idx], Y[:, k])
        p = 0.5 * r.predict(X) + 0.5 * t.predict(X)
        p = np.clip(p, Y[:, k].min() - 10, Y[:, k].max() + 10)
        p[idx] = Y[:, k]
        preds.append(p)
    po, pa = preds
    lo_o, hi_o = np.percentile(po, 1), np.percentile(po, 99)
    lo_a, hi_a = np.percentile(pa, 1), np.percentile(pa, 99)
    dist = d2h(po, pa, lo_o, hi_o, lo_a, hi_a)
    star_cut = np.quantile(dist, STAR_FRAC)
    star = dist <= star_cut
    npos = int(star.sum())
    print(f"Future stars (best {STAR_FRAC:.0%} of pool by d2h <= {star_cut:.3f}): "
          f"{npos} players; mean OVR {po[star].mean():.1f}, "
          f"mean age {pa[star].mean():.1f}")

    # ---- candidate conditions ----
    conds, cols = [], []
    for j in range(X.shape[1]):
        ths = sorted(set(int(round(v)) for v in
                         np.percentile(X[:, j], np.arange(5, 96, 5))))
        for th in ths:
            for op in (">=", "<="):
                m = X[:, j] >= th if op == ">=" else X[:, j] <= th
                cov = m.sum()
                if 0 < cov < n:
                    conds.append((j, op, th))
                    cols.append(m)
    M = np.column_stack(cols)
    min_cov = max(int(MIN_COV * n), 5)
    print(f"Searching {len(conds)} candidate conditions "
          f"(rules up to {MAX_COND} conditions, coverage >= {min_cov})")

    def score_ext(base):
        Mb = M & base[:, None]
        cov = Mb.sum(0)
        tp = Mb[star].sum(0)
        s = fbeta(tp, cov, npos)
        s[cov < min_cov] = -1.0
        return s

    beam = [((), np.ones(n, dtype=bool))]
    best_by_len = {}
    for depth in range(1, MAX_COND + 1):
        cand = []
        for rule, mask in beam:
            s = score_ext(mask)
            used = {conds[c][0] for c in rule}
            for c in np.argsort(-s)[:BEAM * 3]:
                if s[c] < 0 or conds[c][0] in used:
                    continue
                cand.append((float(s[c]), tuple(sorted(rule + (int(c),))),
                             mask & M[:, c]))
        seen, nb = set(), []
        for s, rule, mask in sorted(cand, key=lambda z: -z[0]):
            if rule in seen:
                continue
            seen.add(rule)
            nb.append((s, rule, mask))
            if len(nb) >= BEAM:
                break
        if not nb:
            break
        best_by_len[depth] = nb[0]
        beam = [(r, m) for _, r, m in nb]

    best = None
    for depth in sorted(best_by_len):
        s, rule, mask = best_by_len[depth]
        print(f"  best {depth}-condition rule: F0.5 = {s:.3f}")
        if best is None or s > best[0] + GAIN:
            best = (s, rule, mask)
    s, rule, mask = best
    rule_out = [[names[conds[c][0]], conds[c][1], conds[c][2]] for c in rule]

    # ---- report ----
    cov = int(mask.sum())
    tp = int((mask & star).sum())
    prec = tp / max(cov, 1)
    rec = tp / max(npos, 1)
    print("\nRule of thumb - a player is a likely future star if ALL hold:")
    for nm, op, th in rule_out:
        print(f"  {nm} {op} {th}")
    print(f"On the pool: flags {cov} players, {tp} are stars -> precision "
          f"{prec:.0%} (base rate {npos / n:.0%}, lift {prec / (npos / n):.1f}x), "
          f"recall {rec:.0%}")
    print(f"Flagged players: mean OVR {po[mask].mean():.1f}, mean age "
          f"{pa[mask].mean():.1f} (pool: {po.mean():.1f}, {pa.mean():.1f})")

    lm = mask[idx]
    ls = star[idx]
    print(f"Check on bought labels: rule flags {int(lm.sum())} of {len(idx)} "
          f"labelled players; {int((lm & ls).sum())} of them are true stars "
          f"(labelled stars: {int(ls.sum())})")
    if lm.any():
        print(f"  flagged labelled: true mean OVR {Y[lm,0].mean():.1f}, "
              f"age {Y[lm,1].mean():.1f}; others: OVR {Y[~lm,0].mean():.1f}, "
              f"age {Y[~lm,1].mean():.1f}")

    print(json.dumps({"rule": rule_out}))


if __name__ == "__main__":
    main()
