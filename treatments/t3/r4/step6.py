"""step6.py - A simple rule of thumb for spotting a future star.

"Future star" means the same as in steps 1 and 4: a player who is good (high OVR+)
and young (low Age-). Score = z(OVR) - z(Age). The top 20% by score are stars.

Approach (label budget: 50 players):
  1. Read the free columns, add position-agnostic features, and standardise them.
     The extra features help the models only. The rule itself uses raw free columns.
  2. Choose labels in two stages:
       - 30 diverse seeds: the pool player nearest each k-means centre.
       - 20 active-learning picks among likely stars (optimistic score), so the
         star class is well represented.
  3. Fit ridge + random-forest models (averaged) for OVR+ and Age-. Predict a score
     for all 1,000 players and use the true score for labelled players. Players in
     the top 20% are the "star" targets.
  4. Rule search: run a beam search over rules of 1 to 3 conditions. Each condition
     is one raw free column compared with an integer threshold (<= or >=), taken
     from that column's quantiles. Rules are ranked by F1 for the star class on all
     1,000 players.
  5. Report how the rule does on the pool targets and on the 50 truly labelled players.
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
SEED_N = 30
BATCH = 5
RNG = 0
STAR_Q = 80          # top 20% by score = star
MAX_CONDS = 3
BEAM = 12
QUANTS = list(range(5, 100, 5))
MIN_SUPPORT = 10     # a rule must match at least this many pool players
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


def fit_models(Ps):
    idx = np.array(sorted(labels))
    yo = np.array([labels[i]["OVR+"] for i in idx], dtype=float)
    ya = np.array([labels[i]["Age-"] for i in idx], dtype=float)
    return Model().fit(Ps[idx], yo), Model().fit(Ps[idx], ya), idx, yo, ya


def f1(pred, target):
    tp = np.sum(pred & target)
    if tp == 0:
        return 0.0
    p = tp / pred.sum()
    r = tp / target.sum()
    return 2 * p * r / (p + r)


def apply_rule(rule, X):
    m = np.ones(len(X), dtype=bool)
    for k, op, t in rule:
        m &= (X[:, k] >= t) if op == ">=" else (X[:, k] <= t)
    return m


def search_rule(X, target, feats):
    cands = []
    for k in range(X.shape[1]):
        ths = sorted(set(int(round(v)) for v in np.percentile(X[:, k], QUANTS)))
        for t in ths:
            cands.append((k, ">=", t))
            cands.append((k, "<=", t))
    cand_masks = [apply_rule([c], X) for c in cands]

    beam = [((), np.ones(len(X), dtype=bool), 0.0)]
    best = beam[0]
    for _ in range(MAX_CONDS):
        nxt = {}
        for rule, mask, sc in beam:
            used = {c[0] for c in rule}
            for c, cm in zip(cands, cand_masks):
                if c[0] in used:
                    continue
                m = mask & cm
                if m.sum() < MIN_SUPPORT:
                    continue
                s = f1(m, target)
                if s <= sc + 1e-9:
                    continue  # each condition must earn its place
                key = tuple(sorted(rule + (c,)))
                if key not in nxt or nxt[key][2] < s:
                    nxt[key] = (key, m, s)
        if not nxt:
            break
        beam = sorted(nxt.values(), key=lambda b: (-b[2], len(b[0])))[:BEAM]
        if beam[0][2] > best[2] + 1e-9:
            best = beam[0]
    return list(best[0]), best[2]


def stats(pred, target):
    tp = int(np.sum(pred & target))
    prec = tp / pred.sum() if pred.sum() else 0.0
    rec = tp / target.sum() if target.sum() else 0.0
    return int(pred.sum()), tp, prec, rec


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

    # 2. Active learning toward likely stars.
    while spent() < BUDGET:
        mo, ma, idx, yo, ya = fit_models(Ps)
        so_, sa_ = max(yo.std(), 1e-9), max(ya.std(), 1e-9)
        po, uo = mo.predict(Ps, with_std=True)
        pa, ua = ma.predict(Ps, with_std=True)
        ucb = (po + 0.5 * uo - yo.mean()) / so_ - (pa - 0.5 * ua - ya.mean()) / sa_
        order = [int(j) for j in np.argsort(-ucb) if int(j) not in labels]
        got = 0
        for j in order[:min(BATCH, BUDGET - spent())]:
            if buy(j):
                got += 1
        if got == 0:
            break
    print(f"Labels bought: {spent()} / {BUDGET}")

    # 3. Star targets.
    mo, ma, idx, yo, ya = fit_models(Ps)
    po, pa = mo.predict(Ps), ma.predict(Ps)
    po[idx], pa[idx] = yo, ya
    mu_o, sd_o = yo.mean(), max(yo.std(), 1e-9)
    mu_a, sd_a = ya.mean(), max(ya.std(), 1e-9)
    score = (po - mu_o) / sd_o - (pa - mu_a) / sd_a
    thr = np.percentile(score, STAR_Q)
    star = score >= thr
    print(f"Star = top {100 - STAR_Q}% by z(OVR) - z(Age): {int(star.sum())} pool players "
          f"(mean OVR {po[star].mean():.1f}, mean age {pa[star].mean():.1f})")

    # 4. Rule search on raw free columns.
    rule, best_f1 = search_rule(X, star, feats)
    if not rule:  # fallback: a single best condition is always available
        rule = [(0, ">=", int(round(np.percentile(X[:, 0], 80))))]
    rule = sorted(rule, key=lambda c: feats[c[0]])
    m = apply_rule(rule, X)

    print("\nRule of thumb: a player is a likely future star if ALL hold:")
    for k, op, t in rule:
        print(f"  {feats[k]} {op} {t}")

    cnt, tp, p, r = stats(m, star)
    base = star.mean()
    print(f"\nOn the 1,000-player pool (model-based targets): matches {cnt}, "
          f"stars caught {tp}/{int(star.sum())}")
    print(f"  precision {p:.2f} (base rate {base:.2f}), recall {r:.2f}, F1 {best_f1:.2f}")

    lm = m[idx]
    lstar = star[idx]
    cnt_l, tp_l, p_l, r_l = stats(lm, lstar)
    print(f"On the {len(idx)} truly labelled players: matches {cnt_l}, "
          f"precision {p_l:.2f}, recall {r_l:.2f} (stars among them: {int(lstar.sum())})")
    if lm.any():
        print(f"  Labelled matches: mean OVR {yo[lm].mean():.1f}, mean age {ya[lm].mean():.1f}")
    if (~lm).any():
        print(f"  Labelled non-matches: mean OVR {yo[~lm].mean():.1f}, "
              f"mean age {ya[~lm].mean():.1f}")

    out = [[feats[k], op, int(t)] for k, op, t in rule]
    print(json.dumps({"rule": out}))


if __name__ == "__main__":
    main()
