"""Step 6: a simple rule of thumb for spotting a future star.

Approach:
  * A "future star" means a player who is both highly rated (OVR+) and young
    (Age-). We score this with distance-to-heaven (d2h) on normalised goals.
    The stars are the best STAR_FRAC of the pool by d2h.
  * Goals cost labels, so we spend the 50-label budget in two parts:
      - 30 labels on a diverse k-means sample of the free stats;
      - 20 labels chosen actively near the star region (good and uncertain).
        The rule's edge is decided there, so that is where accuracy matters.
  * Ridge + RandomForest surrogates predict OVR and Age for the whole pool.
    True labels replace predictions where we have them. This gives every
    pool player a star / not-star tag.
  * Rule search: a beam search over conjunctions of at most 3 conditions.
    Each condition is "free column <= or >= an integer", with thresholds
    taken from pool quantiles so they are easy to apply by hand. A rule may
    use each column only once. We score rules by F0.5, which favours
    precision: a flagged player should usually be a real prospect. Labelled
    rows count more. A rule must cover at least MIN_COVER players. A shorter
    rule wins unless a longer one is clearly better.
  * We then check the chosen rule against the true labels we bought.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = "../../../data/scout1000.csv"
BUDGET = 50
N_INIT = 30
BATCH = 5
SEED = 6
STAR_FRAC = 0.15
MAX_CONDS = 3
BEAM = 12
MIN_COVER = 15
LABEL_WEIGHT = 3.0
BETA = 0.5
SIMPLER_MARGIN = 0.02


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = []
    for r in rows[1:]:
        if not r or all(not v.strip() for v in r):
            continue
        vals = []
        for v in r:
            try:
                vals.append(float(v.strip()))
            except ValueError:
                vals.append(float("nan"))
        vals += [float("nan")] * (len(header) - len(vals))
        data.append(vals[:len(header)])
    return header, np.array(data, dtype=float)


header, D = load(DATA)
goal_cols = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
feat_names = [h for i, h in enumerate(header) if i not in goal_cols]
X = D[:, [header.index(h) for h in feat_names]]
col_mean = np.nanmean(X, axis=0)
col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
X = np.where(np.isnan(X), col_mean, X)
Z = np.nan_to_num(StandardScaler().fit_transform(X))
n, p = X.shape

labels = {}


def buy(i):
    i = int(i)
    if i in labels:
        return True
    if len(labels) >= BUDGET:
        return False
    try:
        y = label(i)
    except BudgetSpent:
        return False
    labels[i] = (float(y["OVR+"]), float(y["Age-"]))
    return True


def d2h(ovr, age, b):
    lo_o, hi_o, lo_a, hi_a = b
    no = np.clip((ovr - lo_o) / (hi_o - lo_o + 1e-9), 0, 1)
    na = np.clip((age - lo_a) / (hi_a - lo_a + 1e-9), 0, 1)
    return np.sqrt(((1 - no) ** 2 + na ** 2) / 2)


# ---- 1) diverse initial sample ----
km = KMeans(n_clusters=N_INIT, n_init=5, random_state=SEED).fit(Z)
for c in km.cluster_centers_:
    for j in np.argsort(((Z - c) ** 2).sum(1)):
        if int(j) not in labels:
            buy(j)
            break

# ---- 2) active sampling near the star region ----
it = 0
while len(labels) < BUDGET:
    idx = np.array(sorted(labels))
    Y = np.array([labels[i] for i in idx])
    mu, sd = [], []
    for k in range(2):
        rf = RandomForestRegressor(n_estimators=120, random_state=SEED + it, n_jobs=-1)
        rf.fit(Z[idx], Y[:, k])
        pt = np.stack([t.predict(Z) for t in rf.estimators_])
        mu.append(pt.mean(0))
        sd.append(pt.std(0))
    b = (min(mu[0].min(), Y[:, 0].min()), max(mu[0].max(), Y[:, 0].max()),
         min(mu[1].min(), Y[:, 1].min()), max(mu[1].max(), Y[:, 1].max()))
    score = d2h(mu[0] + 0.7 * sd[0], mu[1] - 0.7 * sd[1], b)
    taken = 0
    for j in np.argsort(score):
        if int(j) in labels:
            continue
        if not buy(j):
            break
        taken += 1
        if taken >= BATCH or len(labels) >= BUDGET:
            break
    it += 1
    if taken == 0:
        break

idx = np.array(sorted(labels))
Y = np.array([labels[i] for i in idx])
print(f"Labelled {spent()} players (budget {BUDGET}); "
      f"OVR {Y[:, 0].min():.0f}-{Y[:, 0].max():.0f}, Age {Y[:, 1].min():.0f}-{Y[:, 1].max():.0f}.")

# ---- 3) surrogate goals for the whole pool ----
preds = []
for k in range(2):
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
    rf = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
    ridge.fit(X[idx], Y[:, k])
    rf.fit(X[idx], Y[:, k])
    preds.append(0.5 * ridge.predict(X) + 0.5 * rf.predict(X))
po, pa = preds
po[idx], pa[idx] = Y[:, 0], Y[:, 1]
bounds = (np.percentile(po, 1), np.percentile(po, 99),
          np.percentile(pa, 1), np.percentile(pa, 99))
score_all = d2h(po, pa, bounds)
star_cut = np.quantile(score_all, STAR_FRAC)
star = score_all <= star_cut
w = np.ones(n)
w[idx] = LABEL_WEIGHT
print(f"Future stars: best {STAR_FRAC:.0%} by d2h (<= {star_cut:.3f}); "
      f"{star.sum()} pool players, mean OVR~{po[star].mean():.1f}, "
      f"mean Age~{pa[star].mean():.1f} (pool: {po.mean():.1f}, {pa.mean():.1f}).")

# ---- 4) candidate conditions ----
conds = []  # (feature index, op, threshold, mask)
for j in range(p):
    vals = X[:, j]
    ths = sorted(set(int(round(v)) for v in np.percentile(vals, np.arange(5, 96, 5))))
    for t in ths:
        for op in (">=", "<="):
            m = vals >= t if op == ">=" else vals <= t
            if MIN_COVER <= m.sum() < n:
                conds.append((j, op, t, m))
print(f"Searching {len(conds)} candidate conditions, up to {MAX_CONDS} per rule.")

b2 = BETA ** 2
tot_pos = float((w * star).sum())


def fscore(m):
    if m.sum() < MIN_COVER:
        return -1.0
    tp = float((w * (m & star)).sum())
    fp = float((w * (m & ~star)).sum())
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / tot_pos
    return (1 + b2) * prec * rec / (b2 * prec + rec)


# ---- 5) beam search ----
best_by_len = {}
beam = [((), np.ones(n, dtype=bool))]
for depth in range(1, MAX_CONDS + 1):
    cand = {}
    for rule, mask in beam:
        used = {conds[c][0] for c in rule}
        for ci, (j, op, t, m) in enumerate(conds):
            if j in used:
                continue
            key = tuple(sorted(rule + (ci,)))
            if key in cand:
                continue
            nm = mask & m
            s = fscore(nm)
            if s > 0:
                cand[key] = (s, nm)
    if not cand:
        break
    ranked = sorted(cand.items(), key=lambda kv: -kv[1][0])[:BEAM]
    beam = [(k, v[1]) for k, v in ranked]
    best_by_len[depth] = (ranked[0][0], ranked[0][1][0], ranked[0][1][1])

chosen = None
for L in sorted(best_by_len):
    rule, s, mask = best_by_len[L]
    print(f"  best {L}-condition rule: F{BETA} = {s:.3f}")
    if chosen is None or s > chosen[1] + SIMPLER_MARGIN:
        chosen = (rule, s, mask)

rule, s, mask = chosen
rule_out = [[feat_names[conds[c][0]], conds[c][1], int(conds[c][2])] for c in rule]

# ---- 6) report ----
print("\nRule of thumb - flag a player as a future star if ALL hold:")
for f, op, t in rule_out:
    print(f"  {f} {op} {t}")
cover = int(mask.sum())
prec = float(star[mask].mean())
rec = float(star[mask].sum() / max(1, star.sum()))
print(f"\nOn the pool (surrogate + true labels): flags {cover} players, "
      f"{prec:.0%} are stars (base rate {star.mean():.0%}), catches {rec:.0%} of stars.")
print(f"Flagged players: mean OVR~{po[mask].mean():.1f}, mean Age~{pa[mask].mean():.1f}; "
      f"others: OVR~{po[~mask].mean():.1f}, Age~{pa[~mask].mean():.1f}.")
lm = mask[idx]
ls = star[idx]
if lm.any():
    print(f"Check on the {len(idx)} truly labelled players: rule flags {lm.sum()}, "
          f"{ls[lm].sum()} are true stars; true OVR {Y[lm, 0].mean():.1f} vs "
          f"{Y[~lm, 0].mean() if (~lm).any() else float('nan'):.1f}, true Age "
          f"{Y[lm, 1].mean():.1f} vs {Y[~lm, 1].mean() if (~lm).any() else float('nan'):.1f}.")
else:
    print("Check on labelled players: the rule flags none of them.")
print(json.dumps({"rule": rule_out}))
