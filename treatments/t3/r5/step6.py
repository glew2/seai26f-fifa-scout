"""step6.py - A simple rule of thumb for spotting a future star.

OVR+ and Age- are hidden and must be bought from the label oracle (max 50 rows).
A "future star" is a player who is unusually good for his age: high OVR+ and
low Age-. The rule must use free columns only, with at most 3 conditions of the
form "column <= number" or "column >= number", and all of them must hold.

Plan:
  1. Read the free columns of the 1,000 scout players and add role-aware
     features for the models (best face stat, top-3 mean, goalkeeper mean...).
  2. Spend the 50 labels:
       - 20 labels on a diverse k-means sample,
       - 30 labels in active-learning batches that favour players who may be
         unusually good and young (optimistic score, as in step 1).
  3. Fit a random forest + ridge blend for OVR+ and for Age- and predict both
     for all 1,000 players. Labelled players use their true values.
  4. Goodness = 1 - distance to the ideal point (highest OVR, youngest age),
     as in steps 1 and 4. The top 10% by goodness are the "future stars".
  5. Search for the rule with a beam search over simple conditions. Each
     condition is one raw free column compared to a whole number taken from
     its quantiles. The beam keeps the best rules by F1 score against the star
     group, and every rule must cover at least 3% of the players, so it is not
     tuned to a few cases.
  6. Report precision, recall and F1 on all 1,000 players (with predicted
     stars) and on the 50 labelled players alone (true stars only).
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
N_INIT = 20
BATCH = 5
SEED = 0
STAR_FRAC = 0.10
MIN_COVER = 0.03
MAX_CONDS = 3
BEAM = 15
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


def goodness(ovr, age, lo_o, hi_o, lo_a, hi_a):
    on = (ovr - lo_o) / max(hi_o - lo_o, 1e-9)
    an = (age - lo_a) / max(hi_a - lo_a, 1e-9)
    return 1.0 - np.sqrt(((1 - on) ** 2 + an ** 2) / 2)


def prf(mask, target):
    tp = float(np.sum(mask & target))
    p = tp / max(mask.sum(), 1)
    r = tp / max(target.sum(), 1)
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f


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

    def fit_models(idx):
        yo = np.array([labels[i][0] for i in idx])
        ya = np.array([labels[i][1] for i in idx])
        out = {}
        for key, y in (("o", yo), ("a", ya)):
            rf = RandomForestRegressor(n_estimators=200, random_state=SEED,
                                       min_samples_leaf=2, n_jobs=-1).fit(Xs[idx], y)
            rg = make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(Xs[idx], y)
            out[key] = (rf, rg)
        return out, yo, ya

    def predict(models, Z):
        res = {}
        for key, (rf, rg) in models.items():
            trees = np.stack([t.predict(Z) for t in rf.estimators_])
            res[key] = (0.5 * trees.mean(0) + 0.5 * rg.predict(Z), trees.std(0))
        return res

    # --- Labels: diverse start ---
    km = KMeans(n_clusters=N_INIT, n_init=10, random_state=SEED).fit(Xs)
    for cen in km.cluster_centers_:
        d = ((Xs - cen) ** 2).sum(1)
        for i in np.argsort(d):
            if int(i) not in labels:
                buy(i)
                break
    print(f"Starting sample labelled: {spent()}")

    # --- Active learning toward good young players ---
    while spent() < BUDGET:
        idx = np.array(sorted(labels))
        models, yo, ya = fit_models(idx)
        p = predict(models, Xs)
        mo, so = p["o"]
        ma, sa = p["a"]
        lo_o, hi_o = min(yo.min(), mo.min()), max(yo.max(), mo.max())
        lo_a, hi_a = min(ya.min(), ma.min()), max(ya.max(), ma.max())
        k = 1.0 * (1 - spent() / BUDGET) + 0.3
        acq = goodness(mo + k * so, ma - k * sa, lo_o, hi_o, lo_a, hi_a)
        acq[idx] = -np.inf
        bought = 0
        for i in np.argsort(-acq):
            if bought >= BATCH or spent() >= BUDGET:
                break
            if buy(i):
                bought += 1
        if bought == 0:
            break
        print(f"Labelled so far: {spent()}")
    print(f"Labels used: {spent()} / {BUDGET}")

    # --- Predict for everyone, define future stars ---
    idx = np.array(sorted(labels))
    models, yo, ya = fit_models(idx)
    p = predict(models, Xs)
    po, pa = p["o"][0].copy(), p["a"][0].copy()
    po[idx], pa[idx] = yo, ya
    lo_o, hi_o = min(yo.min(), po.min()), max(yo.max(), po.max())
    lo_a, hi_a = min(ya.min(), pa.min()), max(ya.max(), pa.max())
    g = goodness(po, pa, lo_o, hi_o, lo_a, hi_a)
    cut = float(np.quantile(g, 1 - STAR_FRAC))
    star = g >= cut
    print(f"Future stars: top {STAR_FRAC:.0%} by goodness (>= {cut:.3f}), {int(star.sum())} players")
    print(f"  Their mean OVR {po[star].mean():.1f} (all {po.mean():.1f}), "
          f"mean age {pa[star].mean():.1f} (all {pa.mean():.1f})")

    # --- Candidate conditions ---
    conds, masks = [], []
    for j, nm in enumerate(names):
        vals = np.unique(np.round(np.quantile(X[:, j], np.linspace(0.05, 0.95, 19))))
        for t in vals:
            t = int(t)
            for op in (">=", "<="):
                m = X[:, j] >= t if op == ">=" else X[:, j] <= t
                if MIN_COVER * n <= m.sum() < n:
                    conds.append((j, op, t))
                    masks.append(m)
    M = np.array(masks)
    print(f"Searching {len(conds)} candidate conditions (beam width {BEAM}, up to {MAX_CONDS}).")

    def f1_all(mask_rows):
        tp = (mask_rows & star).sum(1).astype(float)
        cov = mask_rows.sum(1).astype(float)
        pr = tp / np.maximum(cov, 1)
        rc = tp / max(star.sum(), 1)
        f = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0)
        return np.where(cov >= MIN_COVER * n, f, -1.0)

    beam = [((), np.ones(n, dtype=bool), -1.0)]
    best = beam[0]
    for depth in range(MAX_CONDS):
        cand = []
        for rule, mask, _ in beam:
            used = {conds[c][0] for c in rule}
            newm = M & mask
            sc = f1_all(newm)
            for ci in np.argsort(-sc)[:BEAM * 3]:
                if sc[ci] <= 0 or conds[ci][0] in used:
                    continue
                cand.append((tuple(sorted(rule + (int(ci),))), newm[ci], float(sc[ci])))
        seen, nb = set(), []
        for item in sorted(cand, key=lambda t: -t[2]):
            if item[0] in seen:
                continue
            seen.add(item[0])
            nb.append(item)
            if len(nb) >= BEAM:
                break
        if not nb:
            break
        beam = nb
        # Only accept an extra condition if it clearly helps (simplicity first).
        if nb[0][2] > best[2] + 0.01:
            best = nb[0]
        print(f"  best with {depth + 1} condition(s): F1 = {nb[0][2]:.3f}")

    rule_idx, rmask, rf1 = best
    rule = [[names[conds[c][0]], conds[c][1], conds[c][2]] for c in rule_idx]
    print("\nRule of thumb - a future star if ALL of these hold:")
    for nm, op, t in rule:
        print(f"  {nm} {op} {t}")

    p_, r_, f_ = prf(rmask, star)
    print(f"\nOn all {n} players (predicted stars): flags {int(rmask.sum())}, "
          f"precision {p_:.2f}, recall {r_:.2f}, F1 {f_:.2f}")
    base = star.mean()
    print(f"  Base rate of stars: {base:.2f} -> lift {p_ / max(base, 1e-9):.1f}x")
    lm, ls = rmask[idx], star[idx]
    p2, r2, f2 = prf(lm, ls)
    print(f"On the {len(idx)} labelled players (true values): flags {int(lm.sum())}, "
          f"stars {int(ls.sum())}, precision {p2:.2f}, recall {r2:.2f}")
    if lm.sum() > 0:
        print(f"  Flagged labelled players: mean OVR {yo[lm].mean():.1f}, mean age {ya[lm].mean():.1f}"
              f" (all labelled: {yo.mean():.1f}, {ya.mean():.1f})")

    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
