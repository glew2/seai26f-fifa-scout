"""Step 6: a simple rule of thumb for spotting a future star.

"Future star" means the same as in steps 1 and 4: a player who is unusually
good for his age. The score is z(OVR) - z(Age), and a star is a player in the
top 10% of that score.

Approach:
1. Read the free columns for all 1,000 players.
2. Spend the 50-label budget in two parts.
   - 20 labels go to a spread-out farthest-point sample.
   - 30 labels go to active batches near the top of the predicted star score,
     with an uncertainty bonus. This puts labels where stars are likely to be.
3. Fit a ridge + extra-trees blend for OVR+ and for Age-. Use them to estimate
   the star score for every pool player. Where a player was labelled, use his
   true values instead.
4. Call the top 10% of scores "stars". Beam-search for a rule of at most
   3 conditions. Each condition is one free column compared to a whole number
   with >= or <=. The search maximizes F1 for picking out stars.
5. Drop any condition that does not help, then print how the rule does:
   - on the whole pool (against the estimated stars)
   - on the labelled players (against their true scores)
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_INIT = 20
BATCH = 5
SEED = 0
STAR_PCT = 90.0
MAX_COND = 3
BEAM = 12
MIN_SUPPORT = 10
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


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


def trees():
    return ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2,
                               random_state=SEED, n_jobs=-1)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def f1(mask, star):
    tp = np.sum(mask & star)
    if tp == 0:
        return 0.0, 0.0, 0.0
    prec = tp / mask.sum()
    rec = tp / star.sum()
    return 2 * prec * rec / (prec + rec), prec, rec


def rule_mask(rule, X, feats):
    m = np.ones(len(X), dtype=bool)
    for name, op, thr in rule:
        col = X[:, feats.index(name)]
        m &= (col >= thr) if op == ">=" else (col <= thr)
    return m


def main():
    feats, X = load(PATH)
    n = len(X)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    print(f"Loaded {n} players, {len(feats)} free columns.")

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

    # Part 1: spread-out sample.
    mcols = [feats.index(c) for c in MAIN if c in feats]
    start = int(np.argmax(X[:, mcols].mean(1))) if mcols else 0
    for i in farthest_points(Z, N_INIT, start):
        if not buy(i):
            break
    print(f"Diverse sample labelled: {len(labels)}")

    # Part 2: active batches near the top of the star score.
    while len(labels) < BUDGET and spent() < BUDGET:
        idx = np.array(sorted(labels))
        preds = []
        for k in (0, 1):
            y = np.array([labels[i][k] for i in idx])
            m = trees().fit(Z[idx], y)
            pt = np.stack([t.predict(Z) for t in m.estimators_])
            preds.append((pt.mean(0), pt.std(0)))
        (mo, so), (ma, sa) = preds
        acq = ((mo + so - mo.mean()) / (mo.std() or 1.0)
               - (ma - sa - ma.mean()) / (ma.std() or 1.0))
        acq[list(labels)] = -np.inf
        take = min(BATCH, BUDGET - len(labels))
        got = sum(1 for i in np.argsort(-acq)[:take] if buy(i))
        if got == 0:
            break
    print(f"Labelled {len(labels)} players (oracle spent {spent()}).")

    # Estimate the star score for the whole pool.
    idx = np.array(sorted(labels))
    est = []
    for k in (0, 1):
        y = np.array([labels[i][k] for i in idx])
        p = 0.5 * (ridge().fit(Z[idx], y).predict(Z) + trees().fit(Z[idx], y).predict(Z))
        p = np.clip(p, y.min() - 10, y.max() + 10)
        p[idx] = y
        est.append(p)
    po, pa = est
    score = (po - po.mean()) / (po.std() or 1.0) - (pa - pa.mean()) / (pa.std() or 1.0)
    cut = np.percentile(score, STAR_PCT)
    star = score >= cut
    print(f"Stars = top {100 - STAR_PCT:.0f}% of the (estimated/true) score: "
          f"{int(star.sum())} players.")

    # Candidate conditions: whole-number thresholds at pool percentiles.
    cands = []
    for c, name in enumerate(feats):
        thrs = sorted(set(int(round(v)) for v in np.percentile(X[:, c], np.arange(5, 96, 5))))
        for t in thrs:
            for op in (">=", "<="):
                m = (X[:, c] >= t) if op == ">=" else (X[:, c] <= t)
                if MIN_SUPPORT <= m.sum() < n:
                    cands.append(((name, op, t), m))
    cmat = np.array([m for _, m in cands])
    print(f"Searching {len(cands)} candidate conditions, up to {MAX_COND} per rule.")

    # Beam search on F1.
    beam = [([], np.ones(n, dtype=bool))]
    best_rule, best_f = [], 0.0
    for depth in range(MAX_COND):
        new = []
        for rule, mask in beam:
            used = {r[0] for r in rule}
            comb = cmat & mask
            tp = (comb & star).sum(1)
            sup = comb.sum(1)
            prec = np.where(sup > 0, tp / np.maximum(sup, 1), 0)
            rec = tp / star.sum()
            fs = np.where(tp > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
            fs[sup < MIN_SUPPORT] = 0
            for j in np.argsort(-fs)[:BEAM * 3]:
                cond = cands[j][0]
                if cond[0] in used or fs[j] <= 0:
                    continue
                new.append((fs[j], rule + [cond], comb[j]))
        if not new:
            break
        new.sort(key=lambda t: -t[0])
        seen, beam = set(), []
        for fs, rule, mask in new:
            key = tuple(sorted(rule))
            if key in seen:
                continue
            seen.add(key)
            beam.append((rule, mask))
            if fs > best_f + 1e-9:
                best_f, best_rule = fs, rule
            if len(beam) >= BEAM:
                break

    # Drop conditions that do not help.
    changed = True
    while changed and len(best_rule) > 1:
        changed = False
        for k in range(len(best_rule)):
            r2 = best_rule[:k] + best_rule[k + 1:]
            if f1(rule_mask(r2, X, feats), star)[0] >= best_f - 1e-9:
                best_rule, best_f, changed = r2, f1(rule_mask(r2, X, feats), star)[0], True
                break

    m = rule_mask(best_rule, X, feats)
    fs, prec, rec = f1(m, star)
    print("\nRule of thumb - a player is a future star if ALL of these hold:")
    for name, op, t in best_rule:
        print(f"  {name} {op} {t}")
    print(f"\nOn the pool: flags {int(m.sum())} players; precision {prec:.2f}, "
          f"recall {rec:.2f}, F1 {fs:.2f} (base rate {star.mean():.2f}).")

    ml = m[idx]
    tstar = star[idx]
    tp = int(np.sum(ml & tstar))
    print(f"On labelled players (true values): flagged {int(ml.sum())}, "
          f"of which {tp} are true stars; rule catches {tp} of {int(tstar.sum())} "
          f"labelled stars.")
    if ml.any():
        print(f"  Flagged labelled players: mean OVR {po[idx][ml].mean():.1f}, "
              f"mean age {pa[idx][ml].mean():.1f}; others: mean OVR "
              f"{po[idx][~ml].mean():.1f}, mean age {pa[idx][~ml].mean():.1f}")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"rule": [[a, b, int(c)] for a, b, c in best_rule]}))


if __name__ == "__main__":
    main()
