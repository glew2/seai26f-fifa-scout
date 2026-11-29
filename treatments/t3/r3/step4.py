"""Step 4: flag new scouting reports worth a closer look, one report at a time.

"Worth a closer look" means the same thing as in step 1: a player who is
unusually good for his age. The score is z(OVR) - z(Age), so a player has to be
both strong and young.

Approach:
1. Read the free columns of the 1,000 pool players. Add the step 2 extra
   features: best main rating, top-3 mean, GK mean, GK-outfield gap, and so on.
2. Spend the 50-label budget in two phases.
   - First, a spread-out farthest-point sample, so the models see the whole range.
   - Then, small active batches near the top of the predicted score, with an
     uncertainty bonus. This puts labels where the flag decision is made.
3. For OVR+ and Age-, compare extra trees, ridge and a blend by 5-fold CV.
   Keep the best model for each goal and refit it on all labels.
4. Turn predictions into a score using the pool's predicted mean and spread.
   These are fixed before the stream starts.
5. Read stream_reports.csv one row at a time, in file order. Flag a report at
   once if its predicted score reaches the 90th percentile of the reference
   scores. The reference is the pool predictions plus the stream reports seen
   so far. No later report is ever used for an earlier decision.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

POOL_PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
BUDGET = 50
N_INIT = 20
BATCH = 5
SEED = 0
FLAG_PCT = 90.0
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


def num(s):
    try:
        return float(str(s).strip())
    except ValueError:
        return np.nan


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return [h.strip() for h in rows[0]], rows[1:]


def row_vec(header, row, feats):
    pos = {h: i for i, h in enumerate(header)}
    v = np.full(len(feats), np.nan)
    for c, name in enumerate(feats):
        i = pos.get(name)
        if i is not None and i < len(row):
            v[c] = num(row[i])
    return v


def engineer(X, feats):
    idx = {f: i for i, f in enumerate(feats)}
    extra = []
    m = [idx[c] for c in MAIN if c in idx]
    g = [idx[c] for c in GK if c in idx]
    if m:
        M = X[:, m]
        srt = np.sort(M, axis=1)[:, ::-1]
        extra += [M.max(1), srt[:, :3].mean(1), M.mean(1)]
    if g:
        G = X[:, g]
        extra += [G.mean(1)]
        if m:
            extra += [G.mean(1) - X[:, m].mean(1)]
    srt_all = np.sort(X, axis=1)[:, ::-1]
    extra += [srt_all[:, :10].mean(1)]
    return np.column_stack([X] + extra)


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


def main():
    ph, prow = read(POOL_PATH)
    feats = [h for h in ph if not (h.endswith("+") or h.endswith("-"))]
    Xp = np.array([row_vec(ph, r, feats) for r in prow])
    med = np.nanmedian(Xp, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    bad = np.isnan(Xp)
    Xp[bad] = np.take(med, np.where(bad)[1])
    n = len(Xp)

    Fp = engineer(Xp, feats)
    mu, sd = Fp.mean(0), Fp.std(0)
    sd[sd == 0] = 1.0
    Zp = (Fp - mu) / sd
    print(f"Pool: {n} players, {len(feats)} free features "
          f"({Fp.shape[1]} with extras).")

    labels = {}

    def buy(i):
        if i in labels:
            return True
        try:
            r = label(int(i))
        except BudgetSpent:
            return False
        labels[int(i)] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # Phase 1: spread-out sample.
    mcols = [feats.index(c) for c in MAIN if c in feats]
    start = int(np.argmax(Xp[:, mcols].mean(1))) if mcols else 0
    for i in farthest_points(Zp, N_INIT, start):
        if not buy(i):
            break
    print(f"Diverse sample labelled: {len(labels)}")

    # Phase 2: active batches near the top of the predicted score.
    rnd = 0
    while len(labels) < BUDGET and spent() < BUDGET:
        rnd += 1
        idx = np.array(sorted(labels))
        preds = []
        for k in (0, 1):
            y = np.array([labels[i][k] for i in idx])
            m = trees().fit(Zp[idx], y)
            pt = np.stack([t.predict(Zp) for t in m.estimators_])
            preds.append((pt.mean(0), pt.std(0)))
        (mo, so), (ma, sa) = preds
        kappa = 1.0 if len(labels) < 40 else 0.5
        acq = ((mo + kappa * so - mo.mean()) / (mo.std() or 1.0)
               - (ma - kappa * sa - ma.mean()) / (ma.std() or 1.0))
        acq[list(labels)] = -np.inf
        take = min(BATCH, BUDGET - len(labels))
        got = sum(1 for i in np.argsort(-acq)[:take] if buy(int(i)))
        print(f"Active round {rnd}: +{got} (total {len(labels)}, oracle spent {spent()})")
        if got == 0:
            break

    # Final models: choose the best per goal by 5-fold CV.
    idx = np.array(sorted(labels))
    Xtr = Zp[idx]
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    final = []
    for k, name in ((0, "OVR+"), (1, "Age-")):
        y = np.array([labels[i][k] for i in idx])
        pr = cross_val_predict(ridge(), Xtr, y, cv=cv)
        pt = cross_val_predict(trees(), Xtr, y, cv=cv)
        maes = {"ridge": np.mean(np.abs(pr - y)), "trees": np.mean(np.abs(pt - y)),
                "blend": np.mean(np.abs(0.5 * (pr + pt) - y))}
        best = min(maes, key=maes.get)
        print(f"{name}: CV MAE ridge {maes['ridge']:.2f}, trees {maes['trees']:.2f}, "
              f"blend {maes['blend']:.2f} -> {best}")
        r_m = ridge().fit(Xtr, y)
        t_m = trees().fit(Xtr, y)
        lo, hi = y.min() - 10, y.max() + 10
        final.append((best, r_m, t_m, lo, hi))

    def predict(Z):
        out = []
        for best, r_m, t_m, lo, hi in final:
            pr, pt = r_m.predict(Z), t_m.predict(Z)
            p = {"ridge": pr, "trees": pt, "blend": 0.5 * (pr + pt)}[best]
            out.append(np.clip(p, lo, hi))
        return out

    po, pa = predict(Zp)
    o_mu, o_sd = po.mean(), po.std() or 1.0
    a_mu, a_sd = pa.mean(), pa.std() or 1.0

    def score(o, a):
        return (o - o_mu) / o_sd - (a - a_mu) / a_sd

    ref = list(score(po, pa))
    print(f"Initial flag threshold ({FLAG_PCT:.0f}th pct of pool scores): "
          f"{np.percentile(ref, FLAG_PCT):.2f}")

    # Streaming decisions.
    sh, srow = read(STREAM_PATH)
    flagged = []
    print("\nStream decisions (flagged reports only):")
    print(f"{'row':>4} {'predOVR':>8} {'predAge':>8} {'score':>6} {'thresh':>7}")
    for r, row in enumerate(srow):
        v = row_vec(sh, row, feats)
        v = np.where(np.isnan(v), med, v)
        z = (engineer(v[None, :], feats) - mu) / sd
        o, a = predict(z)
        s = float(score(o[0], a[0]))
        thr = float(np.percentile(ref, FLAG_PCT))
        if s >= thr:
            flagged.append(r)
            print(f"{r:>4} {o[0]:>8.1f} {a[0]:>8.1f} {s:>6.2f} {thr:>7.2f}")
        ref.append(s)

    print(f"\nReports seen: {len(srow)}; flagged: {len(flagged)}")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
