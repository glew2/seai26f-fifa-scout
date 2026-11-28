"""step8.py - Which one stat should each youngster work on to raise his rating most?

Youngsters: scout1000.csv rows 8, 263, 311, 398, 433, 443, 466, 477, 501, 899.

Strategy (label budget: 50 players):
  1. Read the free columns of the 1,000-player pool and add summary features
     (best face stat, top-3 mean, keeper mean, best role score).
  2. Label 50 players in three parts:
       - the 10 youngsters themselves, so we know their true rating,
       - 2 nearest unlabelled neighbours of each youngster (20), so the model
         is sharp around them,
       - 20 for coverage: the player nearest each of 20 KMeans centres.
  3. Link the face stats to the detailed stats. PAC, SHO, PAS, DRI, DEF and
     PHY are summaries of the detailed stats. We fit that link on all 1,000
     players, which is free. When a youngster trains a detailed stat, his
     face stats move with it.
  4. Fit three OVR+ models:
       - a global ridge model,
       - global extra trees,
       - a local ridge model per youngster, with labelled players weighted by
         how close they are to him.
  5. Run a "what if" test for each youngster and each trainable stat. Raise
     the stat by 5 points (capped at 99), update the linked face stats and
     the summary features, and measure the mean predicted OVR gain across
     the models. Keepers are only offered keeper stats and Reactions.
     Outfield players are offered outfield stats only. Face stats are
     summaries, not things to train, so they are not offered. Weak foot,
     skill moves and age are not offered either.
     The stat with the biggest gain is the advice.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BUDGET = 50
N_NEIGH = 2
SEED = 0
STEP = 5.0
CAP = 99.0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
NOT_TRAINABLE = {"Weak foot", "Skill moves"}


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
    X = np.atleast_2d(X)
    ci = {c: j for j, c in enumerate(cols)}
    face = X[:, [ci[c] for c in FACE if c in ci]]
    gk = X[:, [ci[c] for c in GK if c in ci]]
    srt = np.sort(face, axis=1)[:, ::-1]
    best = srt[:, 0]
    top3 = srt[:, :3].mean(1)
    gk_mean = gk.mean(1) if gk.shape[1] else np.zeros(len(X))
    role = np.maximum(top3, gk_mean)
    return np.column_stack([X, best, top3, gk_mean, role])


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 40)))


def main():
    cols, X = load(PATH)
    n = len(X)
    ci = {c: j for j, c in enumerate(cols)}
    Xf = engineer(X, cols)
    sc = StandardScaler().fit(Xf)
    Z = sc.transform(Xf)
    print(f"Loaded {n} players, {len(cols)} free columns.")

    face_j = [ci[c] for c in FACE if c in ci]
    gk_j = [ci[c] for c in GK if c in ci]
    gk_mean = X[:, gk_j].mean(1) if gk_j else np.zeros(n)
    face_top = X[:, face_j].max(1) if face_j else np.zeros(n)
    is_gk = gk_mean > face_top

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            labels[i] = float(label(i)["OVR+"])
        except BudgetSpent:
            return False
        return True

    # ---- 1. labels: youngsters, their neighbours, coverage ----------------
    young = [i for i in YOUNG if 0 <= i < n]
    for i in young:
        buy(i)
    for i in young:
        d = np.linalg.norm(Z - Z[i], axis=1)
        got = 0
        for j in np.argsort(d):
            if got >= N_NEIGH or spent() >= BUDGET:
                break
            if int(j) not in labels:
                if buy(j):
                    got += 1
    left = BUDGET - spent()
    if left > 0:
        km = KMeans(n_clusters=left, n_init=10, random_state=SEED).fit(Z)
        for c in km.cluster_centers_:
            for j in np.argsort(np.linalg.norm(Z - c, axis=1)):
                if int(j) not in labels:
                    buy(j)
                    break
    L = np.array(sorted(labels))
    y = np.array([labels[i] for i in L])
    print(f"Labelled {len(L)} players (spent={spent()}); "
          f"OVR {y.min():.0f}-{y.max():.0f}, mean {y.mean():.1f}")

    # ---- 2. face stats as a function of detailed stats (free) ------------
    sub_j = [j for j, c in enumerate(cols)
             if c not in FACE and c not in GK and c not in NOT_TRAINABLE]
    link = None
    if face_j and sub_j:
        lr = LinearRegression().fit(X[:, sub_j], X[:, face_j])
        link = np.zeros((len(cols), len(face_j)))  # stat -> change in each face stat
        for k, j in enumerate(sub_j):
            link[j] = lr.coef_[:, k]
        r2 = lr.score(X[:, sub_j], X[:, face_j])
        print(f"Face stats from detailed stats: R^2 = {r2:.3f}")

    # ---- 3. models ---------------------------------------------------------
    m_ridge = ridge().fit(Xf[L], y)
    m_et = ExtraTreesRegressor(n_estimators=400, random_state=SEED,
                               n_jobs=-1).fit(Xf[L], y)
    ZL = Z[L]

    def local_model(i):
        d = np.linalg.norm(ZL - Z[i], axis=1)
        h = max(float(np.median(d)), 1e-6)
        w = np.exp(-0.5 * (d / h) ** 2) + 1e-3
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30)))
        m.fit(Xf[L], y, ridgecv__sample_weight=w)
        return m

    # ---- 4. what-if per youngster -------------------------------------------
    advice = {}
    for i in young:
        models = [m_ridge, m_et, local_model(i)]
        base_x = X[i]
        base = np.mean([m.predict(engineer(base_x, cols))[0] for m in models])
        if is_gk[i]:
            cand = gk_j + ([ci["Reactions"]] if "Reactions" in ci else [])
        else:
            cand = sub_j
        rows, labs = [], []
        for j in cand:
            xn = base_x.copy()
            d = min(STEP, max(CAP - xn[j], 0.0))
            if d <= 0:
                continue
            xn[j] += d
            if link is not None and not is_gk[i]:
                xn[face_j] = np.minimum(xn[face_j] + link[j] * d, CAP)
            rows.append(engineer(xn, cols)[0])
            labs.append(j)
        if not rows:
            advice[str(i)] = cols[cand[0]] if cand else cols[0]
            continue
        R = np.array(rows)
        per_model = np.array([m.predict(R) - m.predict(engineer(base_x, cols))[0]
                              for m in models])
        gain = per_model.mean(0)
        order = np.argsort(-gain)
        best = labs[order[0]]
        advice[str(i)] = cols[best]
        role = "keeper" if is_gk[i] else "outfield"
        print(f"\nRow {i} ({role}): true OVR {labels.get(i, float('nan')):.0f}, "
              f"model OVR {base:.1f}")
        print(f"  {'stat':>20} {'now':>5} {'gain (+5)':>10}")
        for k in order[:3]:
            j = labs[k]
            print(f"  {cols[j]:>20} {X[i, j]:>5.0f} {gain[k]:>+10.2f}")
        print(f"  -> work on: {cols[best]}")

    print("\nNote: gains are model estimates from 50 labels; stats that move "
          "together share credit.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
