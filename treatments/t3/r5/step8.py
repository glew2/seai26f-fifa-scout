"""step8.py - Which one stat should this youngster work on to raise his rating most?

OVR+ is hidden and must be bought from the label oracle (max 50 rows per run).
The youngsters are scout1000.csv rows, so they can be labelled too.

Plan:
  1. Read the free columns of the 1,000 scout players and add role-aware
     features, as in the earlier steps (best face stat, top-3 mean, GK mean...).
  2. Spend the 50 labels:
       - 10 on the youngsters themselves, so the model knows their true level,
       - 15 on their nearest neighbours, so the model is accurate where it
         matters,
       - 25 on a diverse k-means sample, so it covers the whole range.
  3. Learn how the six face stats (PAC, SHO, ...) follow from the detailed
     attributes. This uses linear regression on all 1,000 players and is free.
     When a detailed stat goes up, the face stats that depend on it go up too.
  4. Fit a ridge + random forest blend for OVR+. The ridge part keeps the
     response smooth, so small improvements still register.
  5. For each youngster, raise one trainable stat at a time by DELTA points
     (capped at 99), update the face stats, and predict the new OVR+. The stat
     with the largest predicted gain is the advice. Outfield players are only
     advised on outfield stats. Goalkeepers are only advised on GK stats and
     Reactions.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 0
YOUNG = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
N_NEIGH = 15
DELTA = 5.0
CAP = 99.0
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
NOT_TRAINABLE = {"Weak foot", "Skill moves"}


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
          and c not in NOT_TRAINABLE]
    if oc:
        O = np.sort(X[:, oc], axis=1)[:, ::-1]
        extra += [O[:, :10].mean(1), O[:, :15].mean(1)]
    rc = cols(["Reactions", "Composure"])
    if rc:
        extra.append(X[:, rc].mean(1))
    return np.column_stack([X] + extra) if extra else X


def main():
    names, X = load(PATH)
    n = len(X)
    print(f"Loaded {n} players with {len(names)} free columns.")
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    r, c = np.where(np.isnan(X))
    X[r, c] = mu[c]

    fc = [names.index(c) for c in FACE if c in names]
    gc = [names.index(c) for c in GK if c in names]
    XF = engineer(X, names)
    scaler = StandardScaler().fit(XF)
    Xs = scaler.transform(XF)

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
        v = to_float(res.get("OVR+"))
        if np.isnan(v):
            return False
        labels[i] = v
        return True

    young = [i for i in YOUNG if 0 <= i < n]

    # --- Labels: youngsters, their neighbours, then diverse players ---
    for i in young:
        buy(i)
    ys = Xs[young]
    dmin = ((Xs[:, None, :] - ys[None, :, :]) ** 2).sum(2).min(1)
    got = 0
    for i in np.argsort(dmin):
        if got >= N_NEIGH or spent() >= BUDGET:
            break
        if int(i) in labels:
            continue
        if buy(i):
            got += 1
    left = BUDGET - spent()
    if left > 0:
        km = KMeans(n_clusters=left, n_init=10, random_state=SEED).fit(Xs)
        for cen in km.cluster_centers_:
            if spent() >= BUDGET:
                break
            d = ((Xs - cen) ** 2).sum(1)
            for i in np.argsort(d):
                if int(i) not in labels:
                    buy(i)
                    break
    print(f"Labels used: {spent()} / {BUDGET}")

    idx = np.array(sorted(labels))
    y = np.array([labels[i] for i in idx])

    # --- Face stats as linear functions of the other columns (free data) ---
    other = [j for j in range(len(names)) if j not in fc]
    face_coef = np.zeros((len(fc), len(names)))
    if fc and other:
        lr = LinearRegression().fit(X[:, other], X[:, fc])
        face_coef[:, other] = lr.coef_
        r2 = lr.score(X[:, other], X[:, fc])
        print(f"Face stats explained by detailed stats: R^2 = {r2:.3f}")

    # --- OVR model ---
    rf = RandomForestRegressor(n_estimators=300, random_state=SEED,
                               min_samples_leaf=2, n_jobs=-1).fit(Xs[idx], y)
    rg = make_pipeline(StandardScaler(),
                       RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(Xs[idx], y)

    def f(Xraw):
        Z = scaler.transform(engineer(Xraw, names))
        return 0.5 * rf.predict(Z) + 0.5 * rg.predict(Z)

    is_gk = np.zeros(n, dtype=bool)
    if gc and fc:
        is_gk = X[:, gc].mean(1) > X[:, fc].mean(1)

    out_cands = [j for j, nm in enumerate(names)
                 if nm not in FACE and nm not in GK and nm not in NOT_TRAINABLE]
    gk_cands = gc + ([names.index("Reactions")] if "Reactions" in names else [])

    advice = {}
    print(f"\nRaising one stat by {DELTA:.0f} points (cap {CAP:.0f}):")
    for i in young:
        cands = gk_cands if is_gk[i] else out_cands
        base = float(f(X[i:i + 1])[0])
        rows, used = [], []
        for j in cands:
            new = min(CAP, X[i, j] + DELTA)
            d = new - X[i, j]
            if d <= 0:
                continue
            x2 = X[i].copy()
            x2[j] = new
            if fc:
                x2[fc] = np.clip(x2[fc] + face_coef[:, j] * d, 0, CAP)
            rows.append(x2)
            used.append(j)
        if not rows:
            advice[str(i)] = names[cands[0]] if cands else names[0]
            continue
        gains = f(np.array(rows)) - base
        order = np.argsort(-gains)
        best = used[order[0]]
        advice[str(i)] = names[best]
        role = "GK" if is_gk[i] else "outfield"
        top = ", ".join(f"{names[used[k]]} {gains[k]:+.2f}" for k in order[:3])
        print(f"  row {i:>4} ({role}, true OVR {labels.get(i, float('nan')):.0f}, "
              f"model {base:.1f}): work on {names[best]}  [top 3: {top}]")

    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
