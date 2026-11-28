"""step5.py - Why are the low-rated players low-rated?

Ask: "Why are the low-rated players low-rated?"

Approach
1. Goalkeepers are rated on different skills, and their headline stats
   (PAC..PHY) mean other things. They are set aside, so the answer is about
   outfield players. The GK columns are dropped as features.
2. A free proxy for quality is the best FIFA-style position rating. We spend
   up to 50 labels on outfield players only:
   - 25 spread over the bottom 40% by the proxy (nearest each k-means centre),
     so the low-rated players are well covered;
   - 25 spread over the rest, so we have a clear picture of "normal" players.
3. Fit two OVR models on the labelled players: a random forest and a ridge
   regression on the raw free stats.
4. "Low-rated" = labelled players whose true OVR is in the bottom 30% of the
   outfield pool (pool OVR estimated by the models, true values where known).
   "Reference" = the average labelled player above that line.
5. Blame per stat: for each low-rated player, set one stat to the reference
   value, keep the rest, and see how many OVR points the models give back.
   Average over the low-rated players and over the two models. The stats
   that give back the most points are the most to blame.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

DATA = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
SEED = 0
LOW_PROXY_FRAC = 0.40
LOW_PCT = 30.0

POSITIONS = {
    "ST": {"Finishing": .18, "Positioning": .13, "Heading Accuracy": .10, "Shot Power": .10,
           "Reactions": .08, "Dribbling": .07, "Ball Control": .10, "Volleys": .02,
           "Long Shots": .03, "Acceleration": .04, "Sprint Speed": .05, "Strength": .05,
           "Short Passing": .05},
    "W": {"Crossing": .09, "Dribbling": .16, "Ball Control": .14, "Short Passing": .09,
          "Acceleration": .07, "Sprint Speed": .06, "Finishing": .10, "Positioning": .07,
          "Reactions": .07, "Agility": .03, "Vision": .06, "Long Shots": .04},
    "CAM": {"Short Passing": .16, "Vision": .14, "Ball Control": .15, "Dribbling": .13,
            "Reactions": .07, "Positioning": .09, "Agility": .03, "Acceleration": .04,
            "Long Shots": .05, "Finishing": .07, "Shot Power": .05},
    "CM": {"Short Passing": .17, "Long Passing": .13, "Vision": .13, "Ball Control": .14,
           "Dribbling": .07, "Reactions": .08, "Interceptions": .05, "Positioning": .06,
           "Standing Tackle": .05, "Long Shots": .04, "Stamina": .06},
    "CDM": {"Short Passing": .14, "Interceptions": .14, "Def Awareness": .14,
            "Standing Tackle": .12, "Long Passing": .10, "Ball Control": .10,
            "Reactions": .07, "Strength": .06, "Aggression": .05, "Sliding Tackle": .05,
            "Stamina": .06, "Vision": .04},
    "FB": {"Sliding Tackle": .14, "Standing Tackle": .11, "Interceptions": .12,
           "Def Awareness": .08, "Crossing": .09, "Stamina": .08, "Reactions": .08,
           "Ball Control": .07, "Short Passing": .07, "Sprint Speed": .07,
           "Heading Accuracy": .04, "Acceleration": .05},
    "CB": {"Def Awareness": .14, "Standing Tackle": .17, "Sliding Tackle": .14,
           "Heading Accuracy": .10, "Strength": .10, "Interceptions": .13,
           "Aggression": .07, "Reactions": .05, "Jumping": .03, "Short Passing": .05,
           "Ball Control": .04},
}
GK_COLS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
FIELD_CHECK = ["Finishing", "Standing Tackle", "Short Passing", "Dribbling",
               "Crossing", "Interceptions"]


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def load():
    with open(DATA, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    free = [h for h in header if h not in goals]
    idx = {h: k for k, h in enumerate(header)}
    X = np.array([[to_float(r[idx[c]]) if idx[c] < len(r) else np.nan for c in free]
                  for r in rows[1:]], dtype=float)
    means = np.nanmean(X, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    bad = np.where(np.isnan(X))
    X[bad] = np.take(means, bad[1])
    return free, X


def best_position(X, cols):
    fi = {c: k for k, c in enumerate(cols)}
    feats = []
    for w in POSITIONS.values():
        use = {c: v for c, v in w.items() if c in fi}
        if use:
            tot = sum(use.values())
            feats.append(sum(X[:, fi[c]] * v for c, v in use.items()) / tot)
    return np.max(np.stack(feats, axis=1), axis=1)


def main():
    free, X_all = load()
    n = len(X_all)
    fi = {c: k for k, c in enumerate(free)}

    gk_in = [c for c in GK_COLS if c in fi]
    fc_in = [c for c in FIELD_CHECK if c in fi]
    if gk_in and fc_in:
        gk_mean = X_all[:, [fi[c] for c in gk_in]].mean(1)
        fd_mean = X_all[:, [fi[c] for c in fc_in]].mean(1)
        is_gk = gk_mean > fd_mean + 15
    else:
        is_gk = np.zeros(n, dtype=bool)
    out_rows = np.where(~is_gk)[0]

    feat_cols = [c for c in free if c not in GK_COLS]
    X = X_all[:, [fi[c] for c in feat_cols]]
    proxy = best_position(X_all, free)

    print(f"Players: {n}, goalkeepers set aside: {int(is_gk.sum())}, "
          f"outfield players analysed: {len(out_rows)}")
    print(f"Features: {len(feat_cols)} free outfield stats (GK columns dropped)")

    # ---------------- Labelling ----------------
    cap = max(0, BUDGET - spent())
    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if len(labels) >= cap:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = float(r["OVR+"])
        return True

    Z = StandardScaler().fit_transform(X[out_rows])
    cut = np.percentile(proxy[out_rows], 100 * LOW_PROXY_FRAC)
    low_mask = proxy[out_rows] <= cut
    groups = [(np.where(low_mask)[0], cap // 2), (np.where(~low_mask)[0], cap - cap // 2)]
    for members, k in groups:
        k = min(k, len(members))
        if k <= 0:
            continue
        km = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(Z[members])
        for c in range(k):
            m = members[km.labels_ == c]
            if len(m) == 0:
                continue
            d = np.linalg.norm(Z[m] - km.cluster_centers_[c], axis=1)
            buy(out_rows[m[np.argmin(d)]])

    if len(labels) < 6:
        raise SystemExit("Not enough oracle budget left to answer.")

    L = np.array(sorted(labels))
    y = np.array([labels[i] for i in L])
    print(f"Labelled {len(L)} outfield players (oracle spent={spent()}), "
          f"OVR range {y.min():.0f}-{y.max():.0f}")

    # ---------------- Models ----------------
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.4,
                               oob_score=True, random_state=SEED, n_jobs=-1).fit(X[L], y)
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    rg_loo = cross_val_predict(ridge, X[L], y, cv=LeaveOneOut())
    ridge.fit(X[L], y)
    rf_mae = float(np.mean(np.abs(rf.oob_prediction_ - y)))
    rg_mae = float(np.mean(np.abs(rg_loo - y)))
    print(f"Model check: forest out-of-bag MAE {rf_mae:.2f}, ridge leave-one-out MAE {rg_mae:.2f}")

    # Pool OVR estimate (true where labelled) to place the "low-rated" line.
    pool = 0.5 * (rf.predict(X[out_rows]) + ridge.predict(X[out_rows]))
    pos = {int(r): k for k, r in enumerate(out_rows)}
    for i, v in labels.items():
        pool[pos[i]] = v
    line = float(np.percentile(pool, LOW_PCT))
    low = L[y <= line]
    ref = L[y > line]
    if len(low) < 3 or len(ref) < 3:
        order = L[np.argsort(y)]
        h = max(3, len(L) // 3)
        low, ref = order[:h], order[h:]
    ref_vals = X[ref].mean(0)
    print(f"Low-rated line (bottom {LOW_PCT:.0f}% of outfield pool): OVR <= {line:.1f}")
    print(f"Low-rated labelled players: {len(low)} (mean OVR {np.mean([labels[i] for i in low]):.1f}); "
          f"reference players: {len(ref)} (mean OVR {np.mean([labels[i] for i in ref]):.1f})")

    # ---------------- Counterfactual blame ----------------
    Xlow = X[low]
    base_rf = rf.predict(Xlow)
    base_rg = ridge.predict(Xlow)
    p = len(feat_cols)
    gain_rf = np.zeros(p)
    gain_rg = np.zeros(p)
    for j in range(p):
        Xc = Xlow.copy()
        Xc[:, j] = ref_vals[j]
        gain_rf[j] = np.mean(rf.predict(Xc) - base_rf)
        gain_rg[j] = np.mean(ridge.predict(Xc) - base_rg)
    blame = 0.5 * (gain_rf + gain_rg)

    sd = X[out_rows].std(0) + 1e-9
    gap_z = (ref_vals - Xlow.mean(0)) / sd
    corr = np.array([np.corrcoef(X[L, j], y)[0, 1] if X[L, j].std() > 0 else 0.0
                     for j in range(p)])

    order = np.argsort(-blame)
    print("\nStats most to blame (OVR points the low-rated players would regain if this")
    print("one stat were at the reference level, everything else unchanged):")
    print(f"{'rank':>4} {'stat':<20} {'blame':>6} {'forest':>7} {'ridge':>6} "
          f"{'low avg':>8} {'ref avg':>8} {'gap(sd)':>8} {'corr':>6}")
    for r, j in enumerate(order[:10], 1):
        print(f"{r:>4} {feat_cols[j]:<20} {blame[j]:>6.2f} {gain_rf[j]:>7.2f} {gain_rg[j]:>6.2f} "
              f"{Xlow[:, j].mean():>8.1f} {ref_vals[j]:>8.1f} {gap_z[j]:>8.2f} {corr[j]:>+6.2f}")

    top3 = [feat_cols[j] for j in order[:3]]
    print(f"\nAnswer: low-rated outfield players are held back most by "
          f"{top3[0]}, then {top3[1]} and {top3[2]}.")
    print("These are associations learned from 50 labelled players, not proof of cause; "
          "goalkeepers were excluded because they are rated on different skills.")

    print(json.dumps({"stats": top3}))


if __name__ == "__main__":
    main()
