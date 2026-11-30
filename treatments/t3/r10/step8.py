"""
step8.py - "Which one stat should this youngster work on to raise his rating
            the most?"

Approach:
  1. Read the free columns for all 1,000 players. OVR+ is hidden and costs one
     label per player.
  2. Spend the 50 labels where they help these youngsters most:
       - the 10 youngsters themselves (we learn their true rating and age),
       - their 2 nearest labellable neighbours each (up to 20), so the
         model is sharp around their kind of player,
       - the rest on a diverse k-means seed set, so the global picture is
         also covered.
  3. Model OVR from the free columns in two ways:
       - a LOCAL ridge for each youngster: ridge regression where labelled
         players similar to him get more weight. A winger's rating is
         built from different stats than a centre-back's.
       - a global extra-trees ensemble, for non-linear effects.
  4. "What if" training: for each stat he could train, raise it by
     5 points (capped at 99). If it feeds a headline stat (e.g. Finishing
     feeds SHO), raise that stat by its share too. Predict the new rating.
     The gain is the average of the two models' predicted rise. Goalkeepers
     are offered goalkeeping stats. Outfield players are offered outfield
     attributes. Composite headline stats, weak foot and skill-move stars
     are not trained directly.
  5. Advice = the stat with the largest predicted gain.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

BUDGET = 50
RNG = 42
DELTA = 5.0
N_NEIGH = 2
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]

FACE_GROUPS = {
    "PAC": ["Acceleration", "Sprint Speed"],
    "SHO": ["Positioning", "Finishing", "Shot Power", "Long Shots", "Volleys",
            "Penalties"],
    "PAS": ["Vision", "Crossing", "Free Kick Accuracy", "Short Passing",
            "Long Passing", "Curve"],
    "DRI": ["Dribbling", "Agility", "Balance", "Reactions", "Ball Control",
            "Composure"],
    "DEF": ["Interceptions", "Heading Accuracy", "Def Awareness",
            "Standing Tackle", "Sliding Tackle"],
    "PHY": ["Jumping", "Stamina", "Strength", "Aggression"],
}
GK_FACE = {"GK Diving": "PAC", "GK Handling": "SHO", "GK Kicking": "PAS",
           "GK Reflexes": "DRI", "GK Positioning": "PHY"}
NOT_TRAINABLE = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Weak foot",
                 "Skill moves"}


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


def is_goalkeeper(x, col):
    pairs = [(g, f) for g, f in GK_FACE.items() if g in col and f in col]
    if len(pairs) < 2:
        gk = [col[n] for n in col if n.startswith("GK")]
        return bool(gk) and x[gk].mean() > 55
    match = sum(abs(x[col[g]] - x[col[f]]) < 0.5 for g, f in pairs)
    return match >= len(pairs) - 1


def main():
    path = find_csv()
    names, X = load(path)
    n = len(X)
    col = {nm: j for j, nm in enumerate(names)}
    print(f"Loaded {n} players, {len(names)} free columns from {path}")
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    young = [i for i in YOUNGSTERS if 0 <= i < n]
    lab = Labeller()

    # ---- 1. the youngsters themselves ----
    for i in young:
        lab.get(i)
    # ---- 2. their nearest neighbours ----
    for i in young:
        d = ((Xs - Xs[i]) ** 2).sum(1)
        added = 0
        for j in np.argsort(d):
            if added >= N_NEIGH or len(lab.y) >= BUDGET:
                break
            if int(j) in lab.y:
                continue
            if lab.get(int(j)) is not None:
                added += 1
    # ---- 3. diverse fill ----
    left = BUDGET - len(lab.y)
    if left > 0:
        km = KMeans(n_clusters=left, n_init=4, random_state=RNG).fit(Xs)
        for c in km.cluster_centers_:
            if len(lab.y) >= BUDGET:
                break
            for j in np.argsort(((Xs - c) ** 2).sum(1)):
                if int(j) not in lab.y:
                    lab.get(int(j))
                    break
    idx = np.array(sorted(lab.y))
    Y = np.array([lab.y[i] for i in idx])
    O = Y[:, 0]
    print(f"Labels spent: {spent()} / {BUDGET}; OVR {O.min():.0f}-{O.max():.0f}")

    # ---- models ----
    alpha = float(RidgeCV(alphas=np.logspace(-1, 3, 30)).fit(Xs[idx], O).alpha_)
    trees = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2,
                                random_state=RNG, n_jobs=-1).fit(X[idx], O)
    print(f"Ridge alpha (CV): {alpha:.2f}")

    def bumped(x, stat, gk):
        """Return x with `stat` trained by DELTA (and its headline share)."""
        x2 = x.copy()
        j = col[stat]
        d = max(min(DELTA, 99.0 - x2[j]), 0.0)
        x2[j] += d
        if gk and stat in GK_FACE and GK_FACE[stat] in col:
            f = col[GK_FACE[stat]]
            x2[f] = min(x2[f] + d, 99.0)
        elif not gk:
            for face, subs in FACE_GROUPS.items():
                if stat in subs and face in col:
                    k = sum(s in col for s in subs)
                    f = col[face]
                    x2[f] = min(x2[f] + d / max(k, 1), 99.0)
        return x2, d

    advice = {}
    print(f"\nWhat-if: train one stat by +{DELTA:.0f} points; predicted OVR gain")
    for i in young:
        x = X[i]
        gk = is_goalkeeper(x, col)
        if gk:
            cands = [nm for nm in names if nm.startswith("GK")]
        else:
            cands = [nm for nm in names
                     if nm not in NOT_TRAINABLE and not nm.startswith("GK")]
        cands = [c for c in cands if c in col]

        # local ridge: neighbours of this youngster count more
        dist = np.sqrt(((Xs[idx] - Xs[i]) ** 2).sum(1))
        bw = max(np.median(dist) * 0.7, 1e-6)
        w = np.exp(-(dist / bw) ** 2) + 0.05
        local = Ridge(alpha=alpha).fit(Xs[idx], O, sample_weight=w)

        base_l = float(local.predict(sc.transform(x[None]))[0])
        base_t = float(trees.predict(x[None])[0])
        gains = []
        for stat in cands:
            x2, d = bumped(x, stat, gk)
            if d <= 0:
                gains.append(-np.inf)
                continue
            gl = float(local.predict(sc.transform(x2[None]))[0]) - base_l
            gt = float(trees.predict(x2[None])[0]) - base_t
            gains.append(0.5 * gl + 0.5 * gt)
        gains = np.array(gains)
        order = np.argsort(-gains)
        best = cands[int(order[0])]
        advice[str(i)] = best
        t = lab.y.get(i)
        tl = f"OVR {t[0]:.0f}, age {t[1]:.0f}" if t else "unlabelled"
        print(f"Row {i:>4} ({'GK' if gk else 'outfield'}; {tl}):")
        for r in order[:3]:
            print(f"    {cands[r]:<20} now {x[col[cands[r]]]:>5.1f}  "
                  f"gain {gains[r]:+.2f}")
        print(f"  -> work on {best}")

    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
