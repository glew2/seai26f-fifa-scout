"""step6.py - A simple rule of thumb for spotting a future star.

"Future star" means the same thing as in steps 1 and 4: a high overall
rating (OVR+) together with youth (low Age-). The utility is OVR and youth,
each scaled to about [0, 1], with equal weight. A star is a player in the
top 10% of that utility in the pool.

Strategy (label budget: 50 players):
  1. Read the free columns and add summary features. The summary features
     are used only for modelling. The rule itself uses only raw free columns.
  2. Label 50 players in two parts:
       - 30 for coverage: the player nearest each of 30 KMeans centres.
       - 20 targeted with an optimistic (UCB) utility, in batches of 5. This
         spends labels on likely stars, where the rule's boundary matters.
  3. Fit OVR and Age models (ridge blended with trees) and predict the
     utility of every pool player. Labelled players keep their true utility.
     Mark the top 10% as "stars".
  4. Search for rules a scout can apply by hand. Each rule has at most 3
     conditions, and all of them must hold. Each condition compares one raw
     free column to a whole number with <= or >=, using thresholds at pool
     percentiles. Beam search keeps the rules with the best F1 score for
     finding the stars, and each rule must cover at least 15 players.
     A shorter rule wins unless a longer rule beats it clearly.
  5. Report how the rule does in the pool, and check it on the labelled
     players with their true labels.
"""
import csv
import json
import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
BUDGET = 50
N_SEED = 30
BATCH = 5
SEED = 0
STAR_Q = 90.0        # top 10% of utility = star
MAX_CONDS = 3
MIN_SUPPORT = 15
BEAM = 30
GAIN_NEEDED = 0.02   # extra F1 needed to justify one more condition
FACE = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
GK = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]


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
    ci = {c: j for j, c in enumerate(cols)}
    face = X[:, [ci[c] for c in FACE if c in ci]]
    gk = X[:, [ci[c] for c in GK if c in ci]]
    srt = np.sort(face, axis=1)[:, ::-1]
    best = srt[:, 0]
    top3 = srt[:, :3].mean(1)
    gk_mean = gk.mean(1) if gk.shape[1] else np.zeros(len(X))
    role = np.maximum(top3, gk_mean)
    return np.column_stack([X, best, top3, gk_mean, role])


def utility(ovr, age, r):
    o_lo, o_hi, a_lo, a_hi = r
    o = (ovr - o_lo) / max(o_hi - o_lo, 1e-9)
    y = (a_hi - age) / max(a_hi - a_lo, 1e-9)
    return o + y


def f1(mask_sum, tp, n_pos):
    prec = tp / np.maximum(mask_sum, 1)
    rec = tp / max(n_pos, 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)


def main():
    cols, X = load(PATH)
    n = len(X)
    Xf = engineer(X, cols)
    Z = StandardScaler().fit_transform(Xf)
    print(f"Loaded {n} players, {len(cols)} free columns.")

    labels = {}

    def buy(i):
        i = int(i)
        if i in labels:
            return True
        if spent() >= BUDGET:
            return False
        try:
            r = label(i)
        except BudgetSpent:
            return False
        labels[i] = (float(r["OVR+"]), float(r["Age-"]))
        return True

    # ---- 1. coverage labels ---------------------------------------------
    km = KMeans(n_clusters=N_SEED, n_init=10, random_state=SEED).fit(Z)
    for c in km.cluster_centers_:
        for i in np.argsort(np.linalg.norm(Z - c, axis=1)):
            if int(i) not in labels:
                buy(i)
                break
    print(f"Coverage labels: {len(labels)}")

    # ---- 2. targeted labels (UCB on utility) -----------------------------
    rnd = 0
    while spent() < BUDGET:
        rnd += 1
        L = np.array(sorted(labels))
        yo = np.array([labels[i][0] for i in L])
        ya = np.array([labels[i][1] for i in L])
        rf_o = RandomForestRegressor(n_estimators=150, random_state=SEED + rnd,
                                     n_jobs=-1).fit(Z[L], yo)
        rf_a = RandomForestRegressor(n_estimators=150, min_samples_leaf=2,
                                     random_state=SEED + rnd, n_jobs=-1).fit(Z[L], ya)
        to = np.stack([t.predict(Z) for t in rf_o.estimators_])
        ta = np.stack([t.predict(Z) for t in rf_a.estimators_])
        tu = utility(to, ta, (yo.min(), yo.max(), ya.min(), ya.max()))
        ucb = tu.mean(0) + 0.8 * tu.std(0)
        ucb[L] = -np.inf
        before = spent()
        for i in np.argsort(-ucb)[:min(BATCH, BUDGET - spent())]:
            buy(i)
        print(f"Targeted round {rnd}: spent={spent()}")
        if spent() == before:
            break

    L = np.array(sorted(labels))
    yo = np.array([labels[i][0] for i in L])
    ya = np.array([labels[i][1] for i in L])
    urange = (yo.min(), yo.max(), ya.min(), ya.max())
    print(f"Labelled {len(L)} players: OVR {yo.min():.0f}-{yo.max():.0f}, "
          f"Age {ya.min():.0f}-{ya.max():.0f}")

    # ---- 3. models and star labels ----------------------------------------
    def ridge():
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 40)))

    m_o = [ridge().fit(Xf[L], yo),
           ExtraTreesRegressor(n_estimators=300, random_state=SEED,
                               n_jobs=-1).fit(Xf[L], yo)]
    m_a = [ridge().fit(Xf[L], ya),
           RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                 random_state=SEED, n_jobs=-1).fit(Xf[L], ya)]
    p_o = np.mean([m.predict(Xf) for m in m_o], axis=0)
    p_a = np.mean([m.predict(Xf) for m in m_a], axis=0)
    p_o[L], p_a[L] = yo, ya
    u = utility(p_o, p_a, urange)
    bar = float(np.percentile(u, STAR_Q))
    star = u >= bar
    n_pos = int(star.sum())
    print(f"Stars (top {100 - STAR_Q:.0f}% of utility, bar {bar:.3f}): {n_pos} players; "
          f"mean OVR {p_o[star].mean():.1f}, mean Age {p_a[star].mean():.1f}")

    # ---- 4. candidate conditions -----------------------------------------
    conds, masks = [], []
    seen = set()
    for j, c in enumerate(cols):
        for q in range(5, 100, 5):
            t = int(round(np.percentile(X[:, j], q)))
            for op in (">=", "<="):
                key = (j, op, t)
                if key in seen:
                    continue
                seen.add(key)
                m = X[:, j] >= t if op == ">=" else X[:, j] <= t
                s = int(m.sum())
                if MIN_SUPPORT <= s < n:
                    conds.append(key)
                    masks.append(m)
    C = np.array(masks)              # conditions x players
    Cs = C.astype(np.int32)
    star_i = star.astype(np.int32)
    print(f"Candidate conditions: {len(conds)}")

    # ---- 5. beam search ---------------------------------------------------
    sup = Cs.sum(1)
    tp = Cs @ star_i
    sc = f1(sup, tp, n_pos)
    order = np.argsort(-sc)[:BEAM]
    beam = [((int(k),), C[k]) for k in order]
    best_by_len = {1: ((int(order[0]),), float(sc[order[0]]))}

    for depth in range(2, MAX_CONDS + 1):
        cand = {}
        for rule, m in beam:
            used = {conds[k][0] for k in rule}
            inter = C & m                          # conditions x players
            s2 = inter.sum(1)
            t2 = inter.astype(np.int32) @ star_i
            f = f1(s2, t2, n_pos)
            f[s2 < MIN_SUPPORT] = -1
            for k in np.argsort(-f)[:BEAM * 2]:
                if f[k] < 0 or conds[k][0] in used:
                    continue
                key = tuple(sorted(rule + (int(k),)))
                if key not in cand or f[k] > cand[key]:
                    cand[key] = float(f[k])
        if not cand:
            break
        top = sorted(cand.items(), key=lambda kv: -kv[1])[:BEAM]
        beam = [(r, np.logical_and.reduce([C[k] for k in r])) for r, _ in top]
        best_by_len[depth] = top[0]

    chosen_len = 1
    for d in sorted(best_by_len):
        if d > 1 and best_by_len[d][1] > best_by_len[chosen_len][1] + GAIN_NEEDED:
            chosen_len = d
    rule_idx = best_by_len[chosen_len][0]

    print("\nBest rule per number of conditions (F1 for finding stars):")
    for d in sorted(best_by_len):
        r, f = best_by_len[d]
        txt = " AND ".join(f"{cols[conds[k][0]]} {conds[k][1]} {conds[k][2]}" for k in r)
        print(f"  {d}: F1={f:.3f}  {txt}")

    # ---- 6. report ---------------------------------------------------------
    rule = [[cols[conds[k][0]], conds[k][1], int(conds[k][2])] for k in rule_idx]
    hit = np.logical_and.reduce([C[k] for k in rule_idx])
    tp_n = int((hit & star).sum())
    print("\nRule of thumb - a future star when ALL of these hold:")
    for c, op, t in rule:
        print(f"  {c} {op} {t}")
    print(f"Pool: rule flags {int(hit.sum())} players; {tp_n} are stars "
          f"(precision {tp_n / max(hit.sum(), 1):.0%}, finds {tp_n / max(n_pos, 1):.0%} "
          f"of stars; base rate {n_pos / n:.0%}).")
    print(f"Flagged players: mean OVR {p_o[hit].mean():.1f}, mean Age {p_a[hit].mean():.1f} "
          f"vs others {p_o[~hit].mean():.1f}, {p_a[~hit].mean():.1f}")

    hL = hit[L]
    true_u = utility(yo, ya, urange)
    print(f"Check on {len(L)} labelled players (true labels): rule flags {int(hL.sum())}")
    if hL.any():
        print(f"  flagged: mean OVR {yo[hL].mean():.1f}, mean Age {ya[hL].mean():.1f}, "
              f"mean utility {true_u[hL].mean():.3f}")
    if (~hL).any():
        print(f"  others:  mean OVR {yo[~hL].mean():.1f}, mean Age {ya[~hL].mean():.1f}, "
              f"mean utility {true_u[~hL].mean():.3f}")
    print("Note: the stars come from a model fitted on 50 labels, so the rule is a "
          "rough guide, not a guarantee.")
    print(f"Labels used: {spent()} / {BUDGET}")
    print(json.dumps({"rule": rule}))


if __name__ == "__main__":
    main()
