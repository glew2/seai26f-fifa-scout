"""Step 8: "Which one stat should this youngster work on to raise his rating the most?"

Reading of the ask:
  * "This youngster" = each of the fifa1000.csv data rows 8, 263, 311, 398, 433,
    443, 466, 477, 501, 899 (rows counted from 0).
  * "Stat to work on" = a trainable attribute. The candidates exclude:
      - OVR+ (that is the target) and Age- (it cannot be trained; it stays in
        the model only as a control);
      - the six face stats PAC/SHO/PAS/DRI/DEF/PHY. They are summaries of the
        detailed attributes, so you train the detailed attribute instead;
      - Weak foot and Skill moves. These are 1-5 star scales, not 0-99 stats;
      - GK attributes for outfield players. Their GK cells are filler values
        and do not count toward an outfield rating.
  * "Raise his rating the most": a what-if on a realistic training step.
      - Each candidate stat gets +5 points, capped at 99.
      - The gain in OVR is predicted by a model of how OVR depends on the stats
        for players LIKE HIM. The OVR formula differs by position, so one
        global model would blur it.
  * Model (local ridge regression):
      - Players are split into goalkeepers and outfield players, using the same
        heuristic as steps 3 and 5.
      - Within his group, take the 200 players whose stat profile is closest
        (standardized Euclidean distance). This acts as a proxy for "same role".
      - Fit OVR ~ all detailed stats + Age- on those players. Features are
        standardized; the ridge penalty is chosen by cross-validation.
      - Predicted gain of stat j = max(coef_j, 0) * min(5, 99 - his value_j).
        Training a stat is never assumed to lower the rating.
      - Advice = the stat with the largest predicted gain. Ties go to the stat
        with more headroom, then to alphabetical order.
  * Stability: the neighbour set is bootstrapped 100 times, and we report how
    often the advised stat comes out on top.
"""
import csv
import json
import os
import time

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
TARGET = "OVR+"
AGE = "Age-"
FACE = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}
STAR_SCALES = {"Weak foot", "Skill moves"}
GK_STATS = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
STEP = 5.0
CAP = 99.0
K_NEIGH = 200
N_BOOT = 100
SEED = 0
ALPHAS = np.logspace(-3, 3, 25)


def to_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or not any(c.strip() for c in r):
                continue
            vals = [to_float(v.strip()) for v in r[:len(header)]]
            vals += [np.nan] * (len(header) - len(vals))
            rows.append(vals)
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def gains_for(coef_raw, xvals):
    head = np.clip(CAP - xvals, 0.0, STEP)
    return np.maximum(coef_raw, 0.0) * head, head


def pick(gains, head, names):
    order = sorted(range(len(names)), key=lambda k: (-round(gains[k], 9), -head[k], names[k]))
    return order


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    header, D = load(DATA_PATH)
    col = {n: i for i, n in enumerate(header)}
    n_all = len(D)

    ovr = D[:, col[TARGET]]
    # Fill missing feature cells with column medians (rows keep their numbering).
    med = np.nanmedian(D, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(D), med, D)
    has_y = ~np.isnan(ovr)

    # Goalkeeper detection (same heuristic as steps 3 and 5).
    gk_cols = [c for c in ["GK Diving", "GK Handling", "GK Positioning", "GK Reflexes"] if c in col]
    if gk_cols and "Finishing" in col and "Standing Tackle" in col:
        gk_mean = X[:, [col[c] for c in gk_cols]].mean(axis=1)
        is_gk = (gk_mean >= 50) & (X[:, col["Finishing"]] < 35) & (X[:, col["Standing Tackle"]] < 35)
    else:
        is_gk = np.zeros(n_all, dtype=bool)
    if is_gk.sum() < 30 or (~is_gk).sum() < 30:
        is_gk = np.zeros(n_all, dtype=bool)

    detailed = [n for n in header if n not in FACE | STAR_SCALES | {TARGET, AGE}]
    cand_gk = detailed
    cand_out = [n for n in detailed if n not in GK_STATS]

    print(f"Loaded {n_all} players from {DATA_PATH} ({int(is_gk.sum())} likely goalkeepers)")
    print(f"What-if: +{STEP:g} points on one stat (capped at {CAP:g}); gain predicted by a "
          f"local ridge model on the {K_NEIGH} most similar players of the same group")
    print()
    print(f"{'row':>4} {'age':>4} {'OVR':>4} {'group':<8} {'advice':<20} {'now':>4} "
          f"{'+OVR':>6} {'runner-up':<20} {'+OVR':>6} {'boot':>6} {'locR2':>6}")

    advice = {}
    for r in YOUNGSTERS:
        if r < 0 or r >= n_all:
            print(f"{r:>4} row not in data - skipped")
            continue
        gk = bool(is_gk[r])
        cands = cand_gk if gk else cand_out
        feats = cands + ([AGE] if AGE in col else [])
        fi = [col[n] for n in feats]
        ci = [col[n] for n in cands]

        pool = np.where((is_gk == gk) & has_y)[0]
        if len(pool) < 40:
            pool = np.where(has_y)[0]
        # Similarity on the candidate stats, standardized on the pool.
        P = X[np.ix_(pool, ci)]
        mu, sdv = P.mean(axis=0), P.std(axis=0)
        sdv[sdv == 0] = 1.0
        dist = np.sqrt((((P - X[r, ci]) - 0) / sdv - 0) ** 2 @ np.ones(len(ci))) \
            if False else np.sqrt((((P - X[r, ci]) / sdv) ** 2).sum(axis=1))
        nb = pool[np.argsort(dist, kind="stable")[:min(K_NEIGH, len(pool))]]

        Xn, yn = X[np.ix_(nb, fi)], ovr[nb]
        sc = StandardScaler().fit(Xn)
        m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xn), yn)
        alpha = float(m.alpha_)
        r2 = m.score(sc.transform(Xn), yn)
        coef = m.coef_ / sc.scale_
        coef_c = coef[:len(cands)]
        xv = X[r, ci]
        g, head = gains_for(coef_c, xv)
        order = pick(g, head, cands)
        best, second = order[0], order[1] if len(order) > 1 else order[0]

        # Bootstrap stability of the top stat.
        hits = 0
        for _ in range(N_BOOT):
            bi = rng.integers(0, len(nb), len(nb))
            Xb, yb = Xn[bi], yn[bi]
            scb = StandardScaler().fit(Xb)
            mb = Ridge(alpha=alpha).fit(scb.transform(Xb), yb)
            cb = (mb.coef_ / scb.scale_)[:len(cands)]
            gb, hb = gains_for(cb, xv)
            if pick(gb, hb, cands)[0] == best:
                hits += 1

        advice[str(r)] = cands[best]
        age_s = f"{X[r, col[AGE]]:>4.0f}" if AGE in col else "   ?"
        ovr_s = f"{ovr[r]:>4.0f}" if has_y[r] else "   ?"
        print(f"{r:>4} {age_s} {ovr_s} {('GK' if gk else 'outfield'):<8} "
              f"{cands[best]:<20} {xv[best]:>4.0f} {g[best]:>+6.2f} "
              f"{cands[second]:<20} {g[second]:>+6.2f} {hits / N_BOOT:>6.0%} {r2:>6.3f}")

    print()
    print("Reading: '+OVR' is the predicted rating gain from 5 more points in that stat; "
          "'boot' is how often the advice stays on top when the comparison group is resampled.")
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
