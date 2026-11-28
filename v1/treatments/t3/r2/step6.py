"""Step 6: A simple rule of thumb for spotting a future star.

Approach
--------
1. "Future star" uses the idea from step 1. A player is a star if he is young
   (age at or below the young cutoff: 23, or the lower age quartile if
   higher) and his OVR+ is unusually high for his age. That means
   z = (OVR - expected OVR at that age) / robust residual sd >= Z_CUT.
   OVR+ is used only to define this label, never inside the rule.
2. Candidate conditions:
   - "Age- <= t" for each whole age up to the young cutoff;
   - "stat >= t" or "stat <= t" for every other column (except OVR+), with t
     a rounded percentile of that column among young players.
3. Every rule of the form "Age- <= a AND cond1 [AND cond2]" is scored by F1,
   which balances catching stars (recall) with not flagging too many others
   (precision). The search is exhaustive. Pair counts come from matrix
   products, so it runs fast.
4. Simpler is better. The 2-condition rule is kept unless a 3-condition rule
   beats its F1 by at least MIN_GAIN.
5. Honesty check: the whole search is repeated inside 5-fold
   cross-validation. Each rule is found on 4/5 of the players and scored on
   the unseen 1/5.
"""

import csv
import json
import os

import numpy as np
from sklearn.model_selection import KFold

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"
Z_CUT = 1.5
MIN_POS = 15          # if fewer stars than this, relax Z_CUT
PCTS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
MIN_SUPPORT = 5       # a rule must flag at least this many players
MIN_GAIN = 0.02       # F1 gain needed to justify a third condition
SEED = 0


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def age_model(age, ovr):
    m = ~(np.isnan(age) | np.isnan(ovr))
    coefs = np.polyfit(age[m], ovr[m], deg=2)
    r = ovr[m] - np.polyval(coefs, age[m])
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    sd = mad if mad > 1e-9 else (np.std(r) if np.std(r) > 1e-9 else 1.0)
    return coefs, sd


def nice(v):
    v = float(v)
    return int(round(v)) if abs(v - round(v)) < 1e-9 else round(v, 2)


def build_conditions(X, feats, young_mask):
    """Candidate single-stat conditions with thresholds from young players."""
    conds, cols = [], []
    for j, f in enumerate(feats):
        v = X[young_mask, j]
        v = v[~np.isnan(v)]
        if len(v) == 0:
            continue
        thr = np.unique(np.round(np.percentile(v, PCTS)))
        for t in thr:
            for op in (">=", "<="):
                conds.append((f, op, float(t)))
                cols.append(j)
    return conds, np.array(cols)


def eval_conds(X, conds, cols):
    """Boolean matrix (players x conditions); NaN never satisfies a condition."""
    M = np.zeros((len(X), len(conds)), dtype=bool)
    for k, (f, op, t) in enumerate(conds):
        v = X[:, cols[k]]
        with np.errstate(invalid="ignore"):
            M[:, k] = (v >= t) if op == ">=" else (v <= t)
    return M


def apply_rule(rule, X, age, fidx):
    ok = np.ones(len(X), dtype=bool)
    for f, op, t in rule:
        v = age if f == AGE else X[:, fidx[f]]
        with np.errstate(invalid="ignore"):
            ok &= (v <= t) if op == "<=" else (v >= t)
    return ok


def search(X, age, y, feats, young_cut):
    """Exhaustive search for 'Age<=a AND c1 [AND c2]'. Returns best 2- and 3-cond rules."""
    young = (~np.isnan(age)) & (age <= young_cut)
    conds, cols = build_conditions(X, feats, young)
    M = eval_conds(X, conds, cols)
    n_pos = int(y.sum())
    ages = np.unique(np.floor(age[young]))
    best = {2: (-1.0, None), 3: (-1.0, None)}
    same_feat = cols[:, None] == cols[None, :]
    for a in ages:
        r = (~np.isnan(age)) & (age <= a)
        if r.sum() < MIN_SUPPORT:
            continue
        Mr = M[r].astype(np.float32)
        Mp = M[r & y].astype(np.float32)
        P = Mr.T @ Mr
        TP = Mp.T @ Mp
        F1 = np.where(P >= MIN_SUPPORT, 2 * TP / (P + n_pos), -1.0)
        # Single stat (diagonal) -> 2 conditions in total.
        d = np.diag(F1)
        k = int(np.argmax(d))
        if d[k] > best[2][0] + 1e-12:
            best[2] = (float(d[k]), [(AGE, "<=", float(a)), conds[k]])
        # Two different stats -> 3 conditions in total.
        F = np.triu(F1, 1)
        F[same_feat] = -1.0
        F[np.tril_indices_from(F)] = -1.0
        idx = np.unravel_index(int(np.argmax(F)), F.shape)
        if F[idx] > best[3][0] + 1e-12:
            best[3] = (float(F[idx]), [(AGE, "<=", float(a)), conds[idx[0]], conds[idx[1]]])
    return best


def choose(best):
    f2, r2 = best[2]
    f3, r3 = best[3]
    if r3 is not None and (r2 is None or f3 >= f2 + MIN_GAIN):
        return r3, f3
    return r2, f2


def scores(pred, y):
    tp = int((pred & y).sum())
    p = int(pred.sum())
    prec = tp / p if p else 0.0
    rec = tp / y.sum() if y.sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return prec, rec, f1, p, tp


def fmt_rule(rule):
    return "  AND  ".join(f"{f} {op} {nice(t)}" for f, op, t in rule)


def main():
    header, data = load_csv(DATA_PATH)
    col = {h: i for i, h in enumerate(header)}
    ovr = data[:, col[TARGET]]
    age = data[:, col[AGE]]
    feats = [h for h in header if h not in (TARGET, AGE)]
    fidx = {f: j for j, f in enumerate(feats)}
    X = data[:, [col[h] for h in feats]]
    print(f"Loaded {len(data)} players; searching over {len(feats)} stats plus age.")

    # Label: young and unusually good for his age (as in step 1).
    coefs, sd = age_model(age, ovr)
    with np.errstate(invalid="ignore"):
        z = (ovr - np.polyval(coefs, age)) / sd
    va = age[~np.isnan(age)]
    young_cut = max(23.0, float(np.percentile(va, 25)))
    zc = Z_CUT
    while True:
        with np.errstate(invalid="ignore"):
            y = (age <= young_cut) & (z >= zc) & ~np.isnan(ovr)
        if y.sum() >= MIN_POS or zc <= 0.5:
            break
        zc -= 0.25
    print(f"Future star = age <= {young_cut:g} and OVR at least {zc:g} robust sd above "
          f"the typical OVR for his age: {int(y.sum())} players "
          f"({100 * y.mean():.1f}% of all).")

    # Honest check: the search is repeated inside cross-validation.
    cv_f1, cv_prec, cv_rec = [], [], []
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        rule_cv, _ = choose(search(X[tr], age[tr], y[tr], feats, young_cut))
        pred = apply_rule(rule_cv, X[te], age[te], fidx)
        p, r, f, _, _ = scores(pred, y[te])
        cv_prec.append(p); cv_rec.append(r); cv_f1.append(f)
        print(f"  fold rule: {fmt_rule(rule_cv)}  -> held-out F1 {f:.2f}")
    print(f"Cross-validated: precision {np.mean(cv_prec):.2f}, recall {np.mean(cv_rec):.2f}, "
          f"F1 {np.mean(cv_f1):.2f}")

    # Final rule from all players.
    best = search(X, age, y, feats, young_cut)
    for k in (2, 3):
        if best[k][1] is not None:
            print(f"Best {k}-condition rule: {fmt_rule(best[k][1])}  (F1 {best[k][0]:.3f})")
    rule, _ = choose(best)
    rule = [(f, op, nice(t)) for f, op, t in rule]

    pred = apply_rule(rule, X, age, fidx)
    prec, rec, f1, p, tp = scores(pred, y)
    print("\nRule of thumb (all must hold):")
    for f, op, t in rule:
        print(f"  {f} {op} {t}")
    print(f"On the data it flags {p} players; {tp} are future stars "
          f"(precision {prec:.2f} vs base rate {y.mean():.2f}, "
          f"recall {rec:.2f}, F1 {f1:.2f}).")

    rows = np.where(pred)[0]
    print("\nPlayers the rule flags (row, age, OVR, star?):")
    for i in rows[:25]:
        print(f"  row {i:>4}  age {age[i]:>3.0f}  OVR {ovr[i]:>3.0f}  "
              f"{'STAR' if y[i] else '-'}")
    if len(rows) > 25:
        print(f"  ... and {len(rows) - 25} more")

    print(json.dumps({"rule": [[f, op, t] for f, op, t in rule]}))


if __name__ == "__main__":
    main()
