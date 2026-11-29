"""step9.py - Spot new scouting reports whose stats look like a data entry error.

Approach (label budget: 50 players, none needed here):
  The question is about the free stats themselves, so no labels are bought.
  A data entry error usually shows up in one of these ways:
    - a value that is missing or not a number,
    - a value outside the possible range (ratings 1..99, star scales 1..5),
    - a fractional value in a column that is always a whole number in the pool,
    - a value that does not fit the player's other stats. Examples are a typo such as
      77 -> 7 or 77 -> 177, or a face stat that disagrees with its sub-stats.
  1. Read the 1,000-player pool and the 100 suspect reports. Columns are aligned by name.
  2. For every free column, fit a ridge model on the pool that predicts the column from
     all the other columns. Use 5-fold cross-validated residuals to learn how large
     an honest residual can be: the 99th percentile of |residual|, with a floor of 1 point.
  3. For each report, the consistency score of a column is
     |actual - predicted| / honest size. The report's model score is the maximum over
     its columns, and that column is the likely culprit.
  4. Add fixed penalties for the hard-rule violations listed above.
  5. Calibrate on the pool: a report is suspect if its total score beats the 99th
     percentile of the pool's own (cross-validated) scores. Report up to 10 suspects,
     most suspicious first.
"""
import csv
import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
RNG = 0
ALPHA = 1.0
RESID_Q = 99
POOL_Q = 99
MAX_OUT = 10
STAR_COLS = ("Weak foot", "Skill moves")
PEN_MISSING = 3.0
PEN_TEXT = 6.0
PEN_RANGE = 10.0
PEN_FRAC = 3.0


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[0], rows[1:]


def feature_names(header):
    return [h for h in header if not (h.endswith("+") or h.endswith("-"))]


def parse(rows, header, feats):
    """Return values (nan where bad) and flags: 0 ok, 1 missing, 2 non-numeric."""
    pos = {h: k for k, h in enumerate(header)}
    n, m = len(rows), len(feats)
    X = np.full((n, m), np.nan)
    flag = np.zeros((n, m), dtype=int)
    col_present = np.array([f in pos for f in feats])
    for i, r in enumerate(rows):
        for k, f in enumerate(feats):
            if f not in pos:
                continue
            j = pos[f]
            v = r[j].strip() if j < len(r) else ""
            if v in ("", "?", "NA", "nan", "NaN"):
                flag[i, k] = 1
                continue
            try:
                X[i, k] = float(v)
            except ValueError:
                flag[i, k] = 2
    return X, flag, col_present


def main():
    pheader, prows = read(PATH)
    feats = feature_names(pheader)
    P, _, _ = parse(prows, pheader, feats)
    sheader, srows = read(SUSPECT_PATH)
    S, sflag, present = parse(srows, sheader, feats)
    n_p, n_s, m = len(P), len(S), len(feats)
    print(f"Pool: {n_p} players; suspect reports: {n_s}; {m} free columns.")

    col_mean = np.nanmean(P, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    Pf = np.where(np.isnan(P), col_mean, P)

    # Facts the pool teaches about each column.
    is_int = np.array([np.all(np.abs(Pf[:, k] - np.round(Pf[:, k])) < 1e-9) for k in range(m)])
    lo = np.array([1.0 if f in STAR_COLS else 0.0 for f in feats])
    hi = np.array([5.0 if f in STAR_COLS else 99.0 for f in feats])
    lo = np.minimum(lo, Pf.min(0))
    hi = np.maximum(hi, Pf.max(0))

    # Hard-rule penalties for reports.
    rule = np.zeros((n_s, m))
    reason = [[""] * m for _ in range(n_s)]
    for i in range(n_s):
        for k in range(m):
            if not present[k]:
                continue
            if sflag[i, k] == 1:
                rule[i, k] = PEN_MISSING
                reason[i][k] = "missing"
            elif sflag[i, k] == 2:
                rule[i, k] = PEN_TEXT
                reason[i][k] = "not a number"
            else:
                v = S[i, k]
                if v < lo[k] or v > hi[k]:
                    rule[i, k] = PEN_RANGE
                    reason[i][k] = "out of range"
                elif is_int[k] and abs(v - round(v)) > 1e-9:
                    rule[i, k] = PEN_FRAC
                    reason[i][k] = "fractional"

    # For prediction, impute bad report cells with the pool mean; clip absurd values.
    Sf = np.where(np.isnan(S), col_mean, S)
    Sclip = np.clip(Sf, lo - 50, hi + 50)

    scaler = StandardScaler().fit(Pf)
    Ps = scaler.transform(Pf)
    Ss = scaler.transform(Sclip)

    folds = KFold(n_splits=5, shuffle=True, random_state=RNG)
    pool_z = np.zeros((n_p, m))
    rep_z = np.zeros((n_s, m))
    rep_pred = np.zeros((n_s, m))
    for k in range(m):
        others = [c for c in range(m) if c != k]
        y = Pf[:, k]
        if np.std(y) < 1e-9:
            continue
        cvp = cross_val_predict(Ridge(alpha=ALPHA), Ps[:, others], y, cv=folds)
        res = np.abs(y - cvp)
        scale = max(float(np.percentile(res, RESID_Q)), 1.0)
        pool_z[:, k] = res / scale
        mdl = Ridge(alpha=ALPHA).fit(Ps[:, others], y)
        rep_pred[:, k] = mdl.predict(Ss[:, others])
        ok = present[k] & (sflag[:, k] == 0)
        rep_z[:, k] = np.where(ok, np.abs(Sf[:, k] - rep_pred[:, k]) / scale, 0.0)

    pool_score = pool_z.max(1)
    thr = max(1.5, float(np.percentile(pool_score, POOL_Q)))
    print(f"Pool consistency scores: median {np.median(pool_score):.2f}, "
          f"{POOL_Q}th pct {np.percentile(pool_score, POOL_Q):.2f}; suspect threshold {thr:.2f}")

    cell = rep_z + rule
    total = cell.max(1) + 0.25 * np.sort(cell, axis=1)[:, -2]  # second-worst cell adds a bit
    culprit = cell.argmax(1)

    order = np.argsort(-total, kind="mergesort")
    suspects = [int(i) for i in order if total[i] > thr][:MAX_OUT]

    print(f"\n{'row':>4} {'score':>7}  {'column':>20} {'value':>8} {'expected':>9}  why")
    for i in order[:max(15, len(suspects))]:
        k = int(culprit[i])
        val = srows[i][sheader.index(feats[k])] if feats[k] in sheader and \
            sheader.index(feats[k]) < len(srows[i]) else ""
        why = reason[i][k] or "inconsistent with other stats"
        mark = "  <-- SUSPECT" if int(i) in suspects else ""
        print(f"{int(i):>4} {total[i]:>7.2f}  {feats[k]:>20} {val:>8} "
              f"{rep_pred[i, k]:>9.1f}  {why}{mark}")

    print(f"\nSuspect reports found: {len(suspects)}")
    if suspects:
        top = suspects[0]
        k = int(culprit[top])
        print(f"Most suspicious: row {top}, column '{feats[k]}' "
              f"(expected about {rep_pred[top, k]:.0f}).")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
