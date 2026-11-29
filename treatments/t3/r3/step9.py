"""Step 9: spot new scouting reports whose stats look like a data entry error.

Approach (no labels needed - the goals are not used, so no budget is spent):
1. Read the free columns of the 1,000 pool players (the reference) and the
   100 reports in suspect_reports.csv.
2. Hard checks: a value is impossible or very unlikely if it
   - is missing or not a number,
   - falls outside the range seen in the pool (e.g. a rating above 99,
     a negative value, or Weak foot / Skill moves outside 1-5).
   Distance outside the range is measured in robust pool standard deviations.
3. Consistency checks: the stats of a real player hang together. PAC goes
   with Acceleration and Sprint Speed, the GK stats go together, and so on.
   For every column, a ridge model predicts it from all the other columns,
   trained on the pool. Out-of-fold pool residuals give a robust (MAD) error
   scale per column. A report's residual z-score shows how far each value
   is from what the rest of its stats imply. A typo (extra digit, swapped
   digits, value in the wrong column) gives a huge z in one column.
4. Suspicion of a report = the largest of its range and consistency scores.
   The threshold is calibrated on the pool itself: a report is suspect when
   its score beats the 99th percentile of out-of-fold pool scores (and at
   least 5). Up to 10 suspects are returned, most suspicious first.
"""
import csv
import json
import os

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

POOL_PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
SEED = 0
MAX_OUT = 10
MIN_THRESH = 5.0
MISSING_SCORE = 6.0


def num(s):
    try:
        v = float(str(s).strip())
        return v if np.isfinite(v) else np.nan
    except ValueError:
        return np.nan


def read(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return [h.strip() for h in rows[0]], rows[1:]


def matrix(header, rows, feats):
    pos = {h: i for i, h in enumerate(header)}
    X = np.full((len(rows), len(feats)), np.nan)
    for r, row in enumerate(rows):
        for c, name in enumerate(feats):
            i = pos.get(name)
            if i is not None and i < len(row):
                X[r, c] = num(row[i])
    return X


def robust_scale(v):
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 1.0
    s = 1.4826 * np.median(np.abs(v - np.median(v)))
    if s <= 1e-9:
        s = v.std()
    return float(max(s, 0.5))


def main():
    ph, prow = read(POOL_PATH)
    sh, srow = read(SUSPECT_PATH)
    feats = [h for h in ph if not (h.endswith("+") or h.endswith("-"))]
    Xp = matrix(ph, prow, feats)
    Xs = matrix(sh, srow, feats)
    n, m, d = len(Xp), len(Xs), len(feats)
    print(f"Pool: {n} players; suspect reports: {m}; free columns: {d}")

    med = np.nanmedian(Xp, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Pp = np.where(np.isnan(Xp), med, Xp)
    miss_s = np.isnan(Xs)
    Ps = np.where(miss_s, med, Xs)

    # ---- Range checks ----
    lo, hi = Pp.min(0), Pp.max(0)
    col_scale = np.array([robust_scale(Pp[:, c]) for c in range(d)])
    below = np.clip(lo - Ps, 0, None) / col_scale
    above = np.clip(Ps - hi, 0, None) / col_scale
    range_z = np.where((below > 0) | (above > 0), 3.0 + below + above, 0.0)
    range_z[miss_s] = MISSING_SCORE

    # ---- Consistency checks: predict each column from the others ----
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    resid_s = np.zeros((m, d))
    resid_p = np.zeros((n, d))
    pred_s = np.zeros((m, d))
    for c in range(d):
        others = [k for k in range(d) if k != c]
        model = make_pipeline(StandardScaler(),
                              RidgeCV(alphas=np.logspace(-2, 3, 15)))
        yp = Pp[:, c]
        oof = cross_val_predict(model, Pp[:, others], yp, cv=cv)
        rp = yp - oof
        s = robust_scale(rp)
        model.fit(Pp[:, others], yp)
        pred_s[:, c] = model.predict(Ps[:, others])
        resid_p[:, c] = rp / s
        resid_s[:, c] = (Ps[:, c] - pred_s[:, c]) / s
    cons_z = np.abs(resid_s)
    cons_z[miss_s] = 0.0  # missing handled above

    # ---- Combine ----
    col_score = np.maximum(range_z, cons_z)
    score = col_score.max(1)
    worst = col_score.argmax(1)

    pool_score = np.abs(resid_p).max(1)
    thresh = max(MIN_THRESH, float(np.percentile(pool_score, 99)))
    print(f"Suspicion threshold (99th pct of pool scores, at least "
          f"{MIN_THRESH:.0f}): {thresh:.2f}")

    order = np.argsort(-score)
    suspects = [int(i) for i in order if score[i] >= thresh][:MAX_OUT]

    print("\nMost suspicious reports (row in suspect_reports.csv):")
    print(f"{'row':>4} {'score':>7} {'column':>20} {'value':>8} {'expected':>9} "
          f"{'pool range':>13}  2nd column")
    for i in order[:15]:
        c = int(worst[i])
        val = "missing" if miss_s[i, c] else f"{Xs[i, c]:.1f}"
        second = np.argsort(-col_score[i])[1]
        flag = " *" if int(i) in suspects else ""
        print(f"{i:>4} {score[i]:>7.1f} {feats[c]:>20} {val:>8} "
              f"{pred_s[i, c]:>9.1f} {lo[c]:>6.0f}-{hi[c]:<6.0f} "
              f"{feats[second]} ({col_score[i, second]:.1f}){flag}")

    print(f"\n{len(suspects)} report(s) flagged as likely data entry errors (*).")
    for i in suspects:
        c = int(worst[i])
        val = "missing" if miss_s[i, c] else f"{Xs[i, c]:g}"
        print(f"  row {i}: {feats[c]} = {val}, but his other stats suggest "
              f"about {pred_s[i, c]:.0f}")
    print("Labels used: 0 (the check only needs the free columns)")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
