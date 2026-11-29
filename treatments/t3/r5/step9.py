"""step9.py - Spot players whose stats look like a data entry error.

Goals (OVR+, Age-) are hidden, but this question needs no labels. Data entry
errors show up in the free columns, so no label budget is spent here.

Plan:
  1. Read the free columns of the 1,000 scout players. They are the "clean"
     reference data. Read the 100 suspect reports with the same columns.
  2. Hard checks on each report:
       - a value that is missing or not a number,
       - a stat outside 0-99,
       - "Weak foot" or "Skill moves" outside 1-5, or not a whole number,
       - a value far outside the range seen in the scout data.
  3. Soft checks: FIFA-style stats hang together. Face stats follow from the
     detailed stats, and goalkeeper face stats copy the GK columns. So for every
     column we learn to predict it from all the other columns on scout data:
       - a random forest (its out-of-bag predictions give honest residuals),
       - a ridge regression (5-fold out-of-fold residuals).
     A residual is scaled by the robust spread (MAD) of that column's residuals
     on scout data. A cell is only suspicious when BOTH models agree, so we
     take the smaller of the two |z| values. This avoids blaming a cell that
     one model just predicts badly.
  4. Suspicion of a report = hard-error points + its largest cell |z|.
     Reports with a hard error or a large z (>= Z_CUT) are listed, most
     suspicious first, up to 10.
"""
import csv
import json
import os

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATH = os.path.join("..", "..", "..", "data", "scout1000.csv")
SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
SEED = 0
Z_CUT = 6.0
MAX_OUT = 10
SMALL = ("Weak foot", "Skill moves")


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path, names=None):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    if names is None:
        names = [h for h in header if not (h.endswith("+") or h.endswith("-"))]
    pos = {h: i for i, h in enumerate(header)}
    X = np.array([[to_float(r[pos[c]]) if c in pos and pos[c] < len(r) else np.nan
                   for c in names] for r in rows[1:]], dtype=float)
    return names, X


def mad_scale(r):
    r = r[np.isfinite(r)]
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    if s < 1e-6:
        s = np.std(r) if np.std(r) > 1e-6 else 1.0
    return max(s, 0.5)  # stats are whole numbers; do not trust a tinier spread


def main():
    names, X = load(PATH)
    _, S = load(SUSPECT_PATH, names)
    n, m, p = len(X), len(S), len(names)
    print(f"Loaded {n} scout players and {m} suspect reports, {p} free columns.")
    print("No labels are needed for this question (0 / 50 used).")

    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    r, c = np.where(np.isnan(X))
    X[r, c] = mu[c]
    lo_ref, hi_ref = X.min(0), X.max(0)
    span = np.maximum(hi_ref - lo_ref, 1.0)

    # --- Hard checks ---
    hard = np.zeros(m)
    reasons = [[] for _ in range(m)]
    for i in range(m):
        for j, nm in enumerate(names):
            v = S[i, j]
            if np.isnan(v):
                hard[i] += 10
                reasons[i].append(f"{nm} missing/not a number")
                continue
            if nm in SMALL:
                if v < 1 or v > 5 or v != round(v):
                    hard[i] += 20
                    reasons[i].append(f"{nm}={v:g} (must be 1-5)")
                    continue
            elif v < 0 or v > 99:
                hard[i] += 20
                reasons[i].append(f"{nm}={v:g} (outside 0-99)")
                continue
            if v < lo_ref[j] - 0.25 * span[j] or v > hi_ref[j] + 0.25 * span[j]:
                hard[i] += 5
                reasons[i].append(f"{nm}={v:g} (far outside scout range "
                                  f"{lo_ref[j]:g}-{hi_ref[j]:g})")

    Sf = S.copy()
    r, c = np.where(np.isnan(Sf))
    Sf[r, c] = mu[c]
    Sf = np.clip(Sf, lo_ref - 0.25 * span, hi_ref + 0.25 * span)  # limit leverage

    # --- Soft checks: predict each column from the others ---
    Z = np.zeros((m, p))
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        A, y, B = X[:, others], X[:, j], Sf[:, others]
        if np.std(y) < 1e-9:
            continue
        rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, oob_score=True,
                                   random_state=SEED, n_jobs=-1).fit(A, y)
        s_rf = mad_scale(y - rf.oob_prediction_)
        z_rf = (S[:, j] - rf.predict(B)) / s_rf

        oof = np.zeros(n)
        for tr, te in kf.split(A):
            mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))
            oof[te] = mdl.fit(A[tr], y[tr]).predict(A[te])
        rg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11))).fit(A, y)
        s_rg = mad_scale(y - oof)
        z_rg = (S[:, j] - rg.predict(B)) / s_rg

        same_sign = np.sign(z_rf) == np.sign(z_rg)
        Z[:, j] = np.where(same_sign, np.sign(z_rf) * np.minimum(np.abs(z_rf), np.abs(z_rg)), 0.0)
    Z = np.nan_to_num(Z)

    absZ = np.abs(Z)
    worst = absZ.argmax(1)
    zmax = absZ.max(1)
    score = hard + zmax

    order = np.argsort(-score)
    print(f"\nMost suspicious reports (hard-error points + largest |z|):")
    print(f"{'rank':>4} {'row':>4} {'score':>7} {'max|z|':>7}  worst cell / reasons")
    for rk, i in enumerate(order[:15], 1):
        j = worst[i]
        cell = f"{names[j]}={S[i, j]:g} (z {Z[i, j]:+.1f})"
        why = "; ".join(reasons[i][:3])
        print(f"{rk:>4} {i:>4} {score[i]:>7.1f} {zmax[i]:>7.1f}  {cell}"
              + (f" | {why}" if why else ""))

    suspects = [int(i) for i in order if hard[i] > 0 or zmax[i] >= Z_CUT][:MAX_OUT]
    if not suspects:
        suspects = [int(i) for i in order[:3]]
    print(f"\nTypical report max|z| (median): {np.median(zmax):.1f}; cut-off {Z_CUT:.1f}")
    print(f"Flagged {len(suspects)} report(s) as likely data entry errors.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
