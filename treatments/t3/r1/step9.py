"""Step 9: Spot players whose stats look like a data entry error.

Approach:
  1. Learn how the columns hang together from the 1,000 known players
     (fifa1000.csv). For every column, fit a ridge regression that predicts
     it from all the other columns. Cross-validation gives honest residuals,
     and their robust spread (MAD) says how far off a normal value can be.
  2. For each new report in suspect_reports.csv, predict every column from
     the others. A typo in one cell makes that cell far from its prediction,
     so it gets a large z-score (residual / normal spread).
  3. Hard checks catch impossible values outright:
       - skill stats and OVR outside 1-99,
       - Weak foot / Skill moves outside 1-5 or not whole numbers,
       - Age outside 14-45.
     These get a very high score.
  4. A report's suspicion score is its worst column z-score. The bar for
     "suspect" is set from the known players: the 99.5th percentile of
     their own (cross-validated) worst z-scores, so almost no clean
     player would be flagged.
  5. Up to 10 reports above the bar are listed, most suspicious first,
     with the column that looks wrong and the value it was expected to have.
"""
import csv
import json
import os

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = os.path.join("..", "..", "..", "data", "fifa1000.csv")
SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
TARGET = "OVR+"
AGE = "Age-"
STAR_COLS = {"Weak foot", "Skill moves"}
SEED = 0
TOP_N = 10
BAR_PERCENTILE = 99.5
MIN_BAR = 5.0
HARD_SCORE = 50.0
MIN_SPREAD = 0.5
ALPHAS = np.logspace(-3, 3, 13)


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        v = float(x)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if r and any(c.strip() for c in r):
                vals = [to_float(x) for x in r] + [np.nan] * max(0, len(header) - len(r))
                rows.append(vals[:len(header)])
    return header, np.array(rows, dtype=float)


def make_model():
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), RidgeCV(alphas=ALPHAS))


def hard_problem(h, v):
    """Return (score, reason) if the value is impossible, else (0, None)."""
    if np.isnan(v):
        return 0.0, None
    if h in STAR_COLS:
        if v < 1 or v > 5 or v != round(v):
            return HARD_SCORE + abs(v - np.clip(v, 1, 5)), f"{h} = {v:g} (must be 1-5)"
    elif h == AGE:
        if v < 14 or v > 45:
            return HARD_SCORE + abs(v - np.clip(v, 14, 45)), f"{h} = {v:g} (impossible age)"
    else:
        if v < 1 or v > 99:
            return HARD_SCORE + abs(v - np.clip(v, 1, 99)), f"{h} = {v:g} (must be 1-99)"
    return 0.0, None


def main():
    header, R = load(DATA)
    s_header, S_raw = load(SUSPECT)
    s_col = {h: i for i, h in enumerate(s_header)}
    p = len(header)

    # Suspect matrix in reference column order.
    S = np.full((S_raw.shape[0], p), np.nan)
    for j, h in enumerate(header):
        if h in s_col:
            S[:, j] = S_raw[:, s_col[h]]

    print(f"Loaded {R.shape[0]} reference players from {DATA}")
    print(f"Loaded {S.shape[0]} reports to check from {SUSPECT}")
    print()

    cv = KFold(5, shuffle=True, random_state=SEED)
    Z_ref = np.zeros_like(R)
    Z_sus = np.zeros_like(S)
    pred_sus = np.full_like(S, np.nan)
    spreads = np.ones(p)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        y = R[:, j]
        ok = ~np.isnan(y)
        Xr = R[:, others]
        model = make_model()
        oof = cross_val_predict(model, Xr[ok], y[ok], cv=cv)
        res = y[ok] - oof
        spread = 1.4826 * np.median(np.abs(res - np.median(res)))
        spread = max(spread, MIN_SPREAD)
        spreads[j] = spread
        zr = np.zeros(len(y))
        zr[ok] = np.abs(res) / spread
        Z_ref[:, j] = zr
        model.fit(Xr[ok], y[ok])
        ps = model.predict(S[:, others])
        pred_sus[:, j] = ps
        with np.errstate(invalid="ignore"):
            Z_sus[:, j] = np.nan_to_num(np.abs(S[:, j] - ps) / spread, nan=0.0)

    ref_worst = Z_ref.max(axis=1)
    bar = max(MIN_BAR, float(np.percentile(ref_worst, BAR_PERCENTILE)))
    print(f"Normal spread learned for {p} columns (median spread {np.median(spreads):.2f} points)")
    print(f"Suspect bar: worst-column z >= {bar:.2f} "
          f"({BAR_PERCENTILE}th percentile of known players' worst z)")
    print()

    scores = np.zeros(S.shape[0])
    reasons = []
    for i in range(S.shape[0]):
        best_score, best_reason = 0.0, ""
        for j, h in enumerate(header):
            hs, hr = hard_problem(h, S[i, j])
            if hs > best_score:
                best_score, best_reason = hs, hr
        j = int(np.argmax(Z_sus[i]))
        z = float(Z_sus[i, j])
        if z > best_score:
            best_score = z
            best_reason = (f"{header[j]} = {S[i, j]:g}, expected about {pred_sus[i, j]:.0f} "
                           f"from his other stats")
        # Small boost for multiple odd cells, so the worst one still dominates.
        extra = np.sort(Z_sus[i])[::-1][1:3]
        scores[i] = best_score + 0.01 * float(extra.sum())
        reasons.append(best_reason)

    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    print("Most unusual reports:")
    print(f"{'rank':>4} {'row':>5} {'score':>7} {'suspect?':>8}  reason")
    for rank, i in enumerate(order[:15], 1):
        flag = "yes" if scores[i] >= bar else "no"
        print(f"{rank:>4} {i:>5} {scores[i]:>7.2f} {flag:>8}  {reasons[i]}")
    print()

    suspects = [int(i) for i in order if scores[i] >= bar][:TOP_N]
    print(f"Reports above the bar: {int((scores >= bar).sum())} of {len(scores)}")
    if suspects:
        i = suspects[0]
        print(f"Answer: row {i} looks most like a data entry error: {reasons[i]}.")
    else:
        print("Answer: no report stands out as a likely data entry error.")
    print()
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
