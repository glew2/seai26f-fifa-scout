"""Step 4: Flag new scouting reports worth a closer look, one at a time.

Approach
--------
Reports arrive one by one in file order. Each one gets a decision right
away. The decision uses only fifa1000.csv and the reports seen so far, so
no later report can change an earlier decision.

A report is "worth a closer look" if either rule holds:

  A. Young standout (same idea as step 1). The player is young (age at or
     below the young cutoff) and his OVR+ is unusually high for his age:
     z = (OVR - expected OVR at that age) / robust residual sd >= Z_CUT.
  B. Elite now. His OVR+ is at or above the 95th percentile of every
     player known so far (fifa1000 plus earlier reports).

The age curve, residual spread, young cutoff and elite cutoff are refit on
the growing pool after each report. Each report joins the pool only after
its own decision.

If a report has no OVR+ (blank or "?"), it is estimated from the player's
other stats. The estimator is a gradient boosting model, as in step 2,
trained once on fifa1000.csv. If age is missing, only rule B is used.
"""

import csv
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

TRAIN_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TARGET = "OVR+"
AGE = "Age-"
Z_CUT = 1.5          # how unusual for his age a young player must be
ELITE_PCT = 95.0     # percentile of known OVR that counts as elite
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
    """Quadratic fit of OVR on age, with a robust residual sd (as in step 1)."""
    m = ~(np.isnan(age) | np.isnan(ovr))
    coefs = np.polyfit(age[m], ovr[m], deg=2)
    r = ovr[m] - np.polyval(coefs, age[m])
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    sd = mad if mad > 1e-9 else (np.std(r) if np.std(r) > 1e-9 else 1.0)
    return coefs, sd


def main():
    header, train = load_csv(TRAIN_PATH)
    col = {h: i for i, h in enumerate(header)}
    feats = [h for h in header if h != TARGET]

    # Estimator for a missing OVR+, trained on the base data only.
    y = train[:, col[TARGET]]
    keep = ~np.isnan(y)
    est = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                        max_leaf_nodes=15, l2_regularization=1.0,
                                        random_state=SEED)
    est.fit(train[keep][:, [col[h] for h in feats]], y[keep])

    s_header, stream = load_csv(STREAM_PATH)
    s_col = {h: i for i, h in enumerate(s_header)}
    print(f"Base data: {len(train)} players. Stream: {len(stream)} reports.")

    # The known pool: fifa1000 plus reports already decided.
    pool_ovr = list(train[:, col[TARGET]])
    pool_age = list(train[:, col[AGE]])

    flagged = []
    print(f"\n{'row':>4} {'age':>4} {'OVR':>6} {'expOVR':>7} {'z':>6} "
          f"{'young<=':>7} {'elite>=':>7}  decision")
    for i, rep in enumerate(stream):
        # Line the report up with the training columns, by name.
        x = np.array([rep[s_col[h]] if h in s_col else np.nan for h in feats])
        ovr = rep[s_col[TARGET]] if TARGET in s_col else np.nan
        estimated = False
        if np.isnan(ovr):
            ovr = float(est.predict(x.reshape(1, -1))[0])
            estimated = True
        age = rep[s_col[AGE]] if AGE in s_col else np.nan

        # Refit the reference on everything known before this report.
        po, pa = np.array(pool_ovr), np.array(pool_age)
        coefs, sd = age_model(pa, po)
        va = pa[~np.isnan(pa)]
        young_cut = max(23.0, float(np.percentile(va, 25)))
        elite_cut = float(np.percentile(po[~np.isnan(po)], ELITE_PCT))

        reasons = []
        exp_ovr, z = np.nan, np.nan
        if not np.isnan(age):
            exp_ovr = float(np.polyval(coefs, age))
            z = (ovr - exp_ovr) / sd
            if age <= young_cut and z >= Z_CUT:
                reasons.append("young standout")
        if ovr >= elite_cut:
            reasons.append("elite OVR")

        if reasons:
            flagged.append(i)
        tag = ("LOOK: " + ", ".join(reasons)) if reasons else "pass"
        if estimated:
            tag += " (OVR estimated)"
        age_s = f"{age:>4.0f}" if not np.isnan(age) else "   ?"
        print(f"{i:>4} {age_s} {ovr:>6.1f} {exp_ovr:>7.1f} {z:>6.2f} "
              f"{young_cut:>7g} {elite_cut:>7.1f}  {tag}")

        # Only now does this report join the pool.
        pool_ovr.append(ovr)
        pool_age.append(age)

    print(f"\nFlagged {len(flagged)} of {len(stream)} reports for a closer look.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
