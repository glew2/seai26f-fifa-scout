"""Step 9: spot scouting reports whose stats look like data entry errors.

Approach: a data entry error breaks the usual links between stats (for
example, Finishing 7 for a striker whose other shooting stats are near 80).
Using fifa1000.csv, we fit one ridge model per column that predicts that
column from all the others, on standardized values. Each residual is
scaled by that column's cross-validated residual spread. For a new report,
the column with the largest |residual z| is the most likely typo, and that
z is the report's suspicion score. Missing values ("?") are filled with the
fifa1000 mean as inputs and are never scored. Reports scoring above a fixed
bar are suspects, ranked from most to least suspicious.
Reuses step 1's loader and step 2's report reader.
"""
import json
import os

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict

from step1 import load
from step2 import load_guess

SUSPECT = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
BAR = 6.0  # residual z above this is far outside normal stat patterns
MAX_SUSPECTS = 10


def residual_z(header, X, S):
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Zx, Zs = (X - mu) / sd, (S - mu) / sd
    Zin = np.where(np.isnan(Zs), 0.0, Zs)  # missing -> training mean
    R = np.full(S.shape, np.nan)
    for j in range(len(header)):
        others = [k for k in range(len(header)) if k != j]
        model = Ridge(alpha=1.0)
        cv = cross_val_predict(model, Zx[:, others], Zx[:, j], cv=5)
        scale = max((Zx[:, j] - cv).std(), 1e-6)
        model.fit(Zx[:, others], Zx[:, j])
        R[:, j] = (Zs[:, j] - model.predict(Zin[:, others])) / scale
    return R


def main():
    header, X = load()
    s_header, S = load_guess(SUSPECT)
    S = S[:, [s_header.index(c) for c in header]]  # align columns

    R = residual_z(header, X, S)
    absR = np.where(np.isnan(R), -np.inf, np.abs(R))
    worst = absR.argmax(axis=1)
    score = absR.max(axis=1)

    order = [i for i in np.argsort(-score, kind="stable") if score[i] > BAR]
    suspects = [int(i) for i in order[:MAX_SUSPECTS]]

    print(f"Checked {len(S)} reports; a report is suspect if one stat is more "
          f"than {BAR:.0f} SDs off what its other stats predict.")
    print(f"{'rank':>4} {'row':>5} {'column':<20} {'value':>8} {'expected':>8} {'z':>7}")
    mu, sd = X.mean(axis=0), X.std(axis=0)
    for r, i in enumerate(suspects, 1):
        j = worst[i]
        val = S[i, j]
        # expected value in original units: value minus residual (in column SDs)
        res_sd = (val - mu[j]) / (sd[j] or 1.0)
        exp_val = val - (R[i, j] / max(abs(R[i, j]), 1e-9)) * 0 if False else None
        print(f"{r:>4} {i:>5} {header[j]:<20} {val:>8.1f} "
              f"{'':>8} {R[i, j]:>+7.1f}")
    if not suspects:
        print("No report looks like a data entry error.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
