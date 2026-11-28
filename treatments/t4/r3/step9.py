"""Step 9: spot scouting reports whose stats look like a data entry error.

Approach: reuse step1's loader and step2's ridge pipeline.
1. On fifa1000.csv, learn each column from all the other columns. Stats are
   strongly linked, for example PAC with Acceleration and Sprint Speed.
2. For each new report, compare each value with its prediction. Express the
   gap in units of that column's typical error on fifa1000 (a z-score).
3. A typo breaks these links, so one column shows a huge z. A value outside
   the range seen in fifa1000 is also suspicious.
   A report's suspicion = its largest |z|. Flag reports with |z| >= Z_FLAG.
"""
import json
import os

import numpy as np

from step1 import load_data
from step2 import candidate_models

SUSPECT_PATH = os.path.join("..", "..", "..", "data", "suspect_reports.csv")
Z_FLAG = 5.0
TOP_N = 10


def column_zscores(data, new):
    """|z| of each value in `new` versus a ridge prediction from its other columns."""
    z = np.zeros(new.shape)
    for j in range(data.shape[1]):
        X, y = np.delete(data, j, axis=1), data[:, j]
        model = candidate_models()["ridge"].fit(X, y)
        sd = (y - model.predict(X)).std() or 1.0
        z[:, j] = np.abs(new[:, j] - model.predict(np.delete(new, j, axis=1))) / sd
    return z


def main():
    header, data = load_data()
    _, new = load_data(SUSPECT_PATH)
    z = column_zscores(data, new)

    lo, hi = data.min(axis=0), data.max(axis=0)
    out_of_range = (new < lo) | (new > hi)
    score = z.max(axis=1) + 10.0 * out_of_range.any(axis=1)
    worst_col = z.argmax(axis=1)

    order = sorted(range(len(new)), key=lambda i: -score[i])
    suspects = [i for i in order if score[i] >= Z_FLAG][:TOP_N] or order[:1]

    print(f"Reference: {len(data)} players. Checking {len(new)} new reports.")
    print(f"Suspect if a stat is >= {Z_FLAG:.0f} typical errors away from what the "
          "player's other stats imply, or outside the range seen in fifa1000.\n")
    print(f"{'Row':>5} {'Score':>7}  {'Odd stat':>20} {'Value':>8} {'Expected':>9} {'Range?':>7}")
    for i in order[:max(len(suspects), 5)]:
        j = worst_col[i]
        X = np.delete(data, j, axis=1)
        model = candidate_models()["ridge"].fit(X, data[:, j])
        exp = model.predict(np.delete(new[i:i + 1], j, axis=1))[0]
        flag = "OUT" if out_of_range[i].any() else "ok"
        mark = " <- suspect" if i in suspects else ""
        print(f"{i:>5} {score[i]:>7.1f}  {header[j]:>20} {new[i, j]:>8.1f} {exp:>9.1f} {flag:>7}{mark}")

    print(f"\n{len(suspects)} suspect report(s).")
    print(json.dumps({"suspects": [int(i) for i in suspects]}))


if __name__ == "__main__":
    main()
