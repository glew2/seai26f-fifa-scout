"""Step 4: flag streaming scouting reports worth a closer look, as they arrive.

Approach: reuse step 1's "unusually good young player" measure. For each new
report, append it to the reference pool (fifa1000.csv plus the reports seen so
far), refit the age-expected OVR+ curve with step 1, and flag the player if he
is young and his age-adjusted surprise z beats a bar. The bar is the top 10%
of young players' z in fifa1000.csv. Each decision uses only past data.
"""
import json
import os

import numpy as np

from step1 import load, unusually_good_young, YOUNG_MAX_AGE
from step2 import load_guess

STREAM = os.path.join("..", "..", "..", "data", "stream_reports.csv")
TOP_FRACTION = 0.10


def main():
    header, X = load()
    s_header, S = load_guess(STREAM)
    S = S[:, [s_header.index(c) for c in header]]  # align columns
    ia, io = header.index("Age-"), header.index("OVR+")

    # Fixed bar from the historical data: top 10% of young players' z.
    _, _, age0, _, z0 = unusually_good_young(header, X)
    bar = np.quantile(z0[age0 <= YOUNG_MAX_AGE], 1 - TOP_FRACTION)
    print(f"Flag rule: age <= {YOUNG_MAX_AGE} and age-adjusted z >= {bar:.2f}")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'expected':>8} {'z':>6}  decision")

    pool, flagged = X, []
    for i, rep in enumerate(S):
        if np.isnan(rep[ia]) or np.isnan(rep[io]):
            print(f"{i:>5}  missing age/OVR -> skip")
            continue
        clean = np.where(np.isnan(rep), np.nanmean(pool, axis=0), rep)
        pool = np.vstack([pool, clean])
        _, ovr, age, exp, z = unusually_good_young(header, pool)
        flag = age[-1] <= YOUNG_MAX_AGE and z[-1] >= bar
        if flag:
            flagged.append(i)
        print(f"{i:>5} {age[-1]:>4.0f} {ovr[-1]:>4.0f} {exp[-1]:>8.1f} "
              f"{z[-1]:>6.2f}  {'LOOK CLOSER' if flag else '-'}")

    print(f"\nFlagged {len(flagged)} of {len(S)} reports.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
