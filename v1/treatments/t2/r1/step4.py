"""Step 4: Flag stream reports worth a closer look, one report at a time.

Approach: reuse step1's age-adjusted OVR score. As each report arrives, refit
the OVR ~ Age line on fifa1000.csv plus the reports seen so far (including this
one), and flag the player if he is young (age <= YOUNG_MAX_AGE) and his OVR is
at least Z_MIN standard deviations above what is expected for his age.
If a report's OVR is missing ('?'), step2's ridge model guesses it first.
"""
import json
import os

from step1 import load_rows, age_adjusted_scores, YOUNG_MAX_AGE
from step2 import load_guess_rows, fit_ridge, TARGET

STREAM_PATH = os.path.join("..", "..", "..", "data", "stream_reports.csv")
Z_MIN = 1.5  # roughly the top 7% of OVR relative to age


def main():
    base = load_rows()
    seen, flagged, predict = [], [], None
    print(f"Loaded {len(base)} reference players. Reading stream reports...")
    print(f"{'row':>5} {'age':>4} {'OVR':>6} {'z':>6}  decision")
    for i, r in enumerate(load_guess_rows(STREAM_PATH)):
        if r[TARGET] is None:
            if predict is None:
                predict = fit_ridge(base, [k for k in base[0] if k != TARGET])
            r[TARGET] = predict(r)
        seen.append(r)
        z = age_adjusted_scores(base + seen)[0][-1][1]
        hit = r["Age-"] <= YOUNG_MAX_AGE and z >= Z_MIN
        if hit:
            flagged.append(i)
            print(f"{i:>5} {int(r['Age-']):>4} {r[TARGET]:>6.1f} {z:>6.2f}  LOOK CLOSER")
    print(f"Flagged {len(flagged)} of {len(seen)} reports "
          f"(age <= {YOUNG_MAX_AGE}, age-adjusted z >= {Z_MIN}).")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
