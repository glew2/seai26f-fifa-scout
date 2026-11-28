import statistics

from step1 import load, residual_scores


def main(n_stream=25, top_frac=0.10):
    header, rows = load()
    ovr_i, age_i = header.index("OVR+"), header.index("Age-")

    # Reference pool = established players; the stream = incoming reports.
    stream, ref = rows[:n_stream], rows[n_stream:]
    ages = [r[age_i] for r in ref]
    ovrs = [r[ovr_i] for r in ref]
    fit = statistics.linear_regression(ages, ovrs)
    pred = lambda a: fit.intercept + fit.slope * a
    sd = statistics.pstdev([o - pred(a) for a, o in zip(ages, ovrs)]) or 1

    # Cutoff: z-score of the top 10% of young reference players (same rule as step 1).
    median_age = statistics.median(ages)
    zref = residual_scores(ref, ovr_i, age_i)
    young_z = sorted((z for z, r in zip(zref, ref) if r[age_i] <= median_age), reverse=True)
    cutoff = young_z[int(len(young_z) * top_frac)]

    print(f"Rule: look closer if age <= {median_age:.0f} and OVR z-score vs. age trend >= {cutoff:.2f} "
          f"(top {top_frac:.0%} of young reference players)\n")
    flagged = 0
    for n, r in enumerate(stream, 1):
        age, ovr = r[age_i], r[ovr_i]
        z = (ovr - pred(age)) / sd
        ok = age <= median_age and z >= cutoff
        flagged += ok
        why = ("young and rated well above age norm" if ok else
               "too old for the prospect profile" if age > median_age else
               "not far enough above age norm")
        print(f"Report {n:2d} (row {n + 1}): age {age:.0f}, OVR {ovr:.0f}, z={z:+.2f} -> "
              f"{'WORTH A CLOSER LOOK' if ok else 'pass'} ({why})")
    print(f"\n{flagged} of {len(stream)} reports flagged.")


if __name__ == "__main__":
    main()
