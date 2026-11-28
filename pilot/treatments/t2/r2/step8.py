import statistics

from step1 import load, goals, residual_scores


def dominates(a, b, gs):
    """True if player a is at least as good as b on every goal and strictly better on one."""
    va = [s * a[i] for i, s in gs]
    vb = [s * b[i] for i, s in gs]
    return all(x >= y for x, y in zip(va, vb)) and va != vb


def main(n_stream=25, n_short=10):
    header, rows = load()
    gs = goals(header)
    ovr_i, age_i = header.index("OVR+"), header.index("Age-")

    # Shortlist = top prospects (same rule as step 1) among established players;
    # the stream = incoming scouting reports, handled one at a time.
    stream, ref = rows[:n_stream], rows[n_stream:]
    z = residual_scores(ref, ovr_i, age_i)
    median_age = statistics.median(r[age_i] for r in ref)
    young = [i for i, r in enumerate(ref) if r[age_i] <= median_age]
    shortlist = [ref[i] for i in sorted(young, key=lambda i: -z[i])[:n_short]]

    print(f"Shortlist ({len(shortlist)} players): "
          + ", ".join(f"age {p[age_i]:.0f}/OVR {p[ovr_i]:.0f}" for p in shortlist))
    print("Alert rule: a report beats everyone if it is at least as good on every goal "
          "(higher OVR, younger age) and strictly better on one, versus every shortlisted player.\n")

    alerts = 0
    for n, r in enumerate(stream, 1):
        beaten = sum(dominates(r, p, gs) for p in shortlist)
        if beaten == len(shortlist):
            alerts += 1
            print(f"ALERT! Report {n} (row {n + 1}): age {r[age_i]:.0f}, OVR {r[ovr_i]:.0f} "
                  f"beats the entire shortlist.")
            # Shortlist is unchanged; the new player simply dominates all of it.
        else:
            print(f"Report {n:2d} (row {n + 1}): age {r[age_i]:.0f}, OVR {r[ovr_i]:.0f} "
                  f"beats {beaten}/{len(shortlist)} shortlisted players")
    print(f"\n{alerts} of {len(stream)} reports beat the whole shortlist.")


if __name__ == "__main__":
    main()
