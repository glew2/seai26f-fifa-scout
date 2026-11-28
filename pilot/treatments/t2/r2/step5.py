import random
import statistics

from step1 import load, residual_scores


def main(n_top=10, n_perm=10000):
    header, rows = load()
    ovr_i, age_i = header.index("OVR+"), header.index("Age-")

    z = residual_scores(rows, ovr_i, age_i)
    median_age = statistics.median(r[age_i] for r in rows)
    young = [i for i, r in enumerate(rows) if r[age_i] <= median_age]
    top = sorted(young, key=lambda i: -z[i])[:n_top]
    top_set = set(top)
    rest = [i for i in young if i not in top_set]

    ovr = lambda ids: [rows[i][ovr_i] for i in ids]
    gap = statistics.fmean(ovr(top)) - statistics.fmean(ovr(rest))

    # Permutation test: how often would n_top randomly chosen young players
    # beat the rest of the young players by at least this gap?
    rng = random.Random(0)
    pool = ovr(young)
    total = sum(pool)
    n = len(pool)
    hits = 0
    for _ in range(n_perm):
        s = sum(rng.sample(pool, n_top))
        if s / n_top - (total - s) / (n - n_top) >= gap:
            hits += 1
    p = (hits + 1) / (n_perm + 1)

    # Bootstrap CI for the gap (resampling both groups)
    t, r_ = ovr(top), ovr(rest)
    boots = sorted(
        statistics.fmean(rng.choices(t, k=len(t))) - statistics.fmean(rng.choices(r_, k=len(r_)))
        for _ in range(2000))
    lo, hi = boots[50], boots[1949]

    sd = statistics.pstdev(pool)
    print(f"Young players (age <= {median_age:.0f}): {len(young)}; prospects = top {n_top} by OVR z-score vs. age")
    print(f"  prospects mean OVR {statistics.fmean(t):.1f}, "
          f"other young players mean OVR {statistics.fmean(r_):.1f}")
    print(f"  gap {gap:.1f} OVR points ({gap / sd:.1f} std devs), bootstrap 95% CI [{lo:.1f}, {hi:.1f}]")
    print(f"  permutation p-value (random groups of {n_top}): {p:.4f}")
    print("Verdict:", "the prospects are genuinely better than chance would produce."
          if p < 0.01 else "the gap could plausibly be luck.")
    print("Note: prospects were picked for high OVR, so this confirms they are better on "
          "the rating itself; it does not prove future development.")


if __name__ == "__main__":
    main()
