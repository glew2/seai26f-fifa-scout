import random
import statistics

from step1 import load, DATA_PATH

SEED = 5
YOUNG_AGE = 21
TOP_FRAC = 0.10
SPLITS = 60
PERMS = 500
EXCLUDE = {"OVR+", "Age-", "Weak foot", "Skill moves",
           "PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}  # keep detailed attributes only


def zscore_cols(rows, cols):
    out = {}
    for c in cols:
        v = [r[c] for r in rows]
        mu = statistics.fmean(v)
        sd = statistics.pstdev(v) or 1.0
        out[c] = [(x - mu) / sd for x in v]
    return out


def composite(z, cols, members):
    return [statistics.fmean(z[c][i] for c in cols) for i in members]


def perm_p(vals, n_top, observed_gap, rng):
    """P(random group of n_top from vals shows a gap >= observed)."""
    n = len(vals)
    tot = sum(vals)
    hits = 0
    idx = list(range(n))
    for _ in range(PERMS):
        pick = rng.sample(idx, n_top)
        s = sum(vals[i] for i in pick)
        gap = s / n_top - (tot - s) / (n - n_top)
        if gap >= observed_gap:
            hits += 1
    return (hits + 1) / (PERMS + 1)


def gap(vals, top_set):
    a = [v for i, v in enumerate(vals) if i in top_set]
    b = [v for i, v in enumerate(vals) if i not in top_set]
    return statistics.fmean(a) - statistics.fmean(b)


def main():
    header, rows = load(DATA_PATH)
    ovr_i, age_i = header.index("OVR+"), header.index("Age-")
    cols = [i for i, h in enumerate(header) if h not in EXCLUDE]
    rng = random.Random(SEED)

    young = [i for i, r in enumerate(rows) if r[age_i] <= YOUNG_AGE]
    if len(young) < 50:
        med = statistics.median(r[age_i] for r in rows)
        young = [i for i, r in enumerate(rows) if r[age_i] <= med]
    n_top = max(10, int(len(young) * TOP_FRAC))
    z = zscore_cols(rows, cols)
    ovr = [rows[i][ovr_i] for i in young]
    ovr_sd = statistics.pstdev(ovr) or 1.0

    print(f"Players: {len(rows)}; young pool (age <= {YOUNG_AGE}): {len(young)}")
    print(f"Prospects = top {n_top} of the young pool; comparison = the other "
          f"{len(young) - n_top} young players")

    # Part 1: naive comparison (circular: prospects were picked for high OVR).
    order = sorted(range(len(young)), key=lambda k: -ovr[k])
    top = set(order[:n_top])
    g = gap(ovr, top)
    print()
    print("=== 1) Naive check: prospects vs rest on OVR (selected on OVR, so biased) ===")
    print(f"  Mean OVR gap: {g:.1f} points ({g / ovr_sd:.2f} SD of young players)")
    print("  This gap is guaranteed by how we picked them; it cannot show luck vs skill.")

    # Part 2: honest check. Select on one half of the attributes, test on the other half.
    print()
    print("=== 2) Honest check: pick on one half of the stats, judge on the other half ===")
    print(f"  Repeating {SPLITS} random splits of {len(cols)} attributes.")
    sel_gaps, held_gaps, ovr_gaps, pvals, p_ovr = [], [], [], [], []
    for _ in range(SPLITS):
        shuffled = cols[:]
        rng.shuffle(shuffled)
        half = len(shuffled) // 2
        A, B = shuffled[:half], shuffled[half:]
        a_sc = composite(z, A, young)
        b_sc = composite(z, B, young)
        a_sd = statistics.pstdev(a_sc) or 1.0
        b_sd = statistics.pstdev(b_sc) or 1.0
        ord_a = sorted(range(len(young)), key=lambda k: -a_sc[k])
        top_a = set(ord_a[:n_top])
        sel_gaps.append(gap(a_sc, top_a) / a_sd)
        gb = gap(b_sc, top_a)
        held_gaps.append(gb / b_sd)
        go = gap(ovr, top_a)
        ovr_gaps.append(go)
        pvals.append(perm_p(b_sc, n_top, gb, rng))
        p_ovr.append(perm_p(ovr, n_top, go, rng))

    def q(v, p):
        s = sorted(v)
        return s[min(len(s) - 1, int(p * len(s)))]

    sel = statistics.fmean(sel_gaps)
    held = statistics.fmean(held_gaps)
    print(f"  Gap on the stats used to pick them:   {sel:.2f} SD")
    print(f"  Gap on the unseen stats:              {held:.2f} SD "
          f"(90% range {q(held_gaps, .05):.2f} to {q(held_gaps, .95):.2f})")
    print(f"  Share of the gap that survives:       {100 * held / sel:.0f}%")
    print(f"  Gap on true OVR (never used to pick): {statistics.fmean(ovr_gaps):.1f} points "
          f"(90% range {q(ovr_gaps, .05):.1f} to {q(ovr_gaps, .95):.1f})")
    print(f"  Splits significant at p<0.05 (unseen stats): "
          f"{100 * sum(p < .05 for p in pvals) / SPLITS:.0f}%; "
          f"median p = {statistics.median(pvals):.4f}")
    print(f"  Splits significant at p<0.05 (OVR):          "
          f"{100 * sum(p < .05 for p in p_ovr) / SPLITS:.0f}%; "
          f"median p = {statistics.median(p_ovr):.4f}")

    # Part 3: bootstrap of OVR gap using a fixed split-free pick on age-adjusted view.
    print()
    print("=== Verdict ===")
    if held > 0.2 and statistics.median(pvals) < 0.05:
        print("  Prospects stay clearly better on stats that were NOT used to pick them,")
        print("  so the advantage is mostly real skill, not luck. Some shrinkage "
              "(regression to the mean) is normal:")
        print(f"  expect roughly {100 * held / sel:.0f}% of the apparent edge to persist.")
    else:
        print("  The edge mostly disappears on unseen stats: it looks largely like luck.")


if __name__ == "__main__":
    main()
