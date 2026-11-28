"""Step 5: why are the low-rated players low-rated?

"Low-rated" = bottom quarter of fifa1000.csv by OVR+. We reuse step2's ridge
model (OVR+ from all other columns) and split the gap between the low-rated
group's predicted mean OVR and everyone's mean OVR into one share per column:
  share(col) = effect of +1 on col * (low-group mean of col - overall mean).
The columns with the most negative share pull the low-rated players down most.
"""
import json
import statistics

from step1 import load
from step2 import fit, TARGET


def main():
    rows = load()
    feats = [k for k in rows[0] if k != TARGET]
    predict = fit(rows, feats)

    cut = statistics.quantiles([r[TARGET] for r in rows], n=4)[0]
    low = [r for r in rows if r[TARGET] <= cut]

    base = dict(rows[0])
    p0 = predict(base)
    shares = []
    for f in feats:
        effect = predict({**base, f: base[f] + 1.0}) - p0  # OVR points per +1 on f
        gap = statistics.mean(r[f] for r in low) - statistics.mean(r[f] for r in rows)
        shares.append((effect * gap, f, gap, effect))
    shares.sort()

    total_gap = statistics.mean(r[TARGET] for r in low) - statistics.mean(r[TARGET] for r in rows)
    print(f"Low-rated = OVR+ <= {cut:.0f} ({len(low)} of {len(rows)} players); "
          f"they average {total_gap:.1f} OVR points below everyone.")
    print("Columns that pull them down most (model-based share of the gap):")
    print(f"{'column':>20} {'their gap':>10} {'OVR/pt':>8} {'share':>7}")
    for s, f, gap, eff in shares[:10]:
        print(f"{f:>20} {gap:>10.1f} {eff:>8.3f} {s:>7.2f}")

    print(json.dumps({"stats": [f for _, f, _, _ in shares[:3]]}))


if __name__ == "__main__":
    main()
