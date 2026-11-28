"""Step 5: why are the low-rated players low-rated?

Plan:
1. Load the 1,000 players (step1.load_rows) and buy 50 labels spread across
   the quality ranking (step2.label_spread), so weak and strong players both
   appear in the sample.
2. Split the labelled players: the bottom third by OVR is "low-rated", the
   rest is the comparison group.
3. For every free stat, measure the gap (rest mean - low mean) in units of
   that stat's spread over the whole pool, which costs no labels.
4. Only stats that actually go with a higher OVR (positive correlation in the
   labelled sample) can be blamed. Blame = gap x correlation. The 3 highest
   are the stats most to blame.
"""
import json
import statistics

from oracle import spent
from step1 import load_rows
from step2 import label_spread
from step3 import corr


def main():
    rows = load_rows()
    labels = label_spread(rows)
    ids = sorted(labels, key=lambda i: labels[i]["OVR+"])
    ovr = [labels[i]["OVR+"] for i in ids]
    cut = len(ids) // 3
    low, rest = ids[:cut], ids[cut:]
    print(f"Players: {len(rows)}, labelled: {spent()}, low-rated group: "
          f"{len(low)} (OVR <= {labels[low[-1]]['OVR+']:.0f})")

    blame = {}
    for c in rows[0]:
        sd = statistics.pstdev(r[c] for r in rows) or 1.0
        gap = (statistics.mean(rows[i][c] for i in rest)
               - statistics.mean(rows[i][c] for i in low)) / sd
        r = corr([rows[i][c] for i in ids], ovr)
        blame[c] = (gap * r if r > 0 and gap > 0 else 0.0, gap, r)

    top = sorted(blame, key=lambda c: -blame[c][0])
    print("Stat                  gap(sd)  corr   blame")
    for c in top[:10]:
        b, g, r = blame[c]
        print(f"{c:<20} {g:>8.2f}  {r:+.2f}  {b:>6.2f}")
    print(json.dumps({"stats": top[:3]}))


if __name__ == "__main__":
    main()
