"""Step 5: why are the low-rated players low-rated? Find the free stats where they fall furthest short."""
import json
import statistics

from step1 import load, buy, ovr_proxy, GK
from step2 import spread

GOALS = ["OVR+", "Age-"]


def is_keeper(r):
    return statistics.mean(r[c] for c in GK) > ovr_proxy(r) - 1e-9 and \
        statistics.mean(r[c] for c in GK) >= max(r[c] for c in ("PAC", "SHO", "PAS", "DRI", "DEF", "PHY"))


def main():
    rows = load()
    # Goalkeepers are rated on different stats; mixing them in would blame outfield stats wrongly.
    out = [i for i, r in enumerate(rows) if not is_keeper(r)]
    labels = buy([out[k] for k in spread([rows[i] for i in out])])
    ids = sorted(labels, key=lambda i: labels[i]["OVR+"])
    low = ids[:len(ids) // 3]
    rest = ids[len(ids) // 3:]
    cut = labels[low[-1]]["OVR+"]
    print(f"Labelled {len(ids)} outfield players spread over the skill range.")
    print(f"Low-rated group: {len(low)} players with OVR <= {cut:.1f}; compared with {len(rest)} others.")

    cols = [c for c in rows[0] if c not in GOALS and c not in GK]
    gap = {}
    for c in cols:
        a = [rows[i][c] for i in low]
        b = [rows[i][c] for i in rest]
        sd = statistics.pstdev(a + b) or 1  # effect size: shortfall in pooled standard deviations
        gap[c] = (statistics.mean(b) - statistics.mean(a)) / sd
    order = sorted(gap, key=gap.get, reverse=True)

    print(f"{'stat':>20} {'low mean':>9} {'others':>9} {'shortfall (sd)':>15}")
    for c in order[:10]:
        a = statistics.mean(rows[i][c] for i in low)
        b = statistics.mean(rows[i][c] for i in rest)
        print(f"{c:>20} {a:>9.1f} {b:>9.1f} {gap[c]:>15.2f}")
    print("Low-rated players are low-rated mainly because of weak " + ", ".join(order[:3]) + ".")
    print(json.dumps({"stats": order[:3]}))


if __name__ == "__main__":
    main()
