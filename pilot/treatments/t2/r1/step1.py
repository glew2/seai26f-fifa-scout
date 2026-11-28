import csv
import statistics as st

PATH = "../../../data/fifa1000.csv"


def load(path=PATH):
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def pareto_front(rows, gain="OVR+", cost="Age-"):
    """Players not dominated: nobody is at least as good on both and better on one."""
    front, best_age = [], float("inf")
    for r in sorted(rows, key=lambda r: (-r[gain], r[cost])):
        if r[cost] < best_age:
            front.append(r)
            best_age = r[cost]
    return front


def unusual_young(rows, gain="OVR+", cost="Age-", z_min=2.0):
    """Players whose rating is far above what their age predicts (regression residual z-score)."""
    xs = [r[cost] for r in rows]
    ys = [r[gain] for r in rows]
    mx, my = st.fmean(xs), st.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    icpt = my - slope * mx
    res = [y - (icpt + slope * x) for x, y in zip(xs, ys)]
    sd = st.pstdev(res) or 1.0
    med_age = st.median(xs)
    out = [(e / sd, r) for e, r in zip(res, rows) if e / sd >= z_min and r[cost] <= med_age]
    return sorted(out, key=lambda t: -t[0])


if __name__ == "__main__":
    data = load()
    print(f"Loaded {len(data)} players")
    print("\nPareto front (max OVR, min Age):")
    for r in pareto_front(data):
        print(f"  OVR {r['OVR+']:.0f}  Age {r['Age-']:.0f}")
    print("\nUnusually good for their age (residual z >= 2, age <= median):")
    for z, r in unusual_young(data)[:15]:
        print(f"  OVR {r['OVR+']:.0f}  Age {r['Age-']:.0f}  z={z:.2f}")
