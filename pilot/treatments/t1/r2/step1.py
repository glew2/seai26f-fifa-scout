import csv
import math

PATH = "../../../data/fifa1000.csv"


def load(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for i, r in enumerate(reader):
            rows.append({k: float(v) for k, v in r.items()} | {"id": i})
    return rows


def pareto_front(players):
    """Players not dominated: nobody else is at least as good on both OVR and Age
    and strictly better on one."""
    front = []
    for p in players:
        dominated = False
        for q in players:
            if (q["OVR+"] >= p["OVR+"] and q["Age-"] <= p["Age-"]
                    and (q["OVR+"] > p["OVR+"] or q["Age-"] < p["Age-"])):
                dominated = True
                break
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda p: (p["Age-"], -p["OVR+"]))


def age_adjusted_scores(players):
    """Fit OVR = a + b*Age by least squares; the z-score of the residual tells
    how unusually good a player is compared with others of similar age."""
    n = len(players)
    xs = [p["Age-"] for p in players]
    ys = [p["OVR+"] for p in players]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    sd = math.sqrt(sum(r * r for r in res) / max(n - 1, 1)) or 1.0
    return a, b, sd, {p["id"]: r / sd for p, r in zip(players, res)}


def find_unusually_good_young(players, young_quantile=0.5, z_min=1.5):
    ages = sorted(p["Age-"] for p in players)
    age_cut = ages[int(len(ages) * young_quantile)]
    a, b, sd, z = age_adjusted_scores(players)
    picks = [p for p in players if p["Age-"] <= age_cut and z[p["id"]] >= z_min]
    picks.sort(key=lambda p: -z[p["id"]])
    return picks, z, age_cut, (a, b, sd)


def fmt(p, z=None):
    s = f"  row {p['id']:4d}  age {p['Age-']:4.0f}  OVR {p['OVR+']:4.0f}"
    if z is not None:
        s += f"  z {z[p['id']]:+.2f}"
    return s


def main():
    players = load(PATH)
    print(f"Loaded {len(players)} players")

    picks, z, age_cut, (a, b, sd) = find_unusually_good_young(players)
    print(f"\nTrend: OVR = {a:.1f} + {b:.2f}*Age (residual sd {sd:.2f})")
    print(f"Young = age <= {age_cut:.0f}; unusual = OVR at least 1.5 sd above age trend")
    print(f"\n{len(picks)} unusually good young players (top 20 by z-score):")
    for p in picks[:20]:
        print(fmt(p, z))

    front = pareto_front(players)
    print(f"\nPareto-optimal players (best OVR for their age, none beaten on both): {len(front)}")
    for p in front:
        print(fmt(p, z))


if __name__ == "__main__":
    main()
