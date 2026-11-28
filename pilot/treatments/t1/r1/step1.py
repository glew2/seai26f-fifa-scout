import csv
import os
import statistics

DATA_PATH = "../../../data/fifa1000.csv"
OVR = "OVR+"
AGE = "Age-"


def load(path):
    if not os.path.exists(path):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        if os.path.exists(alt):
            path = alt
    with open(path, newline="", encoding="utf-8") as f:
        rows = []
        for i, r in enumerate(csv.DictReader(f)):
            rec = {k: float(v) for k, v in r.items() if v not in (None, "")}
            rec["_id"] = i
            rows.append(rec)
    return rows


def pareto_front(players):
    """Players not dominated: nobody is at least as good in OVR and at least
    as young, and strictly better in one."""
    order = sorted(players, key=lambda p: (p[AGE], -p[OVR]))
    front = []
    best = float("-inf")
    for p in order:
        if p[OVR] > best:
            front.append(p)
            best = p[OVR]
    return front


def fit_line(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    return slope, my - slope * mx


def unusual_young(players, young_quantile=0.35, top_n=20):
    ages = [p[AGE] for p in players]
    ovrs = [p[OVR] for p in players]
    slope, icpt = fit_line(ages, ovrs)
    resid = [o - (slope * a + icpt) for a, o in zip(ages, ovrs)]
    sd = statistics.pstdev(resid) or 1.0
    cutoff = sorted(ages)[int(len(ages) * young_quantile)]
    scored = []
    for p, r in zip(players, resid):
        p["_z"] = r / sd
        if p[AGE] <= cutoff:
            scored.append(p)
    scored.sort(key=lambda p: p["_z"], reverse=True)
    return scored[:top_n], cutoff, slope, icpt


def show(title, players):
    print(title)
    print(f"{'row':>5} {'Age':>4} {'OVR':>4} {'z-vs-age':>9}")
    for p in players:
        print(f"{p['_id']:>5} {int(p[AGE]):>4} {int(p[OVR]):>4} {p.get('_z', float('nan')):>9.2f}")
    print()


def main():
    players = load(DATA_PATH)
    print(f"Loaded {len(players)} players\n")

    unusual, cutoff, slope, icpt = unusual_young(players)
    print(f"Expected OVR = {icpt:.1f} + {slope:.2f} * age")
    print(f"'Young' = age <= {int(cutoff)}\n")

    front = pareto_front(players)
    # z-scores were set for all players in unusual_young
    show("Best trade-off (Pareto front: highest OVR for each age)", front)
    show("Young players whose OVR most exceeds what their age predicts", unusual)

    front_ids = {p["_id"] for p in front}
    both = [p for p in unusual if p["_id"] in front_ids]
    show("Standouts on both lists", both)


if __name__ == "__main__":
    main()
