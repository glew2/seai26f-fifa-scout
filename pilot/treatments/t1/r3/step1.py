import csv
import os
import statistics

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for r in reader:
            if not r:
                continue
            rows.append([float(x) for x in r])
    return header, rows


def dominates(a, b):
    """a dominates b: OVR >= and Age <= with at least one strict."""
    return (a[0] >= b[0] and a[1] <= b[1]) and (a[0] > b[0] or a[1] < b[1])


def pareto_front(points):
    """points: list of (ovr, age, idx). Sweep by age ascending, ovr descending."""
    order = sorted(points, key=lambda p: (p[1], -p[0]))
    front = []
    best_ovr = float("-inf")
    for p in order:
        if p[0] > best_ovr:
            front.append(p)
            best_ovr = p[0]
        elif p[0] == best_ovr and front and front[-1][0] == p[0] and front[-1][1] == p[1]:
            front.append(p)  # exact ties are not dominated
    return front


def linreg(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    return slope, my - slope * mx


def main():
    header, rows = load(DATA_PATH)
    ovr_i = header.index("OVR+")
    age_i = header.index("Age-")

    ovr = [r[ovr_i] for r in rows]
    age = [r[age_i] for r in rows]
    n = len(rows)

    # 1) Pareto-optimal players: nobody is both better and younger.
    pts = [(ovr[i], age[i], i) for i in range(n)]
    front = pareto_front(pts)

    print(f"Players: {n}")
    print(f"Age range: {min(age):.0f}-{max(age):.0f}, OVR range: {min(ovr):.0f}-{max(ovr):.0f}")
    print()
    print("=== Pareto-optimal players (no one is both higher rated and younger) ===")
    print(f"{'Row':>5} {'Age':>4} {'OVR':>4}")
    for o, a, i in front:
        print(f"{i + 2:>5} {a:>4.0f} {o:>4.0f}")

    # 2) Unusual overperformers: OVR much higher than expected for their age.
    slope, intercept = linreg(age, ovr)
    resid = [ovr[i] - (slope * age[i] + intercept) for i in range(n)]
    sd = statistics.pstdev(resid) or 1.0
    z = [r / sd for r in resid]
    med_age = statistics.median(age)

    print()
    print(f"OVR vs Age trend: OVR ~ {intercept:.2f} + {slope:.3f}*Age (residual sd {sd:.2f})")
    print(f"=== Young (age <= {med_age:.0f}) players with OVR unusually high for their age (z >= 2) ===")
    cands = [i for i in range(n) if age[i] <= med_age and z[i] >= 2.0]
    cands.sort(key=lambda i: -z[i])
    print(f"{'Row':>5} {'Age':>4} {'OVR':>4} {'z':>6}")
    for i in cands[:25]:
        print(f"{i + 2:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {z[i]:>6.2f}")
    print(f"({len(cands)} such players; showing up to 25)")

    # 3) Combined shortlist: on the front or high z among the young.
    front_idx = {i for _, _, i in front}
    shortlist = [i for i in cands if i in front_idx]
    print()
    print("=== Shortlist: Pareto-optimal AND statistically unusual ===")
    if shortlist:
        for i in sorted(shortlist, key=lambda i: -z[i]):
            print(f"Row {i + 2}: Age {age[i]:.0f}, OVR {ovr[i]:.0f}, z={z[i]:.2f}")
    else:
        print("None; see lists above.")


if __name__ == "__main__":
    main()
