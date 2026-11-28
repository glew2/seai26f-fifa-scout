import csv
import statistics


def load(path="../../../data/fifa1000.csv"):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [[float(x) for x in row] for row in r if row]
    return header, rows


def goals(header):
    # (index, sign): +1 maximize, -1 minimize
    return [(i, 1 if h.endswith("+") else -1)
            for i, h in enumerate(header) if h[-1] in "+-"]


def pareto_front(rows, gs):
    """Indices of players not dominated on all goal columns."""
    vals = [[s * r[i] for i, s in gs] for r in rows]
    front = []
    for a, va in enumerate(vals):
        dominated = any(
            all(x >= y for x, y in zip(vb, va)) and vb != va
            for b, vb in enumerate(vals) if b != a)
        if not dominated:
            front.append(a)
    return front


def residual_scores(rows, ovr_i, age_i):
    """Z-score of OVR relative to what's typical for the player's age (linear fit)."""
    xs = [r[age_i] for r in rows]
    ys = [r[ovr_i] for r in rows]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0
    res = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    sd = statistics.pstdev(res) or 1
    return [e / sd for e in res]


def main():
    header, rows = load()
    gs = goals(header)
    ovr_i = header.index("OVR+")
    age_i = header.index("Age-")

    front = pareto_front(rows, gs)
    print("Pareto-optimal players (best OVR for their age or younger):")
    for i in sorted(front, key=lambda i: rows[i][age_i]):
        print(f"  row {i + 2}: age {rows[i][age_i]:.0f}, OVR {rows[i][ovr_i]:.0f}")

    z = residual_scores(rows, ovr_i, age_i)
    median_age = statistics.median(r[age_i] for r in rows)
    young = [i for i, r in enumerate(rows) if r[age_i] <= median_age]
    top = sorted(young, key=lambda i: -z[i])[:10]
    print(f"\nTop 10 unusually good players aged <= {median_age:.0f} (OVR z-score vs. age trend):")
    for i in top:
        print(f"  row {i + 2}: age {rows[i][age_i]:.0f}, OVR {rows[i][ovr_i]:.0f}, z={z[i]:.2f}")


if __name__ == "__main__":
    main()
