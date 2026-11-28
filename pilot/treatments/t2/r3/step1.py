import csv

PATH = "../../../data/fifa1000.csv"


def load(path=PATH):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [[float(x) for x in row] for row in r if row]
    return header, rows


def goal_indices(header):
    """Return (column index, sign) for each goal column; sign +1 maximize, -1 minimize."""
    return [(i, 1 if h.endswith("+") else -1)
            for i, h in enumerate(header) if h.endswith(("+", "-"))]


def pareto_front(rows, goals):
    """Rows not dominated by any other row on all goal columns."""
    keys = [tuple(s * r[i] for i, s in goals) for r in rows]
    front = []
    for a, ka in enumerate(keys):
        dominated = any(
            all(x >= y for x, y in zip(kb, ka)) and kb != ka
            for kb in keys
        )
        if not dominated:
            front.append(a)
    return front


def main():
    header, rows = load()
    goals = goal_indices(header)
    front = pareto_front(rows, goals)
    # Order by age (youngest first), then by highest rating
    front.sort(key=lambda k: tuple(-s * rows[k][i] for i, s in reversed(goals)))
    print("Goals:", [header[i] for i, _ in goals])
    print(f"{len(front)} unusually good young players "
          f"(no other player is both better rated and younger) out of {len(rows)}:")
    print("Row".rjust(5), *[header[i].rjust(6) for i, _ in goals])
    for k in front:
        print(str(k).rjust(5), *[f"{rows[k][i]:6.0f}" for i, _ in goals])


if __name__ == "__main__":
    main()
