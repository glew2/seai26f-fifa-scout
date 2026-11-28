from step1 import load, goal_indices, pareto_front
from step2 import standardize, kmeans
from step4 import classify

K = 6
N_NEW = 200  # the last N_NEW players are replayed as incoming reports


def key(r, goals):
    return tuple(s * r[i] for i, s in goals)


def dominates(kb, ka):
    return kb != ka and all(x >= y for x, y in zip(kb, ka))


def main():
    header, rows = load()
    goals = goal_indices(header)
    goal_cols = {i for i, _ in goals}
    cols = [i for i in range(len(header)) if i not in goal_cols]
    ovr, age = header.index("OVR+"), header.index("Age-")

    cut = len(rows) - N_NEW
    known = rows[:cut]
    X = standardize(rows, cols)
    labels, cents = kmeans(X[:cut], K)

    front = [key(known[i], goals) for i in pareto_front(known, goals)]
    print(f"Pool of {cut} known players, {len(front)} on the current young-talent front.")
    print(f"Screening {N_NEW} incoming reports one at a time:\n")

    flagged = 0
    for n in range(cut, len(rows)):
        k = key(rows[n], goals)
        if any(dominates(f, k) for f in front):
            continue  # someone known is both better rated and younger
        flagged += 1
        front = [f for f in front if not dominates(k, f)] + [k]
        print(f"Row {n}: WORTH A CLOSER LOOK - OVR {rows[n][ovr]:.0f}, age {rows[n][age]:.0f}, "
              f"type {classify(X[n], cents)} (front now {len(front)})")
    print(f"\n{flagged} of {N_NEW} reports flagged; the rest are beaten by a known player "
          "who is both higher rated and younger.")


if __name__ == "__main__":
    main()
