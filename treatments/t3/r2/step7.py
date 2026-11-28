"""Step 7: The best trade-offs between how good a player is and how young he is.

Approach
--------
1. The two goals are OVR+ (higher is better) and Age- (younger is better).
2. A player is on the best trade-off list (the Pareto front) if no other
   player is at least as good on both goals and strictly better on one.
   In other words, nobody is both at least as good and at least as young
   with a real edge somewhere.
3. Ties are handled exactly. Two players with the same OVR and the same age
   do not dominate each other, so both stay on the list.
4. Players with a missing OVR+ or age are left out, since they cannot be
   compared fairly.
5. The front is printed from youngest to oldest. For each step it shows the
   OVR gained for each extra year of age. It also marks a "knee": the point
   farthest from the straight line joining the two ends of the front. This
   is usually the most balanced choice.
6. Players just behind the front (second layer) are listed as near misses
   for the scout.
"""

import csv
import json
import os

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
TARGET = "OVR+"
AGE = "Age-"


def to_float(x):
    x = x.strip()
    if x in ("", "?"):
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[to_float(x) for x in r] for r in reader if r and any(c.strip() for c in r)]
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def pareto_front(idx, ovr, age):
    """Non-dominated rows among idx for (max OVR, min age). Exact ties are kept."""
    idx = [int(i) for i in idx]
    idx.sort(key=lambda i: (age[i], -ovr[i], i))
    front = []
    best_younger = -np.inf  # best OVR among strictly younger ages
    k = 0
    while k < len(idx):
        a = age[idx[k]]
        group = []
        while k < len(idx) and age[idx[k]] == a:
            group.append(idx[k])
            k += 1
        gmax = max(ovr[i] for i in group)
        if gmax > best_younger:
            front += [i for i in group if ovr[i] == gmax]
            best_younger = gmax
    return front


def knee_point(front, ovr, age):
    """Front member farthest from the line joining the two ends (normalised axes)."""
    if len(front) < 3:
        return None
    a = np.array([age[i] for i in front], dtype=float)
    o = np.array([ovr[i] for i in front], dtype=float)
    ar = (a.max() - a.min()) or 1.0
    orng = (o.max() - o.min()) or 1.0
    an, on = (a - a.min()) / ar, (o - o.min()) / orng
    p0, p1 = np.array([an[0], on[0]]), np.array([an[-1], on[-1]])
    d = p1 - p0
    L = np.hypot(*d)
    if L < 1e-12:
        return None
    dist = np.abs(d[0] * (on - p0[1]) - d[1] * (an - p0[0])) / L
    return front[int(np.argmax(dist))]


def main():
    header, data = load_csv(DATA_PATH)
    col = {h: i for i, h in enumerate(header)}
    ovr = data[:, col[TARGET]]
    age = data[:, col[AGE]]
    ok = ~(np.isnan(ovr) | np.isnan(age))
    valid = np.where(ok)[0]
    print(f"Loaded {len(data)} players; {len(valid)} have both OVR+ and age.")
    print(f"Age range {age[ok].min():.0f}-{age[ok].max():.0f}, "
          f"OVR range {ovr[ok].min():.0f}-{ovr[ok].max():.0f}.")

    front = pareto_front(valid, ovr, age)
    knee = knee_point(front, ovr, age)

    print("\nBest trade-offs (no other player is both at least as good and at least as young),")
    print("from youngest to oldest:")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'+OVR':>5} {'+yrs':>5} {'OVR/yr':>7}  note")
    prev = None
    for i in front:
        if prev is None or age[i] == age[prev]:
            gain, yrs, rate = "", "", ""
        else:
            g = ovr[i] - ovr[prev]
            y = age[i] - age[prev]
            gain, yrs, rate = f"{g:+.0f}", f"{y:+.0f}", f"{g / y:.2f}"
        notes = []
        if i == front[0] or age[i] == age[front[0]]:
            notes.append("youngest")
        if ovr[i] == ovr[front[-1]]:
            notes.append("best OVR")
        if i == knee:
            notes.append("knee (most balanced)")
        print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {gain:>5} {yrs:>5} {rate:>7}  "
              f"{', '.join(notes)}")
        if prev is None or age[i] != age[prev]:
            prev = i

    # Near misses: the second Pareto layer.
    rest = [i for i in valid if int(i) not in set(front)]
    layer2 = pareto_front(rest, ovr, age)
    print(f"\nNear misses (second layer, {len(layer2)} players):")
    print("  " + ", ".join(f"row {i} (age {age[i]:.0f}, OVR {ovr[i]:.0f})" for i in layer2))

    print("\nAnswer:")
    print(f"  {len(front)} players form the best trade-off list. Going from the youngest "
          f"(age {age[front[0]]:.0f}, OVR {ovr[front[0]]:.0f}) to the best "
          f"(age {age[front[-1]]:.0f}, OVR {ovr[front[-1]]:.0f}), each extra year buys "
          f"more rating. Every other player is beaten by someone on this list.")
    if knee is not None:
        print(f"  The most balanced pick is row {knee} (age {age[knee]:.0f}, "
              f"OVR {ovr[knee]:.0f}).")

    print(json.dumps({"front": [int(i) for i in front]}))


if __name__ == "__main__":
    main()
