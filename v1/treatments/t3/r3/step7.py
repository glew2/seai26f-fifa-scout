"""Step 7: "Show me the best trade-offs between how good a player is and how young he is".

Reading of the ask:
  * Two goals, taken straight from the column names:
      - OVR+ : overall rating, higher is better.
      - Age- : age, lower (younger) is better.
  * "Best trade-offs" means the Pareto front (non-dominated players).
    Player A dominates player B if A is at least as good on both goals
    and strictly better on at least one:
        OVR_A >= OVR_B and Age_A <= Age_B, with at least one strict.
    A player is on the front if no other player dominates him. For each front
    player, you cannot find anyone both better and younger.
  * Players with identical (OVR, Age) do not dominate each other. So if one of
    them is on the front, all of them are, and all their rows are listed.
  * Rows with a missing OVR+ or Age- are skipped. Row numbers always refer to
    the data rows of fifa1000.csv, counted from 0.
  * Extra context, printed only: the second and third Pareto layers (the
    "next best" trade-offs). Shown for each front player:
      - how many players he beats outright;
      - the step-1 age-curve z-score.
"""
import csv
import json
import os
import time

import numpy as np

DATA_PATH = os.path.join("..", "..", "..", "data", "fifa1000.csv")
N_LAYERS_SHOWN = 3


def to_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for r in reader:
            if not r or not any(c.strip() for c in r):
                continue
            vals = [to_float(v.strip()) for v in r[:len(header)]]
            vals += [np.nan] * (len(header) - len(vals))
            rows.append(vals)
    return header, np.array(rows, dtype=float).reshape(-1, len(header))


def pareto_front(ovr, age, idx):
    """Indices (from idx) not dominated by any other player in idx."""
    o = ovr[idx]
    a = age[idx]
    # dom[i, j] = True if j dominates i
    ge = o[None, :] >= o[:, None]
    le = a[None, :] <= a[:, None]
    strict = (o[None, :] > o[:, None]) | (a[None, :] < a[:, None])
    dominated = (ge & le & strict).any(axis=1)
    return idx[~dominated]


def main():
    t0 = time.time()
    header, D = load(DATA_PATH)
    col = {n: i for i, n in enumerate(header)}
    ovr = D[:, col["OVR+"]]
    age = D[:, col["Age-"]]
    valid = np.where(~np.isnan(ovr) & ~np.isnan(age))[0]

    print(f"Loaded {len(D)} players from {DATA_PATH} ({len(valid)} with OVR+ and Age-)")
    print("Goals: maximize OVR+, minimize Age-. Front = players nobody beats on both.")
    print()

    # Step-1 style age curve for context.
    coefs = np.polyfit(age[valid], ovr[valid], 2)
    resid = ovr - np.polyval(coefs, age)
    sd = np.nanstd(resid[valid], ddof=1) or 1.0
    z = resid / sd

    # Peel Pareto layers.
    layers = []
    remaining = valid.copy()
    while len(remaining) and len(layers) < N_LAYERS_SHOWN:
        f = pareto_front(ovr, age, remaining)
        layers.append(f)
        remaining = np.setdiff1d(remaining, f)

    front = layers[0]
    front = np.array(sorted(front, key=lambda i: (age[i], -ovr[i], i)))

    print(f"Pareto front: {len(front)} players (youngest first)")
    print(f"{'row':>5} {'age':>4} {'OVR':>4} {'z(age)':>7} {'beats':>6}"
          + "".join(f" {c:>4}" for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]))
    for i in front:
        beats = int(((ovr[i] >= ovr[valid]) & (age[i] <= age[valid])
                     & ((ovr[i] > ovr[valid]) | (age[i] < age[valid]))).sum())
        print(f"{i:>5} {age[i]:>4.0f} {ovr[i]:>4.0f} {z[i]:>+7.2f} {beats:>6}"
              + "".join(f" {D[i, col[c]]:>4.0f}" if c in col else "    -"
                        for c in ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]))
    print()
    print("Reading the front: going down the list, each extra year of age buys a higher rating.")
    for k, L in enumerate(layers[1:], 2):
        pts = sorted({(int(age[i]), int(ovr[i])) for i in L})
        print(f"Layer {k} (next-best trade-offs): {len(L)} players, "
              f"(age, OVR) points: " + ", ".join(f"({a},{o})" for a, o in pts))
    print(f"(done in {time.time() - t0:.1f}s)")
    print()
    print(json.dumps({"front": [int(i) for i in front]}))


if __name__ == "__main__":
    main()
