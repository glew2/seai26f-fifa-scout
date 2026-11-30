"""Step 5: why are the low-rated players low-rated?

Labels a random sample of outfield players, calls the lowest quarter of them
"low-rated", and asks in which individual skills they trail everyone else most.
Gaps are measured in units of each skill's normal spread, so skills can be
compared fairly. Goalkeepers are left out because they are rated on different
skills. The summary columns (PAC, SHO, ...) are left out because they are built
from the individual skills and do not say what exactly is weak.
This shows what goes together with a low rating, not proven cause.
"""
import json

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from oracle import label, spent, BudgetSpent
from step2 import DATA, GK_COLS, read

BUDGET = 50
LOW_SHARE = 0.25
BOOT = 2000
SEED = 1
SUMMARY = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]


def gaps(Z, y):
    """How far the low-rated trail the rest on each skill (spread units)."""
    low = y <= np.quantile(y, LOW_SHARE)
    if low.all():
        return np.zeros(Z.shape[1])
    return Z[~low].mean(axis=0) - Z[low].mean(axis=0)


def main():
    names, X = read(DATA)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    col = {n: X[:, j] for j, n in enumerate(names)}
    keeper = ((col["Dribbling"] < 35) & (col["Standing Tackle"] < 35)
              & (col["Finishing"] < 35))
    outfield = np.flatnonzero(~keeper)
    skills = [n for n in names if n not in SUMMARY and n not in GK_COLS]
    S = np.column_stack([col[n] for n in skills])
    mean = S[outfield].mean(axis=0)
    std = np.maximum(S[outfield].std(axis=0), 1e-9)

    rng = np.random.default_rng(SEED)
    ids, y = [], []
    for i in rng.choice(outfield, min(BUDGET, len(outfield)), replace=False):
        try:
            y.append(float(label(int(i))["OVR+"]))
            ids.append(int(i))
        except BudgetSpent:
            break
    y = np.array(y)
    S_known = S[ids]
    Z = (S_known - mean) / std
    cut = np.quantile(y, LOW_SHARE)
    low = y <= cut

    # Resample the checked players so one odd player cannot decide the ranking.
    runs = []
    for _ in range(BOOT):
        b = rng.integers(len(y), size=len(y))
        runs.append(gaps(Z[b], y[b]))
    runs = np.array(runs)
    score = runs.mean(axis=0)
    order = np.argsort(-score)
    top = order[:3]
    in_top = np.zeros(len(skills))
    for run in runs:
        in_top[np.argsort(-run)[:3]] += 1
    in_top /= BOOT

    print(f"Labelled {spent()} random outfield players "
          f"({int(keeper.sum())} goalkeepers left out).")
    print(f"Low-rated = OVR {cut:.0f} or less: {int(low.sum())} players, average OVR "
          f"{y[low].mean():.1f}. The other {int((~low).sum())} average "
          f"{y[~low].mean():.1f}.\n")
    print("Skills where the low-rated trail furthest:")
    print("skill                 low-rated  others  gap (spread units)  in top 3")
    for j in order[:8]:
        print(f"{skills[j]:20s} {S_known[low, j].mean():10.1f} "
              f"{S_known[~low, j].mean():7.1f} {score[j]:19.2f} {in_top[j]:9.0%}")

    guess = cross_val_predict(LinearRegression(), S_known[:, top], y,
                              cv=LeaveOneOut())
    explained = 1 - np.sum((y - guess) ** 2) / np.sum((y - y.mean()) ** 2)
    stats = [skills[j] for j in top]
    print(f"\nAnswer: low-rated outfield players mostly trail in {stats[0]}, "
          f"then {stats[1]}, then {stats[2]}.")
    print(f"These three alone account for about {max(explained, 0):.0%} of the "
          "rating differences among checked players (leave-one-out).")
    print("Caution: skills move together, so close places in the ranking can swap;")
    print("'in top 3' shows how steady each one is. This is an association, not")
    print("proof that training these skills would raise a rating. One player may")
    print("be low for other reasons, and goalkeepers are not covered.")
    print(json.dumps({"stats": stats}))


if __name__ == "__main__":
    main()
