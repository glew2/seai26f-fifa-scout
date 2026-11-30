"""Step 5: why are the low-rated players low-rated? At most 50 labels.

"Low-rated" means the bottom quarter of OVR among outfield players (an assumption).
A stat is to blame when (a) low-rated players have much less of it than other players
in a similar position, and (b) having less of it goes with a lower OVR.
Blame = shortfall x OVR points per stat point, so it is measured in OVR points.
"""
import json

import numpy as np
from sklearn.linear_model import Ridge

import step2
from oracle import label, spent

BUDGET = 50
SEED = 1
LOW_SHARE = 0.25
ALPHA = 300.0      # shrinkage, so that similar stats share the credit
N_BOOT = 300
SUMMARY = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]  # totals of other columns


def main():
    rows, names = step2.load(step2.DATA)
    X, base = step2.features(rows, names)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1.0] = 1.0
    Z = (X - mean) / std

    idx = step2.choose(Z, min(BUDGET, len(rows)))
    bought = {i: label(i) for i in idx}
    y = np.array([bought[i]["OVR+"] for i in idx])

    # Estimate every player's OVR; use the true value where it was bought.
    ovr = base + step2.fit_predict(Z[idx], y - base[idx], Z)
    ovr[idx] = y

    # The last columns of X are the one-hot position; the very last one marks keepers.
    n_roles = len(step2.ROLES) + 1
    role = np.argmax(X[:, -n_roles:], axis=1)
    keeper = role == n_roles - 1
    outfield = ~keeper
    cut = np.quantile(ovr[outfield], LOW_SHARE)
    low = outfield & (ovr <= cut)
    rest = outfield & (ovr > cut)

    stats = [c for c in names if c not in SUMMARY and c not in step2.GK_COLS]
    S = X[:, [names.index(c) for c in stats]]

    # Shortfall of each low-rated player against other players in the same position.
    gaps = []
    for i in np.flatnonzero(low):
        peers = rest & (role == role[i])
        if peers.sum() < 5:
            peers = rest
        gaps.append(S[peers].mean(axis=0) - S[i])
    shortfall = np.mean(gaps, axis=0)

    # OVR points per stat point, learned only from bought labels (never negative).
    train = np.array([i for i in idx if outfield[i]])
    rng = np.random.default_rng(SEED)
    coefs = []
    for _ in range(N_BOOT):
        b = rng.choice(train, size=len(train), replace=True)
        coefs.append(Ridge(alpha=ALPHA, positive=True).fit(S[b], ovr[b]).coef_)
    coefs = np.array(coefs)
    blame_boot = coefs * np.maximum(shortfall, 0.0)
    blame = blame_boot.mean(axis=0)
    order = np.argsort(-blame)
    top3 = [int(j) for j in order[:3]]
    in_top3 = np.zeros(len(stats))
    for b in blame_boot:
        in_top3[np.argsort(-b)[:3]] += 1.0 / N_BOOT

    gap = ovr[rest].mean() - ovr[low].mean()
    print(f"Labels bought: {spent()}.")
    print(f"Low-rated = outfield OVR of {cut:.1f} or less ({int(low.sum())} players, "
          f"estimated). They average {gap:.1f} OVR points below the other outfield players.")
    print(f"\n{'stat':<18} {'low':>5} {'peers lack':>10} {'blame':>6} {'in top 3':>9}")
    for j in order[:8]:
        print(f"{stats[j]:<18} {S[low, j].mean():>5.1f} {shortfall[j]:>10.1f} "
              f"{blame[j]:>6.2f} {in_top3[j]:>8.0%}")
    print("'peers lack' = stat points short of higher-rated players in the same position.")
    print("'blame' = rough OVR points linked to that shortfall; "
          "'in top 3' = how often it stays there when the labels are resampled.")

    low_age = [bought[i]["Age-"] for i in idx if low[i]]
    rest_age = [bought[i]["Age-"] for i in idx if rest[i]]
    if low_age and rest_age:
        print(f"\nContext from bought labels: median age {np.median(low_age):.0f} for "
              f"{len(low_age)} low-rated players, {np.median(rest_age):.0f} for "
              f"{len(rest_age)} others.")
    print(f"Goalkeepers ({int(keeper.sum())}) are rated on different stats "
          "and are not part of this answer.")
    print("\nAnswer: low-rated outfield players are mainly held back by "
          + ", ".join(stats[j] for j in top3) + ".")
    print("Their weaknesses are usually spread over many stats, and these are associations "
          "from few labels, not proof that training one stat would raise a rating.")
    print(json.dumps({"stats": [stats[j] for j in top3]}))


if __name__ == "__main__":
    main()
