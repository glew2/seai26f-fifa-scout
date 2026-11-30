"""Step 8: for each chosen youngster, which one stat would raise his rating (OVR+) the most?"""
import json

import numpy as np
from sklearn.linear_model import Ridge

from oracle import label, spent
from step1 import BUDGET, load

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
STEP = 10  # compare the same amount of improvement in every stat
SKIP = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Weak foot", "Skill moves"}  # summaries and star grades


def main():
    names, X = load()
    # Goalkeepers' summary columns repeat their GK stats, so PAC equals GK Diving.
    keeper = X[:, names.index("GK Diving")] == X[:, names.index("PAC")]
    outfield_cols = [j for j, n in enumerate(names) if n not in SKIP and not n.startswith("GK ")]
    keeper_cols = [j for j, n in enumerate(names) if n.startswith("GK ") or n == "Reactions"]
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)

    def distance(i, others):
        cols = keeper_cols if keeper[i] else outfield_cols
        return np.linalg.norm(Z[others][:, cols] - Z[i, cols], axis=1)

    # Label the youngsters, then take turns adding each one's most similar unlabelled player.
    known = {i: label(i)["OVR+"] for i in YOUNGSTERS}
    queues = []
    for i in YOUNGSTERS:
        same = np.flatnonzero(keeper == keeper[i])
        queues.append(iter(same[np.argsort(distance(i, same))].tolist()))
    while len(known) < BUDGET:
        before = len(known)
        for queue in queues:
            j = next((j for j in queue if j not in known), None)
            if j is not None and len(known) < BUDGET:
                known[j] = label(j)["OVR+"]
        if len(known) == before:
            break

    advice = {}
    print(f"Labelled {spent()} players: the youngsters and players with similar stats.")
    print(f"Estimated OVR gain from raising one stat by up to {STEP} points (maximum 99):")
    print(" row  OVR  work on               now  est. gain")
    for i in YOUNGSTERS:
        cols = keeper_cols if keeper[i] else outfield_cols
        ids = [j for j in known if keeper[j] == keeper[i]]
        d = distance(i, ids)
        weight = np.exp(-(d / max(np.median(d), 1e-9)) ** 2)
        # Closer players count more; a better stat is never allowed to lower the rating.
        model = Ridge(alpha=10.0, positive=True).fit(
            X[ids][:, cols], [known[j] for j in ids], sample_weight=weight)
        gain = model.coef_ * np.clip(99 - X[i, cols], 0, STEP)
        k = int(np.argmax(gain))
        advice[str(i)] = names[cols[k]]
        print(f"{i:4} {known[i]:4.0f}  {names[cols[k]]:20} {X[i, cols[k]]:4.0f} {gain[k]:10.1f}")

    print("These are model estimates from similar players, not proof that training a stat raises the rating.")
    print("Equal point gains may not be equally easy to achieve in every stat.")
    print(json.dumps({"advice": advice}))


if __name__ == "__main__":
    main()
