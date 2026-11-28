import numpy as np

from step1 import unusual_young
from step2 import PATH, SKILLS, player_types

if __name__ == "__main__":
    df = player_types()
    top = unusual_young(PATH, 10)
    young = df[df["Age-"] <= df["Age-"].quantile(0.5)]  # same "young" pool as step1
    cols = ["OVR+"] + SKILLS
    rng = np.random.default_rng(0)
    # null: 10 young players picked at random (i.e. "lucky" picks); 5000 draws
    idx = np.argsort(rng.random((5000, len(young))), axis=1)[:, :10]
    rows = []
    for c in cols:
        v = young[c].to_numpy(float)
        obs, null = v[young.index.get_indexer(top.index)].mean(), v[idx].mean(axis=1)
        rows.append((c, obs, young[c].drop(top.index).mean(), (null >= obs).mean()))
    print(f"{'stat':5} {'top10':>7} {'rest of young':>14} {'p(luck)':>8}")
    for c, o, r, p in rows:
        print(f"{c:5} {o:7.1f} {r:14.1f} {p:8.4f}")
    # ponytail: OVR is the selection criterion so its p is optimistic; skill columns are the fairer check
    assert rows[0][3] < 0.05
