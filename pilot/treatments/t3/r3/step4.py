import csv
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PATH = "../../../data/fifa1000.csv"

with open(PATH, newline="") as f:
    rows = list(csv.reader(f))
cols = rows[0]
X = np.array(rows[1:], dtype=float)

# Same typing as step 2: cluster on skills only (no OVR / Age), k by silhouette.
feat = [c for c in cols if c not in ("OVR+", "Age-")]
FI = [cols.index(c) for c in feat]
NAMES = {"SHO": "Finisher", "PAS": "Playmaker", "DEF": "Destroyer",
         "PAC": "Pacey winger", "DRI": "Dribbler", "PHY": "Physical powerhouse"}


def build(data):
    """Fit scaler + clusters on data; return (scaler, model, type names)."""
    sc = StandardScaler().fit(data[:, FI])
    Z = sc.transform(data[:, FI])
    km = max((KMeans(k, n_init=10, random_state=0).fit(Z) for k in range(4, 9)),
             key=lambda m: silhouette_score(Z, m.labels_))
    fi = {c: i for i, c in enumerate(feat)}
    names, seen = [], {}
    for cen in km.cluster_centers_:
        n = "Goalkeeper" if cen[fi["GK Diving"]] > 1 else NAMES[max(NAMES, key=lambda s: cen[fi[s]])]
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return sc, km, names


def classify(player, model):
    """player: dict of stat name -> value (OVR/Age optional, ignored). Returns a report dict."""
    sc, km, names = model
    missing = [c for c in feat if c not in player]
    if missing:
        raise ValueError(f"missing stats: {missing}")
    z = sc.transform([[float(player[c]) for c in feat]])
    d = np.linalg.norm(km.cluster_centers_ - z, axis=1)
    order = np.argsort(d)
    best, second = order[0], order[1]
    # ponytail: confidence = how much closer the best type is than the runner-up; crude but readable
    conf = 1 - d[best] / d[second]
    standout = np.argsort(-z[0])[:3]
    return {"type": names[best], "runner_up": names[second], "confidence": conf,
            "standout": [(feat[i], player[feat[i]]) for i in standout]}


if __name__ == "__main__":
    # Demo: fit on 900 players, then treat 8 unseen players as "new".
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(X))
    test, train = idx[:100], idx[100:]
    model = build(X[train])

    print(f"Fitted {len(model[2])} player types on {len(train)} players: {', '.join(model[2])}\n")
    for i in test[:8]:
        p = dict(zip(cols, X[i]))
        r = classify(p, model)
        s = ", ".join(f"{k}={v:.0f}" for k, v in r["standout"])
        print(f"row {i:>4} (OVR {p['OVR+']:.0f}, age {p['Age-']:.0f}): {r['type']:<22} "
              f"conf {r['confidence']:.2f}  next: {r['runner_up']:<22} best stats: {s}")

    # Self-check: classifying known players reproduces the model's own labels.
    sc, km, names = model
    own = km.predict(sc.transform(X[train][:, FI]))
    got = [classify(dict(zip(cols, X[train][j])), model)["type"] for j in range(50)]
    assert got == [names[c] for c in own[:50]]
