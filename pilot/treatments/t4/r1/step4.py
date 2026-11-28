import numpy as np
from sklearn.cluster import KMeans
from step1 import load
from step2 import K


def fit_types(data, cols, k=K):
    """Fit step2-style clustering (same features/standardization/KMeans) and return a classifier for new players."""
    keep = [i for i, c in enumerate(cols) if c not in ("OVR+", "Age-")]
    X = data[:, keep]
    mu, sd = X.mean(0), X.std(0)
    km = KMeans(k, n_init=10, random_state=0).fit((X - mu) / sd)

    def classify(stats):
        """stats: dict col->value or full row array (same columns as the CSV). Returns (type, standout attrs)."""
        row = np.array([stats[c] for c in cols]) if isinstance(stats, dict) else np.asarray(stats, float)
        z = (row[keep] - mu) / sd
        t = int(km.predict(z[None])[0])
        top = np.argsort(-z)[:4]  # ponytail: player's own standouts, not cluster's
        return t, ", ".join(cols[keep[j]] for j in top)

    return classify


if __name__ == "__main__":
    cols, data = load()
    classify = fit_types(data, cols)
    o, a = cols.index("OVR+"), cols.index("Age-")
    for i in (0, 1, 500):
        t, s = classify(data[i])
        print(f"player {i}: OVR={data[i, o]:.0f} age={data[i, a]:.0f} -> type {t}; his standout stats: {s}")
    # sanity: classifying the training rows reproduces the clustering of step2 (same seed/settings)
    from step2 import player_types
    labels, _ = player_types(data, cols)
    assert all(classify(data[i])[0] == labels[i] for i in range(0, 1000, 50))
