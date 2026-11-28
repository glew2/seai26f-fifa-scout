import random
import statistics

from step1 import load, DATA_PATH, OVR, AGE
from step2 import feature_names, standardize, best_kmeans, silhouette, name_clusters, d2


class PlayerTypeClassifier:
    """Learns player types from a set of players, then labels new players."""

    def __init__(self, k_range=range(4, 8), restarts=2):
        self.k_range = k_range
        self.restarts = restarts

    def fit(self, players):
        self.feats = feature_names(players)
        X, self.stats = standardize(players, self.feats)
        best = None
        for k in self.k_range:
            labels, centers, _ = best_kmeans(X, k, restarts=self.restarts)
            sil = silhouette(X, labels, k, sample=200)
            if best is None or sil > best[0]:
                best = (sil, k, labels, centers)
        self.silhouette, self.k, self.labels, self.centers = best
        self.names = name_clusters(self.centers, self.feats)
        return self

    def _z(self, player):
        """Standardized values for the stats the player actually has."""
        z = {}
        for j, f in enumerate(self.feats):
            v = player.get(f)
            if v is None or v == "":
                continue
            m, s = self.stats[f]
            z[j] = (float(v) - m) / s
        return z

    def classify(self, player, top_traits=3):
        z = self._z(player)
        if not z:
            raise ValueError("player has none of the required stat columns")
        scale = len(self.feats) / len(z)  # compensate for missing stats
        dists = []
        for c in self.centers:
            d = sum((zv - c[j]) ** 2 for j, zv in z.items()) * scale
            dists.append(d ** 0.5)
        order = sorted(range(len(dists)), key=lambda i: dists[i])
        dmin = dists[order[0]]
        import math
        w = [math.exp(-(d - dmin)) for d in dists]
        tot = sum(w)
        probs = [x / tot for x in w]
        best = order[0]
        traits = sorted(z, key=lambda j: z[j], reverse=True)[:top_traits]
        return {
            "type": self.names[best],
            "confidence": probs[best],
            "runner_up": self.names[order[1]] if len(order) > 1 else None,
            "runner_up_prob": probs[order[1]] if len(order) > 1 else 0.0,
            "standout_stats": [(self.feats[j], z[j]) for j in traits],
            "stats_used": len(z),
        }


def describe(res):
    traits = ", ".join(f"{f} ({v:+.1f})" for f, v in res["standout_stats"])
    return (f"{res['type']} (conf {res['confidence']:.0%}; next: "
            f"{res['runner_up']} {res['runner_up_prob']:.0%}) | strongest: {traits}")


def main():
    players = load(DATA_PATH)
    print(f"Loaded {len(players)} players")

    rng = random.Random(7)
    idx = list(range(len(players)))
    rng.shuffle(idx)
    cut = int(len(idx) * 0.8)
    train = [players[i] for i in idx[:cut]]
    new = [players[i] for i in idx[cut:]]

    clf = PlayerTypeClassifier().fit(train)
    print(f"Learned {clf.k} player types from {len(train)} players "
          f"(silhouette {clf.silhouette:.3f}): {', '.join(clf.names)}\n")

    print("Classifying unseen players:")
    counts = {}
    for p in new:
        r = clf.classify(p)
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    for p in new[:8]:
        r = clf.classify(p)
        print(f"  row {p['_id']:>4} age {int(p[AGE])} OVR {int(p[OVR])}: {describe(r)}")

    print(f"\nTypes of all {len(new)} unseen players:")
    for t, n in sorted(counts.items(), key=lambda t: -t[1]):
        print(f"  {t:<30} {n}")

    # A new player given with only some stats (missing ones are ignored)
    partial_src = new[0]
    keys = ["Finishing", "Positioning", "Shot Power", "Volleys", "Acceleration",
            "Sprint Speed", "Dribbling", "Standing Tackle", "Interceptions"]
    partial = {k: partial_src[k] for k in keys}
    print("\nPartial-stat player (only 9 stats supplied):")
    print("  " + describe(clf.classify(partial)))

    # Hand-typed new player
    custom = {"Finishing": 88, "Positioning": 90, "Shot Power": 85, "Volleys": 82,
              "Long Shots": 78, "Penalties": 80, "Acceleration": 80, "Sprint Speed": 82,
              "Standing Tackle": 25, "Interceptions": 20, "Def Awareness": 22,
              "GK Diving": 8, "GK Handling": 9, "GK Kicking": 10,
              "GK Positioning": 8, "GK Reflexes": 9}
    print("\nHand-entered striker-like player:")
    print("  " + describe(clf.classify(custom)))

    print("\nUsage: clf = PlayerTypeClassifier().fit(players); "
          "clf.classify({'Finishing': 80, ...})")


if __name__ == "__main__":
    main()
