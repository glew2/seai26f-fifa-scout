import math

from step1 import load, PATH
from step2 import (feature_names, standardize, choose_k, name_clusters,
                   d2, order_by_size)


class PlayerTypeClassifier:
    """Tells the scout which player type a new player belongs to,
    using the k-means clusters from step 2 on standardized attributes."""

    def __init__(self, players, verbose=True):
        self.feats = feature_names(players)
        X, self.means, self.sds = standardize(players, self.feats)
        if verbose:
            print("Choosing number of player types:")
        self.k, self.labels, self.cents = choose_k(X)
        self.names = name_clusters(self.cents, self.feats)
        self.sizes = [self.labels.count(j) for j in range(self.k)]

    def _z(self, player):
        # Missing stats are treated as average (z = 0)
        return [((player[f] - self.means[f]) / self.sds[f]) if f in player else 0.0
                for f in self.feats]

    def classify(self, player):
        x = self._z(player)
        dists = sorted((math.sqrt(d2(x, c)), j) for j, c in enumerate(self.cents))
        (d1, j1), (d2_, j2) = dists[0], dists[1]
        # confidence: how much closer the best type is than the runner-up
        confidence = 1 - d1 / d2_ if d2_ > 0 else 0.0
        c = self.cents[j1]
        # stats where the player is most distinctive vs. everyone
        top_idx = sorted(range(len(x)), key=lambda i: -abs(x[i]))[:4]
        traits = [(self.feats[i], x[i]) for i in top_idx if self.feats[i] in player]
        missing = [f for f in self.feats if f not in player]
        return {
            "type": self.names[j1],
            "runner_up": self.names[j2],
            "confidence": confidence,
            "distance": d1,
            "traits": traits,
            "missing": len(missing),
        }


def show(label, res):
    t = ", ".join(f"{f} ({z:+.1f})" for f, z in res["traits"])
    note = f", {res['missing']} stats missing" if res["missing"] else ""
    print(f"  {label}: {res['type']}  (confidence {res['confidence']:.2f}, "
          f"runner-up {res['runner_up']}{note})")
    print(f"      standout stats: {t}")


def main():
    players = load(PATH)
    print(f"Loaded {len(players)} players")

    # Fit on 80%, then classify unseen players as if they were new
    train = [p for i, p in enumerate(players) if i % 5 != 0]
    test = [p for i, p in enumerate(players) if i % 5 == 0]
    clf = PlayerTypeClassifier(train)

    print(f"\nPlayer types found (k = {clf.k}):")
    for j in order_by_size(clf.labels, clf.k):
        print(f"  {clf.names[j]}: {clf.sizes[j]} training players")

    print("\nNew (unseen) players:")
    counts = {}
    for p in test:
        counts[clf.classify(p)["type"]] = counts.get(clf.classify(p)["type"], 0) + 1
    for p in test[:6]:
        show(f"row {p['id']:4d} age {p['Age-']:.0f} OVR {p['OVR+']:.0f}", clf.classify(p))
    print(f"\nType mix of the {len(test)} unseen players:")
    for name, n in sorted(counts.items(), key=lambda t: -t[1]):
        print(f"  {name}: {n}")

    # A hand-entered scouting report: only some stats known
    report = {"PAC": 88, "Acceleration": 91, "Sprint Speed": 89, "Dribbling": 78,
              "Agility": 85, "Crossing": 74, "Finishing": 60, "Stamina": 75,
              "Defensive": 0} if False else {
              "PAC": 88, "Acceleration": 91, "Sprint Speed": 89, "Dribbling": 78,
              "Agility": 85, "Crossing": 74, "Finishing": 60, "Stamina": 75}
    print("\nScouting report with only a few stats known:")
    show("fast winger-like prospect", clf.classify(report))

    keeper = {"GK Diving": 80, "GK Handling": 78, "GK Kicking": 70,
              "GK Positioning": 79, "GK Reflexes": 82}
    show("goalkeeper-like prospect", clf.classify(keeper))


if __name__ == "__main__":
    main()
