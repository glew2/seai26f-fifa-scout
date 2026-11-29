"""Step 2: guess a player's overall rating (OVR+) from his free stats."""
import json, os
from oracle import label, spent
from step1 import load, proxy, ridge, MAIN, GK, BUDGET

GUESS_PATH = os.path.join("..", "..", "..", "data", "guess_reports.csv")


def ovr_features(r):
    return [1.0, proxy(r)] + [r[c] for c in MAIN] + [sum(r[c] for c in GK) / len(GK)]


def train_ovr_model(rows, budget=BUDGET):
    # Label players spread evenly across the proxy range for a representative fit.
    order = sorted(range(len(rows)), key=lambda i: proxy(rows[i]))
    n = min(budget, len(order))
    picks = sorted({order[round(k * (len(order) - 1) / (n - 1))] for k in range(n)})
    y = [label(i)["OVR+"] for i in picks]
    return ridge([ovr_features(rows[i]) for i in picks], y), picks, y


def predict(w, r):
    return sum(a * b for a, b in zip(w, ovr_features(r)))


if __name__ == "__main__":
    rows = load()
    w, picks, y = train_ovr_model(rows)
    err = sum(abs(predict(w, rows[i]) - t) for i, t in zip(picks, y)) / len(y)
    print(f"Labelled {spent()} players; training mean abs error {err:.2f}")
    guesses = [round(predict(w, r), 2) for r in load(GUESS_PATH)]
    print(f"{'row':>5} {'guess OVR':>10}")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>5} {g:>10.1f}")
    print(json.dumps({"guesses": guesses}))
