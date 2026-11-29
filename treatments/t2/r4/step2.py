"""Step 2: guess OVR+ for new players from their free stats, labelling at most 50."""
import csv, json, os, tempfile
from oracle import label, spent
from step1 import DATA, BUDGET, load, ridge

GUESS = os.path.join("..", "..", "..", "data", "guess_reports.csv")


def joint_load():
    """Standardize both files together so train and guess share one scale."""
    with open(DATA, newline="") as f:
        a = list(csv.reader(f))
    with open(GUESS, newline="") as f:
        b = list(csv.reader(f))
    fd, tmp = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w", newline="") as f:
        csv.writer(f).writerows(a + b[1:])
    try:
        _, _, X = load(tmp)
    finally:
        os.remove(tmp)
    return X[:len(a) - 1], X[len(a) - 1:]


def cv_error(X, y, lam, folds=5):
    err = 0.0
    for k in range(folds):
        tr = [i for i in range(len(X)) if i % folds != k]
        te = [i for i in range(len(X)) if i % folds == k]
        f = ridge([X[i] for i in tr], [y[i] for i in tr], lam)
        err += sum((f(X[i]) - y[i]) ** 2 for i in te)
    return (err / len(X)) ** 0.5


if __name__ == "__main__":
    X, G = joint_load()
    n = len(X)
    # label a spread of players across the free quality proxy
    order = sorted(range(n), key=lambda i: sum(X[i]) / len(X[i]))
    rows = sorted({order[int(q * (n - 1) / (BUDGET - 1))] for q in range(BUDGET)})
    y = [label(i)["OVR+"] for i in rows]
    Xl = [X[i] for i in rows]
    errs = {lam: cv_error(Xl, y, lam) for lam in (0.3, 1.0, 3.0, 10.0, 30.0)}
    lam = min(errs, key=errs.get)
    f = ridge(Xl, y, lam)
    guesses = [round(f(x), 2) for x in G]
    print(f"Labelled {spent()} players. CV RMSE by lambda: "
          + ", ".join(f"{k}:{v:.2f}" for k, v in errs.items()) + f" -> using {lam}")
    print(f"{'row':>4} {'guess OVR':>9}")
    for i, g in enumerate(guesses[:10]):
        print(f"{i:>4} {g:>9.2f}")
    print(f"... ({len(guesses)} guesses total)")
    print(json.dumps({"guesses": guesses}))
