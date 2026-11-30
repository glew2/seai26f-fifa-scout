"""Step 4: flag streaming scouting reports worth a closer look (good AND young), decided one at a time."""
import json
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from oracle import spent
from step1 import load, score, find_good_young

STREAM_PATH = "../../../data/stream_reports.csv"
TOP_FRACTION = 0.10  # flag reports predicted to be in the top 10% of the labelled-pool population


def build_flagger(X, top=TOP_FRACTION):
    # Reuse step 1's labelling (<= 50 labels, diverse + active) and fit models for both goals.
    ranked = find_good_young(X)
    idx = np.array([r for r, *_ in ranked])
    ovr = np.array([o for _, o, _, _ in ranked])
    age = np.array([a for _, _, a, _ in ranked])
    base = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    m_ovr = clone(base).fit(X[idx], ovr)
    m_age = clone(base).fit(X[idx], age)

    def predict_score(x):
        x = np.atleast_2d(x)
        return score(m_ovr.predict(x), m_age.predict(x), ovr, age)

    # Fixed threshold from scout1000 only, so each decision is immediate and order-independent.
    threshold = float(np.quantile(predict_score(X), 1 - top))
    return predict_score, threshold


if __name__ == "__main__":
    X, _ = load()
    predict_score, thr = build_flagger(X)
    Xs, _ = load(STREAM_PATH)
    print(f"Labelled {spent()} players. Flag threshold (predicted score) = {thr:.2f}")
    print(f"{'row':>5} {'pred score':>11} {'decision':>9}")
    flagged = []
    for i, x in enumerate(Xs):  # one report at a time, in file order
        s = float(predict_score(x)[0])
        flag = s >= thr
        if flag:
            flagged.append(i)
        print(f"{i:>5} {s:>11.2f} {'LOOK' if flag else '-':>9}")
    print(f"Flagged {len(flagged)} of {len(Xs)} reports.")
    print(json.dumps({"flagged": flagged}))
