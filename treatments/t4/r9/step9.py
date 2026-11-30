"""Step 9: spot scouting reports whose stats look like data entry errors (no labels needed)."""
import json
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from oracle import spent
from step1 import load

SUSPECT_PATH = "../../../data/suspect_reports.csv"
Z_CUT = 4.0  # robust z-score above which a stat is "implausible"
TOP = 10


def suspect_scores(X, Xq, feats):
    """For each report: worst stat, judged by (a) how far it falls outside the range seen in
    scout1000 and (b) how badly it disagrees with what the player's other stats predict."""
    lo, hi, sd = X.min(0), X.max(0), X.std(0) + 1e-9
    out_of_range = np.maximum(lo - Xq, Xq - hi).clip(0) / sd
    resid_z = np.zeros_like(Xq)
    for j in range(X.shape[1]):
        others = np.delete(np.arange(X.shape[1]), j)
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        m.fit(X[:, others], X[:, j])
        r = X[:, j] - m.predict(X[:, others])
        scale = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        resid_z[:, j] = np.abs(Xq[:, j] - m.predict(Xq[:, others])) / scale
    z = np.maximum(resid_z, out_of_range * 10)  # outside the real range is extra suspicious
    worst = z.argmax(1)
    return z.max(1), worst


if __name__ == "__main__":
    X, feats = load()
    Xq, _ = load(SUSPECT_PATH)
    s, worst = suspect_scores(X, Xq, feats)
    order = np.argsort(-s)
    picks = [int(i) for i in order[:TOP] if s[i] >= Z_CUT] or [int(order[0])]
    print(f"Labelled {spent()} players (no labels needed). Checked {len(Xq)} reports.")
    print(f"{'row':>5} {'suspicion':>10} {'odd stat':>20} {'value':>7} {'pool range':>13}")
    for i in order[:TOP]:
        j = worst[i]
        flag = " <- suspect" if int(i) in picks else ""
        print(f"{i:>5} {s[i]:>10.1f} {feats[j]:>20} {Xq[i, j]:>7.1f} "
              f"{X[:, j].min():>6.0f}-{X[:, j].max():<6.0f}{flag}")
    print(f"{len(picks)} report(s) have a stat that their other stats (or the real data range) can't explain.")
    print(json.dumps({"suspects": picks}))
