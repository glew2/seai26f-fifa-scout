"""Step 4: flag streamed scouting reports worth a closer look, one at a time.

Reuses step1: its active-learning search labels up to 50 players, and its
loader and distance-to-heaven score are used here too. Two random forests are
fitted on the labelled players, one for OVR+ and one for Age-. Their predicted
distance to heaven is then computed for all 1,000 pool players.

The flag threshold is the 10th percentile of those pool predictions. Each
stream report is read in file order and scored on arrival. It is flagged right
away if its predicted distance to heaven is at or below the threshold, which
means it would rank among the top 10% of known players. The decision uses only
scout1000.csv, the labels and the current report; it never looks ahead.
"""
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from oracle import spent
from step1 import load, d2h, find_young_stars

STREAM_PATH = "../../../data/stream_reports.csv"
TOP_FRAC = 0.10


def stream_flags(seed=0, top_frac=TOP_FRAC):
    """Yield (row, predicted OVR, predicted age, predicted d2h, flag) per report."""
    _, labels, _ = find_young_stars(seed=seed)
    _, X, _ = load()
    _, Xn, _ = load(STREAM_PATH)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    idx = sorted(labels)
    y_o = np.array([labels[i]["OVR+"] for i in idx])
    y_a = np.array([labels[i]["Age-"] for i in idx])
    m_o = RandomForestRegressor(200, random_state=seed).fit(Xs[idx], y_o)
    m_a = RandomForestRegressor(200, random_state=seed).fit(Xs[idx], y_a)
    bounds = (y_o.min(), y_o.max(), y_a.min(), y_a.max())

    pool = d2h(m_o.predict(Xs), m_a.predict(Xs), *bounds)
    cut = np.quantile(pool, top_frac)

    for r in range(len(Xn)):  # one report at a time, in file order
        x = scaler.transform(Xn[r:r + 1])
        po, pa = m_o.predict(x)[0], m_a.predict(x)[0]
        s = float(d2h(po, pa, *bounds))
        yield r, po, pa, s, s <= cut


if __name__ == "__main__":
    flagged = []
    print(f"{'row':>4} {'pOVR':>6} {'pAge':>5} {'d2h':>6}  decision")
    for r, po, pa, s, flag in stream_flags():
        if flag:
            flagged.append(r)
        print(f"{r:>4} {po:>6.1f} {pa:>5.1f} {s:>6.3f}  "
              f"{'LOOK CLOSER' if flag else '-'}")
    print(f"Labelled {spent()} pool players; flagged {len(flagged)} "
          f"of the streamed reports as worth a closer look.")
    print(json.dumps({"flagged": flagged}))
