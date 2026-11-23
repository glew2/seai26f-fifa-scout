import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict
from step1 import load, unusually_good_young

if __name__ == "__main__":
    cols, data = load()
    o, a = cols.index("OVR+"), cols.index("Age-")
    idx, z = unusually_good_young(data, cols)
    young = np.where(data[:, a] <= np.median(data[:, a]))[0]
    rest = np.setdiff1d(young, idx)

    # Luck check 1: selection on OVR alone is circular, so also score them on their stats (out-of-fold, as step3).
    keep = [i for i, c in enumerate(cols) if c != "OVR+"]
    pred = cross_val_predict(RandomForestRegressor(200, random_state=0, n_jobs=-1), data[:, keep], data[:, o], cv=5)

    # Luck check 2: permutation test, could 10 random young players look this good on stats alone?
    rng = np.random.default_rng(0)
    obs = pred[idx].mean() - pred[rest].mean()
    perm = np.array([(lambda p: pred[p[:len(idx)]].mean() - pred[p[len(idx):]].mean())(rng.permutation(young)) for _ in range(10000)])
    p = (perm >= obs).mean()
    assert len(idx) == 10 and len(rest) == len(young) - 10

    print(f"Top 10 prospects: actual OVR {data[idx, o].mean():.1f} vs other young {data[rest, o].mean():.1f}")
    print(f"Stat-based OVR guess (out-of-fold): {pred[idx].mean():.1f} vs {pred[rest].mean():.1f}  (gap {obs:.1f})")
    print(f"Chance of a gap this big from 10 random young players: p={p:.4f}")
    print("Verdict:", "really better, not luck" if p < 0.01 else "could be luck")
