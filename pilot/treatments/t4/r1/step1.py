import numpy as np

PATH = "../../../data/fifa1000.csv"


def load(path=PATH):
    with open(path) as f:
        cols = f.readline().strip().split(",")
    return cols, np.loadtxt(path, delimiter=",", skiprows=1)


def unusually_good_young(data, cols, top=10):
    """Rows of young players (age <= median) whose OVR is most above what their age predicts.

    Returns (row indices, z-scores), best first.
    """
    ovr, age = data[:, cols.index("OVR+")], data[:, cols.index("Age-")]
    resid = ovr - np.polyval(np.polyfit(age, ovr, 2), age)  # ponytail: quadratic age curve, use a GAM if shape is odd
    z = (resid - resid.mean()) / resid.std()
    z[age > np.median(age)] = -np.inf  # only young players
    idx = np.argsort(-z)[:top]
    return idx, z[idx]


if __name__ == "__main__":
    cols, data = load()
    idx, z = unusually_good_young(data, cols)
    o, a = cols.index("OVR+"), cols.index("Age-")
    assert len(idx) == 10 and np.all(np.diff(z) <= 0)
    print("Unusually good young players (OVR far above age-expected):")
    print("row  OVR  Age  z-score")
    for i, s in zip(idx, z):
        print(f"{i:>4} {data[i, o]:>4.0f} {data[i, a]:>4.0f}  {s:>6.2f}")
