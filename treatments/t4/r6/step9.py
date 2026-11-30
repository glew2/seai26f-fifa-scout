"""Step 9: spot new scouting reports whose stats look like data entry errors."""
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from step1 import load

SUSPECT = "../../../data/suspect_reports.csv"
STARS = {"Weak foot", "Skill moves"}  # graded 1 to 5; every other stat runs from 1 to 99


def main():
    names, X = load()
    _, new = load(SUSPECT)

    # Predict every stat from all the others; a value far from its prediction is surprising.
    expected, ref_z, z = np.zeros_like(new), np.zeros_like(X), np.zeros_like(new)
    for j, name in enumerate(names):
        model = ExtraTreesRegressor(n_estimators=60, max_features=0.5, min_samples_leaf=2,
                                    bootstrap=True, oob_score=True, random_state=1, n_jobs=-1)
        model.fit(np.delete(X, j, axis=1), X[:, j])
        error = X[:, j] - model.oob_prediction_  # honest error: each row unseen by its trees
        scale = max(float(np.sqrt(np.mean(error ** 2))), 0.5)
        expected[:, j] = model.predict(np.delete(new, j, axis=1))
        ref_z[:, j] = np.abs(error) / scale
        z[:, j] = np.abs(new[:, j] - expected[:, j]) / scale

    top = np.array([5 if n in STARS else 99 for n in names])
    impossible = (new < 1) | (new > top)
    z = z + 100 * impossible  # values off the scale always come first

    suspicion = z.max(axis=1)
    bar = float(np.quantile(ref_z.max(axis=1), 0.99))  # only 1% of known players are this odd
    order = [int(i) for i in np.argsort(-suspicion)]
    suspects = [i for i in order if suspicion[i] > bar][:10] or order[:1]

    print(f"Checked {len(new)} new reports against {len(X)} known players (no labels needed).")
    print(" row  stat                  entered  expected  surprise")
    for i in suspects:
        j = int(z[i].argmax())
        note = "  (off the scale)" if impossible[i, j] else ""
        shown = z[i, j] - 100 * impossible[i, j]
        print(f"{i:4}  {names[j]:20} {new[i, j]:8.0f} {expected[i, j]:9.0f} {shown:9.1f}{note}")
    print(f"Most suspicious: row {suspects[0]}. Surprise is measured in typical prediction errors.")
    print(f"The flagging bar is {bar:.1f}. These are leads to verify at the source, not proven errors.")
    print(json.dumps({"suspects": suspects}))


if __name__ == "__main__":
    main()
