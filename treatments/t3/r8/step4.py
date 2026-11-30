"""Step 4: as each new report arrives, say whether it merits a closer look.

"Worth a closer look" keeps the meaning from step 1: a young player
(age <= YOUNG_AGE) whose OVR is well above what is typical for his age.
Both goals are hidden on new reports, so they are guessed from the free stats.
The models and the cut-off are fixed from scout1000.csv before the first report
is read, so no decision depends on later reports.
"""
import csv
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oracle import label, spent, BudgetSpent
from step1 import YOUNG_AGE, age_baseline
from step2 import DATA, features, models, read

STREAM = "../../../data/stream_reports.csv"
BUDGET = 50
N_RANDOM = 25          # random labels: used for the "typical OVR at age" curve
GOOD_SURPLUS = 3.0     # OVR points above typical that count as "well above"
LOOK_SHARE = 0.15      # about this share of the known pool would be flagged
SEED = 1


def buy(i, known):
    try:
        known[i] = label(i)
    except BudgetSpent:
        pass


def choose_labels(full, compact):
    """Random players first, then one from each group of similar players."""
    rng = np.random.default_rng(SEED)
    known = {}
    for i in rng.choice(len(full), N_RANDOM, replace=False):
        buy(int(i), known)
    sample = list(known)

    Z = np.column_stack([
        StandardScaler().fit_transform(compact) * 2.0,
        StandardScaler().fit_transform(full) * 0.3])
    km = KMeans(n_clusters=BUDGET - N_RANDOM, n_init=4, random_state=SEED).fit(Z)
    dist = km.transform(Z)
    for k in range(BUDGET - N_RANDOM):
        for i in np.argsort(dist[:, k]):
            if int(i) not in known:
                buy(int(i), known)
                break
    return known, sample


class Guesser:
    """Blend of models; remembers its leave-one-out guesses."""

    def __init__(self, members, train, y):
        loo, errors = [], []
        self.members = []
        for model, kind in members:
            guess = cross_val_predict(model, train[kind], y, cv=LeaveOneOut())
            loo.append(guess)
            errors.append(np.mean(np.abs(guess - y)))
            self.members.append((model.fit(train[kind], y), kind))
        weights = 1 / np.maximum(errors, 0.1) ** 2
        self.weights = weights / weights.sum()
        self.loo = self.weights @ np.array(loo)
        self.error = float(np.mean(np.abs(self.loo - y)))

    def predict(self, data):
        return self.weights @ np.array(
            [model.predict(data[kind]) for model, kind in self.members])


def stream_reports(path, names):
    """Yield one report at a time, as (free stats, number of unusable values)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        where = [header.index(n) for n in names]
        for row in reader:
            if not row:
                continue
            values = []
            for j in where:
                try:
                    v = float(row[j])
                except (ValueError, IndexError):
                    v = np.nan
                values.append(v if 0 <= v <= 100 else np.nan)
            x = np.array([values])
            yield x, int(np.isnan(x).sum())


def main():
    names, raw_pool = read(DATA)
    imputer = KNNImputer(n_neighbors=5, keep_empty_features=True).fit(raw_pool)
    full, compact = features(names, imputer.transform(raw_pool))

    known, sample = choose_labels(full, compact)
    ids = list(known)
    ovr = np.array([known[i]["OVR+"] for i in ids], dtype=float)
    age = np.array([known[i]["Age-"] for i in ids], dtype=float)
    baseline = age_baseline(known, sample)
    train = {"full": full[ids], "compact": compact[ids]}

    ovr_model = Guesser(list(models().values()), train, ovr)
    age_model = Guesser([
        (RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                               max_features=0.5, random_state=SEED), "full"),
        (make_pipeline(StandardScaler(),
                       RidgeCV(alphas=np.logspace(-1, 3, 30))), "full"),
    ], train, age)

    # Plausible errors, taken in pairs so OVR and age errors stay linked.
    rng = np.random.default_rng(SEED)
    pick = rng.integers(len(ids), size=2000)
    ovr_noise = (ovr - ovr_model.loo)[pick] + rng.normal(0, 0.5, len(pick))
    age_noise = (age - age_model.loo)[pick] + rng.normal(0, 0.5, len(pick))
    youngest, oldest = age.min(), age.max()

    def chance(ovr_guess, age_guess):
        """Estimated chance that the player is young AND well above typical."""
        a = np.clip(age_guess + age_noise, youngest, oldest)
        o = ovr_guess + ovr_noise
        return float(np.mean((a <= YOUNG_AGE + 0.5)
                             & (o - baseline(a) >= GOOD_SURPLUS)))

    pool = {"full": full, "compact": compact}
    pool_p = np.array([chance(o, a) for o, a in
                       zip(ovr_model.predict(pool), age_model.predict(pool))])
    cut = max(float(np.quantile(pool_p, 1 - LOOK_SHARE)), 0.01)

    print(f"Labelled {spent()} players from the pool.")
    print(f"Worth a look = good chance of being age <= {YOUNG_AGE} with OVR at least "
          f"{GOOD_SURPLUS:.0f} above typical for his age.")
    print(f"Flag when that chance is at least {cut:.0%} (the top "
          f"{LOOK_SHARE:.0%} or so of the known pool).")
    print(f"Typical guessing error (leave-one-out): OVR {ovr_model.error:.1f} points, "
          f"age {age_model.error:.1f} years.")

    # Rough check of the rule on labelled players, each guessed without himself.
    truly = (age <= YOUNG_AGE) & (ovr - baseline(age) >= GOOD_SURPLUS)
    said = np.array([chance(o, a) for o, a in
                     zip(ovr_model.loo, age_model.loo)]) >= cut
    print(f"Rough check on {len(ids)} labelled players: {int(truly.sum())} really "
          f"qualified; the rule flagged {int(said.sum())}, of which "
          f"{int((said & truly).sum())} qualified.")
    print("A flag means 'go and check', not 'confirmed'. Unflagged players can "
          "still be good.\n")

    print("report  guessed age  guessed OVR  chance  decision")
    flagged = []
    for row, (x, blanks) in enumerate(stream_reports(STREAM, names)):
        f, c = features(names, imputer.transform(x))
        one = {"full": f, "compact": c}
        o = float(ovr_model.predict(one)[0])
        a = float(age_model.predict(one)[0])
        p = chance(o, a)
        look = p >= cut
        if look:
            flagged.append(row)
        note = f"  ({blanks} stats missing, less reliable)" if blanks else ""
        print(f"{row:6d} {a:12.0f} {o:12.0f} {p:7.0%}  "
              f"{'LOOK' if look else 'pass'}{note}", flush=True)

    print(f"\nFlagged {len(flagged)} reports for a closer look.")
    print(json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
