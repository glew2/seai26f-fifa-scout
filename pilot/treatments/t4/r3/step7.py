import numpy as np

from step2 import player_types
from step4 import fit_type_model, predict_type

Z_CUT = 1.5  # ponytail: fixed cutoff on step1's age-adjusted OVR z-score; tune from scout feedback


def make_screener(history):
    """Fit step1's quadratic OVR-vs-age trend on history; return a per-player check."""
    a, o = history["Age-"].to_numpy(float), history["OVR+"].to_numpy(float)
    coef = np.polyfit(a, o, 2)
    sd = (o - np.polyval(coef, a)).std()
    young_age = history["Age-"].quantile(0.5)  # same "young" definition as step1
    model = fit_type_model(history)

    def check(player):  # player: one-row DataFrame
        age, ovr = float(player["Age-"].iloc[0]), float(player["OVR+"].iloc[0])
        z = (ovr - np.polyval(coef, age)) / sd
        return z, age <= young_age and z >= Z_CUT, int(predict_type(model, player)[0])

    return check


if __name__ == "__main__":
    df = player_types()
    hist, new = df.iloc[:900], df.iloc[900:]  # last 100 arrive one at a time
    check = make_screener(hist)
    flagged = 0
    for i in new.index:
        z, look, t = check(new.loc[[i]])
        flagged += look
        if look:
            print(f"player {i}: LOOK CLOSER  OVR={new.at[i, 'OVR+']:.0f} age={new.at[i, 'Age-']:.0f} z={z:.2f} type={t}")
    print(f"{flagged}/{len(new)} new reports flagged")
    assert 0 < flagged < len(new)
