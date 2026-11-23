import numpy as np
from step1 import load, unusually_good_young


def beats_shortlist(short, row, o, a):
    """True if row is at least as good as every shortlisted player on OVR (higher) and age (lower), and strictly better than each on one."""
    ge = (row[o] >= short[:, o]) & (row[a] <= short[:, a])
    strict = (row[o] > short[:, o]) | (row[a] < short[:, a])
    return bool(np.all(ge & strict))


if __name__ == "__main__":
    cols, data = load()
    o, a = cols.index("OVR+"), cols.index("Age-")
    history, stream = data[:900], data[900:]  # last 100 reports arrive one at a time
    short = history[unusually_good_young(history, cols)[0]]  # shortlist = step1's top 10, fixed
    print(f"Shortlist: OVR {short[:, o].min():.0f}-{short[:, o].max():.0f}, age {short[:, a].min():.0f}-{short[:, a].max():.0f}")
    hits = 0
    for k, row in enumerate(stream):
        if beats_shortlist(short, row, o, a):
            hits += 1
            print(f"report {k:>3}: OVR={row[o]:.0f} age={row[a]:.0f} -> BEATS EVERYONE ON YOUR SHORTLIST")
    print(f"{hits} of {len(stream)} reports beat the whole shortlist")

    # self-check: a clearly better synthetic report must alert, a shortlist member must not
    star = data[0].copy()
    star[o], star[a] = short[:, o].max() + 1, short[:, a].min() - 1
    assert beats_shortlist(short, star, o, a) and not beats_shortlist(short, short[0], o, a)
    print(f"Demo alert: synthetic report OVR={star[o]:.0f} age={star[a]:.0f} -> BEATS EVERYONE ON YOUR SHORTLIST")
