from step1 import unusual_young
from step2 import PATH, player_types


def beats(player, shortlist):
    """Number of shortlisted players this report Pareto-dominates (OVR+ no lower, Age- no higher, one strictly better)."""
    o, a = shortlist["OVR+"], shortlist["Age-"]
    return int(((player["OVR+"] >= o) & (player["Age-"] <= a) & ((player["OVR+"] > o) | (player["Age-"] < a))).sum())


if __name__ == "__main__":
    df = player_types()
    short = unusual_young(PATH, 10)  # the shortlist = step1's top unusual young players
    best = (-1, None)
    for i, p in df.drop(index=short.index).iterrows():  # reports arrive one by one
        n = beats(p, short)
        best = max(best, (n, i), key=lambda t: t[0])
        if n == len(short):
            print(f"ALERT: report {i} (OVR={p['OVR+']:.0f}, age={p['Age-']:.0f}) beats the whole shortlist")
    print(f"shortlist OVR/age: {short['OVR+'].astype(int).tolist()} / {short['Age-'].astype(int).tolist()}")
    print(f"closest report: {best[1]} beats {best[0]}/{len(short)} shortlisted players")
