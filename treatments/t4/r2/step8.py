from step7 import base, new  # importing step7 also prints its output
from step1 import res        # shortlist = step1's unusually good young players

short = res[res.index < len(base)]  # only players known before the new reports arrive


def beats_all(p):
    """True if p dominates every shortlisted player: OVR >= and Age <=, strictly better on at least one."""
    o, a = short["OVR+"], short["Age-"]
    return bool(((p["OVR+"] >= o) & (p["Age-"] <= a) & ((p["OVR+"] > o) | (p["Age-"] < a))).all())


print(f"\nShortlist: {len(short)} players, best OVR {short['OVR+'].max()}, youngest age {short['Age-'].min()}")
hits = 0
for i, p in new.iterrows():
    if beats_all(p):
        hits += 1
        print(f"Player {i}: OVR {p['OVR+']:.0f}, age {p['Age-']:.0f} -> BEATS EVERYONE ON YOUR SHORTLIST")
print(f"{hits} of {len(new)} incoming reports beat the whole shortlist")
