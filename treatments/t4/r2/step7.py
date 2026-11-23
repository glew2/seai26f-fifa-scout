from step1 import df  # importing step1 also prints its output

# Baseline = first 900 players; the last 100 arrive "one at a time" as new reports.
base, new = df.iloc[:900], df.iloc[900:]
young_cut = base["Age-"].quantile(0.5)  # same "young" rule as step1


def worth_a_look(p):
    """Same rule as step1: young and OVR z-score > 2 vs age peers (peers = same age +/-1 so small groups still work)."""
    peers = base.loc[(base["Age-"] - p["Age-"]).abs() <= 1, "OVR+"]
    z = (p["OVR+"] - peers.mean()) / (peers.std() or 1)
    return p["Age-"] <= young_cut and z > 2, z


flagged = 0
for i, p in new.iterrows():
    ok, z = worth_a_look(p)
    flagged += ok
    if ok:
        print(f"Player {i}: OVR {p['OVR+']:.0f}, age {p['Age-']:.0f}, z={z:.2f} -> WORTH A CLOSER LOOK")
print(f"\n{flagged} of {len(new)} incoming reports flagged (age <= {young_cut}, OVR z > 2 vs age peers)")
