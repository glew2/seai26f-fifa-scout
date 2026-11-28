"""Step 8: which one stat should each youngster work on to raise his OVR+ the most? (<= 50 labels)"""
import json
import numpy as np
from oracle import label, spent
from step1 import load, BUDGET
from step2 import pick_diverse
from step4 import fit_goals

ROWS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
SUMMARY = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}  # card summaries, not stats you can train directly
STEP = 0.5  # a realistic improvement: half a standard deviation, capped at the best value seen

if __name__ == "__main__":
    _, names, X = load()
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd

    # Label the youngsters themselves plus a diverse sample of the pool.
    idx = list(dict.fromkeys(ROWS + pick_diverse(Z, BUDGET - len(ROWS))))[:BUDGET]
    Y = np.array([[label(i)["OVR+"], label(i)["Age-"]] for i in idx])
    print(f"Loaded {len(X)} players; labels bought: {spent()}")
    predict = fit_goals(Z, np.array(idx), Y)

    cols = [j for j, n in enumerate(names) if n not in SUMMARY]
    top = X.max(0)
    advice = {}
    print("Best stat to train per youngster (predicted OVR+ gain from +0.5 SD in that stat):")
    for r in ROWS:
        base = predict(Z[r][None])[0][0]
        Q = np.repeat(X[r][None], len(cols), 0)
        for k, j in enumerate(cols):
            Q[k, j] = min(X[r, j] + STEP * sd[j], top[j])
        gain = predict((Q - mu) / sd)[0] - base
        order = np.argsort(-gain)
        best = names[cols[order[0]]]
        advice[str(r)] = best
        tops = ", ".join(f"{names[cols[k]]} {gain[k]:+.2f}" for k in order[:3])
        print(f"  row {r:4d}  OVR {label(r)['OVR+']:5.1f}  Age {label(r)['Age-']:4.1f}  -> {best:18s} ({tops})")
    print(json.dumps({"advice": advice}))
