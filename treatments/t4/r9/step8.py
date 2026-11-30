"""Step 8: for each youngster, which one stat to train to raise his OVR+ the most (reuses step 2's model)."""
import json
import numpy as np
from oracle import spent
from step1 import load
from step2 import train_ovr_model

YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
SUMMARY = {"PAC", "SHO", "PAS", "DRI", "DEF", "PHY"}  # card summaries, not trainable on their own


def best_stat(X, feats, rows=YOUNGSTERS):
    # Reuse step 2: <= 50 diverse labels, ridge model of OVR+ from the free stats.
    model, mae = train_ovr_model(X)
    scaler, ridge = model[0], model[-1]
    cap = X.max(0)  # nobody can go past the best value seen in the data
    ok = np.array([f not in SUMMARY for f in feats])
    out = {}
    for r in rows:
        # Realistic effort: up to +1 standard deviation, limited by headroom to the cap.
        step = np.minimum(scaler.scale_, cap - X[r])
        gain = ridge.coef_ / scaler.scale_ * step
        gain[~ok] = -np.inf
        j = int(np.argmax(gain))
        out[r] = (feats[j], float(step[j]), float(gain[j]), float(model.predict(X[r:r + 1])[0]))
    return out, mae


if __name__ == "__main__":
    X, feats = load()
    advice, mae = best_stat(X, feats)
    print(f"Labelled {spent()} players; OVR model CV mean abs error {mae:.2f}.")
    print("Train the stat whose realistic gain (up to +1 SD, capped at the best seen) lifts predicted OVR+ most.")
    print(f"{'row':>5} {'pred OVR':>9} {'work on':>20} {'+points':>8} {'OVR gain':>9}")
    for r, (name, step, g, p) in advice.items():
        print(f"{r:>5} {p:>9.1f} {name:>20} {step:>8.1f} {g:>9.2f}")
    print(json.dumps({"advice": {str(r): v[0] for r, v in advice.items()}}))
