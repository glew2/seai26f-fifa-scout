"""Step 8: which one stat should each youngster work on to raise his rating the most?"""
import contextlib
import io
import json

import numpy as np

# Importing step2 buys 50 labels covering all kinds of players and fits a rating model
# on them, which is what this ask needs. Its own report is hidden here.
with contextlib.redirect_stdout(io.StringIO()):
    import step2

X, features, model = step2.X, step2.features, step2.model
YOUNGSTERS = [8, 263, 311, 398, 433, 443, 466, 477, 501, 899]
BOOST = 10  # stat points of improvement tried on each stat, capped at 99
col = {name: j for j, name in enumerate(features)}


def span(first, last):
    return features[col[first]:col[last] + 1]


# The headline columns (PAC, SHO, ...) summarise detailed stats, so they must move together.
GROUPS = {"PAC": span("Acceleration", "Sprint Speed"), "SHO": span("Positioning", "Penalties"),
          "PAS": span("Vision", "Curve"), "DRI": span("Dribbling", "Composure"),
          "DEF": span("Interceptions", "Sliding Tackle"), "PHY": span("Jumping", "Aggression")}
# For goalkeepers the headline columns are copies of the goalkeeping stats.
KEEPER = {"GK Diving": "PAC", "GK Handling": "SHO", "GK Kicking": "PAS",
          "GK Reflexes": "DRI", "GK Positioning": "PHY"}
keeper = np.all([X[:, col[a]] == X[:, col[b]] for a, b in KEEPER.items()], axis=0)

# How much each detailed stat moves its headline column, learned from the free columns.
moves = {}
for head, parts in GROUPS.items():
    A = np.column_stack([X[~keeper][:, [col[p] for p in parts]], np.ones((~keeper).sum())])
    weights = np.linalg.lstsq(A, X[~keeper, col[head]], rcond=None)[0]
    for part, w in zip(parts, weights):
        moves[part] = (head, max(float(w), 0.0))

print(f"Learned from {step2.spent()} labelled players. Model's typical miss on a cross-check: "
      f"{np.mean(np.abs(step2.check - step2.y)):.1f} rating points.")
print(f"Each stat is raised by {BOOST} points in turn; the one with the biggest guessed rating gain wins.")
print(f"{'row':>4} {'type':<8} {'work on':<20} {'now':>4} {'guessed gain':>12}  runner-up")

advice = {}
for i in YOUNGSTERS:
    stats = list(KEEPER) + ["Reactions"] if keeper[i] else list(moves)
    changed = np.tile(X[i], (len(stats), 1))
    for row, stat in zip(changed, stats):
        step = max(min(BOOST, 99 - X[i, col[stat]]), 0)
        row[col[stat]] += step
        if keeper[i]:
            if stat in KEEPER:
                row[col[KEEPER[stat]]] += step
        else:
            head, w = moves[stat]
            row[col[head]] += w * step
    gain = model.predict(changed) - model.predict(X[i:i + 1])[0]
    first, second = np.argsort(gain)[::-1][:2]
    advice[str(i)] = stats[first]
    print(f"{i:>4} {'keeper' if keeper[i] else 'outfield':<8} {stats[first]:<20} "
          f"{X[i, col[stats[first]]]:>4.0f} {gain[first]:>+12.1f}  {stats[second]} ({gain[second]:+.1f})")

print("Caution: these are model estimates from how players differ, not proof of what training does.")
print("Where the gain is close to the runner-up's, or far below the typical miss, treat it as a tip only.")
print(json.dumps({"advice": advice}))
