from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step2 import SKILLS, player_types


def fit_type_model(df):
    """Learn step2's player types from stats (same features/scaling as step2's clustering)."""
    X = df.drop(columns=["OVR+", "Age-", "type"])
    return make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X, df["type"])


def predict_type(model, new_players):
    """new_players: DataFrame with the same stat columns; returns the type id per player."""
    return model.predict(new_players[model.feature_names_in_])


if __name__ == "__main__":
    df = player_types()
    train, new = df.iloc[:900], df.iloc[900:]  # pretend the last 100 are unseen new players
    model = fit_type_model(train)
    pred = predict_type(model, new)
    acc = (pred == new["type"]).mean()
    print(f"Held-out agreement with step2 types: {acc:.2%}")
    print(new.assign(predicted_type=pred)[SKILLS + ["OVR+", "Age-", "predicted_type"]].head(10).to_string())
    assert acc > 0.9
