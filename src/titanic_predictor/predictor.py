import json
from importlib.resources import files

import joblib
import pandas as pd

FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


class Predictor:
    """Load a trained pipeline once and reuse it for subsequent predictions."""

    def __init__(self):
        artifacts = files("titanic_predictor").joinpath("artifacts")
        with artifacts.joinpath("model.joblib").open("rb") as handle:
            self._model = joblib.load(handle)
        self.metadata = json.loads(artifacts.joinpath("metrics.json").read_text())

    def predict(self, passengers):
        rows = list(passengers)
        if not rows:
            raise ValueError("At least one passenger is required")
        for row in rows:
            if set(row) != set(FEATURES):
                raise ValueError("Expected fields: " + ", ".join(FEATURES))

        frame = pd.DataFrame(rows, columns=FEATURES).fillna(float("nan"))
        for column in ["pclass", "age", "sibsp", "parch", "fare"]:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        labels = self._model.predict(frame)
        positive_index = list(self._model.classes_).index(1)
        probabilities = self._model.predict_proba(frame)[:, positive_index]
        return [
            {"survived": int(label), "survival_probability": round(float(prob), 4)}
            for label, prob in zip(labels, probabilities)
        ]
