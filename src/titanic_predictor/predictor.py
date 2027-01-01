import json
import warnings
from importlib.resources import files

import joblib
import pandas as pd
import sklearn

FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
NUMERIC = ["pclass", "age", "sibsp", "parch", "fare"]


class Predictor:
    """Load a trained pipeline once and reuse it for subsequent predictions."""

    def __init__(self):
        artifacts = files("titanic_predictor").joinpath("artifacts")
        self.metadata = json.loads(artifacts.joinpath("metrics.json").read_text())
        trained_with = self.metadata["sklearn_version"]
        if trained_with != sklearn.__version__:
            # A pickled scikit-learn model is only guaranteed to load correctly
            # with the version that saved it.
            warnings.warn(
                f"Model was trained with scikit-learn {trained_with}, "
                f"but {sklearn.__version__} is installed",
                stacklevel=2,
            )
        with artifacts.joinpath("model.joblib").open("rb") as handle:
            self._model = joblib.load(handle)

    def predict(self, passengers):
        rows = list(passengers)
        if not rows:
            raise ValueError("At least one passenger is required")
        for row in rows:
            if set(row) != set(FEATURES):
                raise ValueError("Expected fields: " + ", ".join(FEATURES))

        frame = pd.DataFrame(rows, columns=FEATURES, dtype=object)
        # Normalize missing values regardless of batch composition.
        frame = frame.where(frame.notna(), float("nan"))
        frame[NUMERIC] = frame[NUMERIC].apply(pd.to_numeric, errors="raise")
        labels = self._model.predict(frame)
        positive_index = list(self._model.classes_).index(1)
        probabilities = self._model.predict_proba(frame)[:, positive_index]
        return [
            {"survived": int(label), "survival_probability": round(float(prob), 4)}
            for label, prob in zip(labels, probabilities, strict=True)
        ]
