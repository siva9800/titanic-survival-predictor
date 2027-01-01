import argparse
import json
from pathlib import Path

import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from titanic_predictor.predictor import FEATURES

SEED = 42
OUTPUT = Path(__file__).resolve().parents[1] / "src/titanic_predictor/artifacts"


def make_pipeline(classifier):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, ["age", "sibsp", "parch", "fare"]),
        ("categorical", categorical, ["pclass", "sex", "embarked"]),
    ])
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def train(track=False):
    dataset = fetch_openml(data_id=40945, as_frame=True, parser="auto")
    X = dataset.data[FEATURES].copy()
    # OpenML stores passenger class as a category; the API uses an integer.
    X["pclass"] = X["pclass"].astype(int)
    X["sex"] = X["sex"].astype(object)
    X["embarked"] = X["embarked"].astype(object)
    y = dataset.target.astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=6, random_state=SEED, n_jobs=1
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {}
    pipelines = {}
    for name, classifier in candidates.items():
        pipeline = make_pipeline(classifier)
        fold_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        scores[name] = {
            "mean_roc_auc": round(float(fold_scores.mean()), 6),
            "std_roc_auc": round(float(fold_scores.std()), 6),
        }
        pipelines[name] = pipeline

    selected = max(scores, key=lambda name: scores[name]["mean_roc_auc"])
    model = pipelines[selected].fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions), 4),
        "recall": round(recall_score(y_test, predictions), 4),
        "f1": round(f1_score(y_test, predictions), 4),
        "roc_auc": round(roc_auc_score(y_test, probabilities), 4),
    }
    metadata = {
        "dataset": "OpenML Titanic (40945)",
        "model": selected,
        "model_version": "0.2.0",
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "features": FEATURES,
        "cv_results": scores,
        "test_metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT / "model.joblib", compress=3)
    (OUTPUT / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")

    if track:
        import mlflow

        mlflow.set_experiment("titanic-survival")
        with mlflow.start_run(run_name=selected):
            mlflow.log_params({
                "model": selected, "seed": SEED, "dataset_id": 40945,
                "training_rows": len(X_train), "test_rows": len(X_test),
            })
            mlflow.log_metrics(metrics)
            for name, result in scores.items():
                mlflow.log_metric(f"{name}_cv_roc_auc", result["mean_roc_auc"])
            mlflow.log_artifacts(str(OUTPUT), artifact_path="model")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", action="store_true", help="Log the training run to MLflow")
    train(track=parser.parse_args().track)
