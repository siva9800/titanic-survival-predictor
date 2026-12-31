# Titanic Survival Predictor

A scikit-learn classification model packaged as a Python library and served through a FastAPI web application.

## Model

The [OpenML Titanic dataset](https://www.openml.org/d/40945) contains 1,309 passenger records. The model uses seven features: passenger class, sex, age, siblings/spouses, parents/children, fare and embarkation port. Boat and body fields are excluded to avoid target leakage.

Training uses a stratified 80/20 split (seed 42), imputation, scaling and one-hot encoding. Random Forest was selected over Logistic Regression using five-fold cross-validation on the training set (mean ROC AUC: 0.8455 vs 0.8348).

Results on the held-out test set (262 records):

| Metric | Value |
|---|---:|
| Accuracy | 84.35% |
| Precision | 83.91% |
| Recall | 73.00% |
| F1 | 0.7807 |
| ROC AUC | 0.8899 |

See [metrics.json](src/titanic_predictor/artifacts/metrics.json) for the full results. This is an educational model, not a real-world safety assessment.

## Project structure

```text
scripts/train.py           Model training
src/titanic_predictor/     Python package and model artifacts
web/                      FastAPI application
tests/                    Unit and API tests
.github/workflows/ci.yml   CI workflow
Dockerfile
pyproject.toml
```

## Local setup

Python 3.12 is recommended. Create and activate a virtual environment, then run:

```bash
python -m pip install build
python -m build --wheel
python -m pip install dist/titanic_survival_predictor-0.1.0-py3-none-any.whl -r web/requirements.txt
python -m uvicorn web.app:app --port 8000
```

Open http://localhost:8000 or http://localhost:8000/docs for the API.

The package includes the fitted preprocessing pipeline and model, so training is not required to start the application.

### Package usage

```python
from titanic_predictor import Predictor

predictor = Predictor()
print(predictor.predict([{
    "pclass": 1, "sex": "female", "age": 29, "sibsp": 0,
    "parch": 0, "fare": 80, "embarked": "S",
}]))
```

## Docker

```bash
docker build -t titanic-predictor:0.1.0 .
docker run --rm -p 8000:8000 titanic-predictor:0.1.0
```

## API

| Method | Endpoint |
|---|---|
| GET | /health |
| GET | /model-info |
| POST | /predict |
| POST | /predict/batch |

## Retraining

```bash
python -m pip install -e .
python scripts/train.py
python -m build --wheel
```

Reinstall the new wheel or rebuild the Docker image after retraining.

Optional MLflow tracking:

```bash
python -m pip install -e ".[tracking]"
python scripts/train.py --track
mlflow ui
```

## Testing

```bash
python -m pip install httpx
python -m unittest discover -s tests -v
```

GitHub Actions builds and tests the wheel, uploads it as an artifact, and builds and smoke-tests the Docker image.
