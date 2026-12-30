# Titanic Survival Predictor

A binary classification project using the Titanic dataset from OpenML (via scikit-learn). The model predicts whether a passenger survived and returns a survival probability.

The model and preprocessing are distributed as a Python package. A separate FastAPI application imports the installed package; neither training code nor training data is needed at inference time.

## How it works

```text
OpenML dataset -> train/test split -> preprocessing + model selection
                                         |
                                   model.joblib
                                         |
                                   Python wheel
                                         |
                                  FastAPI -> Docker
```

Training is performed offline. The API loads the fitted pipeline once on startup, then handles individual and batch predictions on CPU.

### Dataset and model

- Dataset: [OpenML Titanic, ID 40945](https://www.openml.org/d/40945), 1,309 passengers.
- Features: passenger class, sex, age, siblings/spouses aboard, parents/children aboard, fare and embarkation port.
- Target: `survived` (0 = did not survive, 1 = survived).
- Boat and body information are excluded because they reveal information about the outcome. Names, tickets, cabin and destination are not used.
- Missing numeric values are imputed with the training median; categorical values use the most frequent category. Numeric features are scaled and categorical features are one-hot encoded.
- A stratified 80/20 split is used with seed 42. Two classifiers are compared using five-fold cross-validation on the training set only, using mean ROC AUC. The preprocessing pipeline is fitted separately inside each fold to prevent leakage.

| Candidate | Mean CV ROC AUC |
|---|---:|
| Logistic Regression | 0.8348 |
| Random Forest | 0.8455 |

Random Forest was selected, then evaluated on the held-out test set (262 passengers).

| Test metric | Value |
|---|---:|
| Accuracy | 84.35% |
| Precision | 83.91% |
| Recall | 73.00% |
| F1 score | 0.7807 |
| ROC AUC | 0.8899 |

Confusion matrix (rows = actual, columns = predicted; order 0, 1): `[[148, 14], [27, 73]]`. The full results are in [metrics.json](src/titanic_predictor/artifacts/metrics.json).

These are results on one historical dataset split, not guarantees about future performance. The features include historical demographic information; this is an educational demonstration, not a real-world safety tool.

## Run locally

Python 3.12 is recommended.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows Git Bash: source .venv/Scripts/activate

python -m pip install build
python -m build --wheel
python -m pip install dist/titanic_survival_predictor-0.1.0-py3-none-any.whl
python -m pip install -r web/requirements.txt
python -m uvicorn web.app:app --port 8000
```

Open http://localhost:8000. Interactive API documentation is at http://localhost:8000/docs.

### Python package usage

The package can be used without the web application.

```python
from titanic_predictor import Predictor

predictor = Predictor()
print(predictor.predict([{
    "pclass": 1,
    "sex": "female",
    "age": 29,
    "sibsp": 0,
    "parch": 0,
    "fare": 80,
    "embarked": "S",
}]))
```

### API

| Method | Route | Purpose |
|---|---|---|
| GET | /health | Readiness of the running application |
| GET | /model-info | Model version, features and evaluation results |
| POST | /predict | Predict one passenger |
| POST | /predict/batch | Predict a list of 1–100 passengers |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass":1,"sex":"female","age":29,"sibsp":0,"parch":0,"fare":80,"embarked":"S"}'
```

Age, fare and embarkation port may be null. Input validation is handled by Pydantic.

## Run in Docker

```bash
docker build -t titanic-predictor:0.1.0 .
docker run --rm -p 8000:8000 titanic-predictor:0.1.0
```

The first Docker stage builds a wheel. The second installs the wheel and web dependencies, runs as a non-root user and exposes a health check. Training is not performed when the image builds or starts.

## Retrain

The fitted pipeline and its evaluation metadata are checked into the repository for a simple offline demo. To reproduce training:

```bash
python -m pip install -e .
python scripts/train.py
python -m build --wheel
```

Training downloads the dataset through `fetch_openml` if it is not already cached. The script replaces `model.joblib` and `metrics.json` in the package source. Rebuild and reinstall the wheel (or rebuild the Docker image) to serve the new model.

Optional experiment tracking:

```bash
python -m pip install -e ".[tracking]"
python scripts/train.py --track
mlflow ui
```

The training script logs model selection scores, held-out metrics, parameters and model files to MLflow. The web app does not depend on MLflow.

## Tests and delivery

```bash
python -m pip install httpx
python -m unittest discover -s tests -v
```

GitHub Actions builds the wheel, installs it, runs unit/API tests, uploads the wheel and builds and smoke-tests the Docker image. The workflow does not retrain automatically on application changes. A model release can be reviewed in a pull request by comparing metrics and the artifact, then bumping the model/package version and rebuilding the image. In a larger production system I would place model artifacts in a versioned object store or model registry and promote approved versions through environments.

## Layout

```text
scripts/train.py                 Training and evaluation
src/titanic_predictor/           Installable inference package
  artifacts/                    Fitted pipeline and evaluation metadata
web/                            Downstream API and HTML form
tests/                          Prediction and API tests
.github/workflows/ci.yml         Build and test automation
Dockerfile                      Container build
pyproject.toml                  Package metadata and dependencies
```
