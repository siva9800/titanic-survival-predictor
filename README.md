# Titanic survival predictor

[![CI](https://github.com/siva9800/titanic-survival-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/siva9800/titanic-survival-predictor/actions/workflows/ci.yml)

Predicts whether a Titanic passenger survived from seven details about them. The model is trained with scikit-learn, packaged as a Python wheel and served with FastAPI. There is a small form at `/` and the API docs are at `/docs`.

## Data and model

Data: the [OpenML Titanic dataset](https://www.openml.org/d/40945) (id 40945), 1,309 passengers, 38% of whom survived.

I use seven columns: `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare` and `embarked`. I left out:

- `boat` and `body`, because they were filled in after the sinking and give the answer away
- `cabin`, because it is empty for 1,014 of the 1,309 passengers
- `name` and `ticket`, which only help after some feature engineering (titles from names, for example). I kept that out of this version.

About 20% of ages are missing. Imputation, scaling and one-hot encoding all sit inside the scikit-learn pipeline, so the API runs exactly the same preprocessing as training, and age, fare and port can be sent as `null`.

I split the data 80/20 (stratified, seed 42) and compared logistic regression with a random forest using 5-fold cross-validation on the training part only. The random forest had the better mean ROC AUC (0.8455 against 0.8348) and moved less between folds. I used the test set once, at the end:

| Metric | Test set (262 passengers) |
|---|---:|
| Accuracy | 84.35% |
| Precision | 83.91% |
| Recall | 73.00% |
| F1 | 0.7807 |
| ROC AUC | 0.8899 |

Out of 100 survivors in the test set the model finds 73 and misses 27. Out of 162 who died, it wrongly marks 14 as survivors. That is with the default 0.5 cut-off. The API returns the probability too, so whoever calls it can use a different cut-off.

All the numbers are in [metrics.json](src/titanic_predictor/artifacts/metrics.json). It is a learning project, not a real risk assessment.

## Project layout

```text
scripts/train.py           training
src/titanic_predictor/     the package, with the trained model in artifacts/
web/                       FastAPI app and the form
tests/                     package and API tests
.github/workflows/ci.yml   CI
Dockerfile
pyproject.toml
```

## Run it locally

Needs Python 3.12 or newer. In a virtual environment:

```bash
python -m pip install build
python -m build --wheel
python -m pip install dist/titanic_survival_predictor-0.2.0-py3-none-any.whl -r web/requirements.txt
python -m uvicorn web.app:app --port 8000
```

Then open http://localhost:8000. No training is needed: the wheel already contains the trained pipeline.

Using the package directly:

```python
from titanic_predictor import Predictor

predictor = Predictor()
print(predictor.predict([{
    "pclass": 1, "sex": "female", "age": 29, "sibsp": 0,
    "parch": 0, "fare": 80, "embarked": "S",
}]))
```

## Docker

CI pushes an image to GitHub Container Registry on every merge to `main`:

```bash
docker run --rm -p 8000:8000 ghcr.io/siva9800/titanic-survival-predictor:latest
```

Or build it yourself:

```bash
docker build -t titanic-predictor:0.2.0 .
docker run --rm -p 8000:8000 titanic-predictor:0.2.0
```

The image runs as a non-root user and has a health check on `/health`.

## API

| Method | Endpoint | |
|---|---|---|
| GET | /health | status and model version |
| GET | /model-info | everything in metrics.json |
| POST | /predict | one passenger |
| POST | /predict/batch | 1 to 100 passengers |

## Retraining

```bash
python -m pip install -e .
python scripts/train.py
python -m build --wheel
```

Then reinstall the wheel or rebuild the image. Add `--track` to log the run to MLflow (install with `pip install -e ".[tracking]"` first).

The model ships inside the wheel, so code and model always go out together and the app starts without training. The downside is that a new model means a new release.

`metrics.json` records the scikit-learn version the model was trained with, and the predictor warns if a different version is installed, because a pickled model is only safe to load with the version that saved it. When I moved from scikit-learn 1.8.0 to 1.10.0 and retrained, the metrics came out identical.

## Tests and CI

```bash
python -m pip install httpx2 ruff
ruff check .
python -m unittest discover -s tests -v
```

CI has three jobs. `lint` runs ruff. `test` builds the wheel, installs it and runs the tests on Python 3.12 and 3.15. `container` builds the image, starts it and calls `/health` and `/predict`; on `main` it also pushes the image.

## What I would add before real use

- Load the model from the MLflow model registry instead of the wheel, so a bad model can be rolled back without a code release.
- Store a version or checksum of the training data with each model.
- Log requests and predictions, and watch for drift in age, fare and class.
- Authentication and rate limiting on the API.
- An image vulnerability scan in CI.
