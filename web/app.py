from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from titanic_predictor import Predictor


class Passenger(BaseModel):
    pclass: Literal[1, 2, 3]
    sex: Literal["male", "female"]
    age: float | None = Field(default=None, ge=0, le=120)
    sibsp: int = Field(ge=0, le=20)
    parch: int = Field(ge=0, le=20)
    fare: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    embarked: Literal["C", "Q", "S"] | None = None


PassengerBatch = Annotated[list[Passenger], Field(min_length=1, max_length=100)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor()
    yield


app = FastAPI(
    title="Titanic Survival Predictor",
    version=version("titanic-survival-predictor"),
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.predictor.metadata["model_version"]}


@app.get("/model-info")
def model_info(request: Request):
    return request.app.state.predictor.metadata


@app.post("/predict")
def predict(passenger: Passenger, request: Request):
    return request.app.state.predictor.predict([passenger.model_dump()])[0]


@app.post("/predict/batch")
def predict_batch(passengers: PassengerBatch, request: Request):
    return request.app.state.predictor.predict([p.model_dump() for p in passengers])
