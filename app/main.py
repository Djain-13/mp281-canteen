import json
import logging
import sys
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI
from pydantic import BaseModel, Field

with open("params.yaml") as f:
    PARAMS = yaml.safe_load(f)


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {"level": record.levelname, "message": record.getMessage()}
        payload.update(getattr(record, "data", {}))
        return json.dumps(payload)


logger = logging.getLogger("canteen")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)   # stdout, never a file
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)


class PredictRequest(BaseModel):
    students_on_campus: int = Field(..., ge=0)
    menu_price_rs: int = Field(..., ge=0)
    temp_c: float = Field(..., le=75)                    # client rule 1
    exam_days_left: int = Field(..., ge=0)
    special_dishes: int = Field(..., ge=0)
    queue_minutes_yesterday: float = Field(..., ge=1)    # client rule 2
    day_type: Literal["weekday", "saturday", "holiday"]
    block: Literal["A-Block", "B-Block", "Hostel"]


app = FastAPI(title="MP281 canteen API")


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(PARAMS["paths"]["model"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    row = pd.DataFrame([req.model_dump()])[PARAMS["features"]]
    pred = float(get_model().predict(row)[0])
    logger.info("prediction", extra={"data": {**req.model_dump(), "prediction": round(pred, 2)}})
    return {"prediction": pred}