import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.canteen.clean import clean

CATEGORICAL = ["day_type", "block"]


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def build_pipeline(model, features):
    numeric = [c for c in features if c not in CATEGORICAL]
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def main():
    p = load_params()
    train_path = p["paths"]["train"]
    sha = hashlib.sha256(Path(train_path).read_bytes()).hexdigest()  # original file

    df = clean(pd.read_csv(train_path))
    X, y = df[p["features"]], df[p["target"]]
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])

    candidates = [
        ("ridge", Ridge, {"alpha": 1.0}),
        ("random_forest", RandomForestRegressor,
         {"n_estimators": 200, "max_depth": 8, "random_state": 42}),
        ("gradient_boosting", GradientBoostingRegressor,
         {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "random_state": 42}),
    ]

    best = {"mae": float("inf")}
    for name, cls, params in candidates:
        with mlflow.start_run(run_name=name) as run:
            pipe = build_pipeline(cls(**params), p["features"]).fit(X_tr, y_tr)
            mae = mean_absolute_error(y_val, pipe.predict(X_val))
            mlflow.log_param("data_sha256", sha)
            mlflow.log_param("model_type", name)
            mlflow.log_params(params)
            mlflow.log_metric("mae_val", mae)
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
            print(f"{name}: mae_val={mae:.2f}  run_id={run.info.run_id}")
            if mae < best["mae"]:
                best = {"mae": mae, "run_id": run.info.run_id, "pipe": pipe, "name": name}

    model_name = p["mlflow"]["model_name"]
    mv = mlflow.register_model(f"runs:/{best['run_id']}/model", model_name)
    MlflowClient().set_registered_model_alias(model_name, "champion", mv.version)
    joblib.dump(best["pipe"], p["paths"]["model"])

    print("\nBEST:", best["name"], "mae_val", round(best["mae"], 2))
    print("best_run_id:", best["run_id"])
    print("registered:", model_name, "version", mv.version, "alias champion set")


if __name__ == "__main__":
    main()