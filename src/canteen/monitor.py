import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from src.canteen.clean import clean
from src.canteen.train import CATEGORICAL, build_pipeline, load_params


def psi(expected, actual, bins=10):
    """PSI with bin edges from the train column (deciles); same edges for later."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    inner = edges[1:-1]
    e = np.bincount(np.searchsorted(inner, expected, side="right"), minlength=len(edges) - 1)
    a = np.bincount(np.searchsorted(inner, actual, side="right"), minlength=len(edges) - 1)
    e = np.clip(e / e.sum(), 1e-4, None)
    a = np.clip(a / a.sum(), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    p = load_params()
    feats, tgt = p["features"], p["target"]
    train_df = clean(pd.read_csv(p["paths"]["train"]))
    later = (pd.read_csv(p["paths"]["later"])
             .sort_values("date", kind="stable").reset_index(drop=True))
    v1 = joblib.load(p["paths"]["model"])          # v1, trained on train only

    # 1. PSI for every numeric column
    num_cols = [c for c in feats if c not in CATEGORICAL]
    psis = {c: round(psi(train_df[c], later[c]), 4) for c in num_cols}
    most_drifted = max(psis, key=psis.get)

    # 2. v1 MAE per block on later.csv
    err = (later[tgt] - v1.predict(later[feats])).abs()
    mae_by_group = err.groupby(later["block"]).mean().round(2).to_dict()
    worst = max(mae_by_group, key=mae_by_group.get)

    # 3. Retrain v2 on train + first 70% of later; compare on last 30%
    cut = int(len(later) * 0.7)
    first, last = later.iloc[:cut], later.iloc[cut:]
    both = pd.concat([train_df, first])
    v2 = build_pipeline(Ridge(alpha=1.0), feats).fit(both[feats], both[tgt])
    mae1 = mean_absolute_error(last[tgt], v1.predict(last[feats]))
    mae2 = mean_absolute_error(last[tgt], v2.predict(last[feats]))

    # 4. Promotion rule: v2 must be at least 8% better
    decision = "promote" if mae2 <= 0.92 * mae1 else "keep"

    # Log and register v2 as version 2 (always); alias moves only if promoted
    sha = hashlib.sha256(Path(p["paths"]["train"]).read_bytes()).hexdigest()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("data_sha256", sha)
        mlflow.log_param("model_type", "ridge_retrain")
        mlflow.log_metric("mae_v1_check", mae1)
        mlflow.log_metric("mae_v2_check", mae2)
        info = mlflow.sklearn.log_model(v2, name="model", serialization_format="cloudpickle")
    name = p["mlflow"]["model_name"]
    mv = mlflow.register_model(info.model_uri, name)
    if decision == "promote":
        MlflowClient().set_registered_model_alias(name, "champion", mv.version)
        joblib.dump(v2, p["paths"]["model"])

    print("psi:", psis)
    print("most_drifted_feature:", most_drifted)
    print("mae_by_group:", mae_by_group)
    print("worst_served_group:", worst)
    print("mae_v1_on_check:", round(mae1, 2))
    print("mae_v2_on_check:", round(mae2, 2))
    print("needed for promotion: <=", round(0.92 * mae1, 2))
    print("decision:", decision, "| registered version", mv.version)


if __name__ == "__main__":
    main()