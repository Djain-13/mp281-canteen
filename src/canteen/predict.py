import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.canteen.train import load_params


def main():
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mv = MlflowClient().get_model_version_by_alias(p["mlflow"]["model_name"], "champion")
    print("champion is version", mv.version)

    model = joblib.load(p["paths"]["model"])      # this file holds the champion
    h = pd.read_csv(p["paths"]["holdout"])
    preds = model.predict(h[p["features"]])

    out = pd.DataFrame({"record_id": h["record_id"], "prediction": preds})
    out.to_csv("predictions/holdout_predictions.csv", index=False)
    print(out.shape)
    print(out["prediction"].describe())


if __name__ == "__main__":
    main()