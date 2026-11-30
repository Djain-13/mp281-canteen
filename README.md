# MP281 - College Canteen Lunch Rush (Dehradun)

Group: G161  |  Problem: MP281  |  Faculty: Ravi Pratap  |  Batch: 79

| Member | Enrolment no. |
|---|---|
| Gurupal Singh | S24CSEU2146 |
| Daksh Jain | S24CSEU0870 |
| Lakshya Yadav | S24CSEU0088 |
| Dev Kumar | S24CSEU2121 |

Predicts `plates_sold` (regression, MAE) for the canteen committee.

## Pipeline
- `src/canteen/checks.py` - the seven data checks; `clean.py` - cleaning
- `src/canteen/train.py` - v1 training with MLflow, registry, `champion` alias
- `src/canteen/monitor.py` - PSI, MAE per block, v2 retrain, promotion rule
- `src/canteen/predict.py` - holdout predictions
- `app/main.py` - FastAPI (`POST /predict`, `GET /health`), JSON logs to stdout
- `Dockerfile`, `k8s/`, `.github/workflows/ci.yml`

## Run
    python -m pytest
    python -m uvicorn app.main:app --port 8000