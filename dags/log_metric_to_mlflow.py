# dags/log_metric_to_mlflow.py
# Reads /data/raw/green_YYYY-MM.csv, computes simple stats,
# and logs them to MLflow as a run.

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import os, pandas as pd, mlflow

def log_stats(month: str, raw_dir: str = "/data/raw"):
    path = os.path.join(raw_dir, f"green_{month}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Expected file not found: {path}. "
                                "Run the make_dataset DAG first for the same month.")

    df = pd.read_csv(path)
    rows = len(df)
    avg_dist = float(df["trip_distance"].mean())

    # Use the Airflow env var if present; fallback to common defaults
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://host.docker.internal:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("nyc-batch-serve")  # reuse the experiment from Step 1

    with mlflow.start_run(run_name=f"dataset-{month}"):
        mlflow.log_param("month", month)
        mlflow.log_metric("rows", rows)
        mlflow.log_metric("avg_trip_distance", avg_dist)
        print(f"[mlflow] logged rows={rows}, avg_trip_distance={avg_dist:.3f} for {month}")

with DAG(
    dag_id="log_metric_to_mlflow",
    start_date=datetime(2019, 1, 1),
    schedule=None,   # manual trigger
    catchup=False,
    tags=["demo","batch","mlflow"],
) as dag:
    task = PythonOperator(
        task_id="log_to_mlflow",
        python_callable=log_stats,
        op_kwargs={
            "month": "{{ ds[:7] }}",   # e.g., 2025-09
            "raw_dir": "/data/raw",
        },
    )
