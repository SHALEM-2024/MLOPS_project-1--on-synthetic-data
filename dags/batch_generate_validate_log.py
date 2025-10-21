# dags/batch_generate_validate_log.py
# One DAG with 3 tasks:
#   1) make_dataset        -> /data/raw/green_YYYY-MM.csv
#   2) validate_and_log    -> bronze/ok + bronze/bad, log metrics to MLflow
#   3) make_features       -> /data/silver/features_YYYY-MM.csv
#
# We don’t template {{ ds }}. We read the run date at runtime via get_current_context().

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator, get_current_context  # <-- fixed
from datetime import datetime, timedelta
import os, csv, random
import pandas as pd
import mlflow

RAW_DIR = "/data/raw"
BRONZE_OK = "/data/bronze/ok"
BRONZE_BAD = "/data/bronze/bad"
SILVER_DIR = "/data/silver"

def _month() -> str:
    """Return current run month as 'YYYY-MM' from Airflow context."""
    ctx = get_current_context()
    return ctx["ds"][:7]

def _month_to_path(month: str, folder: str, prefix: str = "green", ext: str = "csv"):
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{prefix}_{month}.{ext}")

def make_csv(out_dir: str = RAW_DIR, n: int = 200, seed: int | None = None):
    month = _month()
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed or (hash(month) & 0xFFFFFFFF))
    rows = []
    for _ in range(n):
        day = rng.randint(1, 28)
        hour = rng.randint(0, 23)
        minute = rng.randint(0, 59)
        pickup = datetime.fromisoformat(f"{month}-{day:02d}T{hour:02d}:{minute:02d}:00")
        dur = rng.randint(3, 60)  # minutes
        dropoff = pickup + timedelta(minutes=dur)
        trip_distance = round(rng.uniform(0.5, 15.0), 2)
        passenger_count = rng.randint(1, 4)
        pu = rng.randint(1, 50)
        do = rng.randint(1, 50)
        rows.append([pickup.isoformat(), dropoff.isoformat(), trip_distance, passenger_count, pu, do])

    path = _month_to_path(month, out_dir)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "lpep_pickup_datetime","lpep_dropoff_datetime",
            "trip_distance","passenger_count","PULocationID","DOLocationID"
        ])
        w.writerows(rows)
    print(f"[make_csv] wrote {len(rows)} rows -> {path}")

def validate_and_log():
    month = _month()
    raw_path = _month_to_path(month, RAW_DIR)
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Missing raw file: {raw_path}. Run make_dataset first.")

    df = pd.read_csv(raw_path, parse_dates=["lpep_pickup_datetime","lpep_dropoff_datetime"])
    before = len(df)

    required = ["lpep_pickup_datetime","lpep_dropoff_datetime","trip_distance",
                "passenger_count","PULocationID","DOLocationID"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Column missing: {c}")

    mask = (
        df["lpep_pickup_datetime"].notna()
        & df["lpep_dropoff_datetime"].notna()
        & (df["trip_distance"].between(0.0, 100.0))
    )
    ok = df[mask].copy()
    bad = df[~mask].copy()
    after = len(ok)
    ok_path  = _month_to_path(month, BRONZE_OK)
    bad_path = _month_to_path(month, BRONZE_BAD)
    ok.to_csv(ok_path, index=False)
    bad.to_csv(bad_path, index=False)
    valid_ratio = after / max(before, 1)
    print(f"[validate] rows: before={before} after={after} valid_ratio={valid_ratio:.3f}")
    print(f"[validate] ok -> {ok_path} | bad -> {bad_path}")

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://172.17.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("nyc-batch-serve")
    with mlflow.start_run(run_name=f"validate-{month}"):
        mlflow.log_param("month", month)
        mlflow.log_metric("rows_before", before)
        mlflow.log_metric("rows_after", after)
        mlflow.log_metric("valid_ratio", valid_ratio)

    if valid_ratio < 0.90:
        raise ValueError(f"Validation failed: valid_ratio={valid_ratio:.2%} < 90%.")

def make_features():
    month = _month()
    ok_path = _month_to_path(month, BRONZE_OK)
    if not os.path.exists(ok_path):
        raise FileNotFoundError(f"Expected OK file at {ok_path}. Did validation run?")

    df = pd.read_csv(ok_path, parse_dates=["lpep_pickup_datetime","lpep_dropoff_datetime"]).copy()
    df["duration_min"] = (df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]).dt.total_seconds() / 60.0
    df = df[(df["duration_min"] >= 1.0) & (df["duration_min"] <= 180.0)].copy()
    df["pickup_hour"] = df["lpep_pickup_datetime"].dt.hour
    df["pickup_dow"]  = df["lpep_pickup_datetime"].dt.dayofweek
    bins   = [-1, 10, 25, 10**9]
    labels = ["short", "medium", "long"]
    df["duration_bucket"] = pd.cut(df["duration_min"], bins=bins, labels=labels)

    keep = ["trip_distance","passenger_count","pickup_hour","pickup_dow",
            "PULocationID","DOLocationID","duration_bucket"]
    feat = df[keep].dropna().copy()

    silver_path = _month_to_path(month, SILVER_DIR, prefix="features")
    feat.to_csv(silver_path, index=False)
    print(f"[features] wrote {len(feat)} rows -> {silver_path}")

with DAG(
    dag_id="batch_generate_validate_log",
    start_date=datetime(2019, 1, 1),
    schedule=None,
    catchup=False,
    tags=["demo","batch"],
) as dag:

    make = PythonOperator(
        task_id="make_dataset",
        python_callable=make_csv,
        op_kwargs={"out_dir": RAW_DIR, "n": 200},
    )

    validate_log = PythonOperator(
        task_id="validate_and_log",
        python_callable=validate_and_log,
    )

    features = PythonOperator(
        task_id="make_features",
        python_callable=make_features,
    )

    done = EmptyOperator(task_id="done")

    make >> validate_log >> features >> done
