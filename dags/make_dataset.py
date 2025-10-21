# dags/make_dataset.py
# Creates one CSV under /data/raw named green_YYYY-MM.csv (200 rows)
# Uses only Python stdlib (no pandas needed).

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import os, csv, random
#from airflow.utils.context import get_current_context

def make_csv(month: str, out_dir: str = "/data/raw", n: int = 200, seed: int | None = None):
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
        rows.append([
            pickup.isoformat(),
            dropoff.isoformat(),
            trip_distance,
            passenger_count,
            pu,
            do,
        ])

    path = os.path.join(out_dir, f"green_{month}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "lpep_pickup_datetime",
            "lpep_dropoff_datetime",
            "trip_distance",
            "passenger_count",
            "PULocationID",
            "DOLocationID",
        ])
        w.writerows(rows)

    print(f"[make_csv] wrote {len(rows)} rows to {path}")

with DAG(
    dag_id="make_dataset",
    start_date=datetime(2019, 1, 1),
    schedule=None,      # run manually for now
    catchup=False,
    tags=["demo","batch"],
) as dag:
    task = PythonOperator(
        task_id="make_csv",
        python_callable=make_csv,
        op_kwargs={
            "month": "{{ ds[:7] }}",    # e.g., 2025-09
            "out_dir": "/data/raw",
            "n": 200,
        },
    )
