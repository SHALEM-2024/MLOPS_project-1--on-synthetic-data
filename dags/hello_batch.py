# dags/hello_batch.py
# A single-task DAG that prints a message (manual trigger)

from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime

with DAG(
    dag_id="hello_batch",
    start_date=datetime(2019, 1, 1),
    schedule=None,          # no schedule; run manually
    catchup=False,
    tags=["demo", "batch"],
) as dag:

    say_hi = BashOperator(
        task_id="say_hi",
        bash_command='echo "Hello from Airflow! $(date -u)"'
    )
