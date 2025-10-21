# dags/train_simple_model.py
# Train LogisticRegression on silver features, log metrics + artifacts to MLflow,
# and register using the classic artifact path (no logged-models API).

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import os, tempfile, shutil

# Optional: keep logs quiet about Git
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import pandas as pd
import mlflow
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

SILVER_DIR = "/data/silver"

def _path_for(month: str) -> str:
    return os.path.join(SILVER_DIR, f"features_{month}.csv")

def _load_months(months):
    dfs = []
    for m in months:
        p = _path_for(m)
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing features file: {p}. "
                f"Run the 'batch_generate_validate_log' DAG for month {m} first."
            )
        dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)
    df["duration_bucket"] = df["duration_bucket"].astype(str)
    return df

def train_and_log(train_months: list[str],
                  valid_month: str,
                  register_name: str = "taxi_duration_bucket",
                  min_f1_macro: float = 0.60):
    # 1) Load data
    train_df = _load_months(train_months)
    valid_df = _load_months([valid_month])

    y_tr = train_df["duration_bucket"]
    X_tr = train_df.drop(columns=["duration_bucket"])
    y_va = valid_df["duration_bucket"]
    X_va = valid_df.drop(columns=["duration_bucket"])

    # 2) Pipeline: passthrough numeric + one-hot encode categorical IDs
    num_cols = ["trip_distance", "passenger_count", "pickup_hour", "pickup_dow"]
    cat_cols = ["PULocationID", "DOLocationID"]

    pre = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    clf = LogisticRegression(max_iter=1000)
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    # 3) Train and evaluate
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_va)
    f1 = f1_score(y_va, preds, average="macro")
    report_txt = classification_report(y_va, preds)

    # 4) Log to MLflow (classic artifact path)
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://172.17.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("nyc-batch-serve")

    with mlflow.start_run(run_name=f"train_{'_'.join(train_months)}__val_{valid_month}") as run:
        run_id = run.info.run_id

        # Params + metrics
        mlflow.log_param("algo", "logreg")
        mlflow.log_param("train_months", ",".join(train_months))
        mlflow.log_param("valid_month", valid_month)
        mlflow.log_metric("f1_macro", float(f1))

        # Save text report
        os.makedirs("/tmp/artifacts", exist_ok=True)
        rpt = "/tmp/artifacts/classification_report.txt"
        with open(rpt, "w") as f:
            f.write(report_txt)
        mlflow.log_artifact(rpt, artifact_path="eval")

        # >>> Key change: save, then log folder (no `log_model`)
        tmp_dir = tempfile.mkdtemp(prefix="sk_model_")
        local_model_dir = os.path.join(tmp_dir, "model")
        # Save sklearn pipeline locally
        mlflow.sklearn.save_model(pipe, path=local_model_dir)
        # Upload the saved folder under run artifacts at "model/"
        mlflow.log_artifacts(local_model_dir, artifact_path="model")
        shutil.rmtree(tmp_dir, ignore_errors=True)

        # Optionally register from the run artifact path
        if f1 >= float(min_f1_macro):
            # This points to the artifact we just logged
            model_uri = f"runs:/{run_id}/model"
            mlflow.register_model(model_uri, register_name)
            print(f"[mlflow] Registered model: {register_name} from {model_uri}")

        print(f"[train] f1_macro={f1:.4f}")

with DAG(
    dag_id="train_simple_model",
    start_date=datetime(2019, 1, 1),
    schedule=None,
    catchup=False,
    tags=["demo", "batch", "train"],
) as dag:
    train_task = PythonOperator(
        task_id="train_and_log",
        python_callable=train_and_log,
        op_kwargs={
            "train_months": ["2019-01", "2019-02", "2019-03"],
            "valid_month": "2019-04",
            "register_name": "taxi_duration_bucket",
            "min_f1_macro": 0.60,
        },
    )
