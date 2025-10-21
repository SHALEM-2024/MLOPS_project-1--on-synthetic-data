# dags/batch_score_and_drift.py
# Scores /data/silver/features_YYYY-MM.csv with the Production model from MLflow,
# writes predictions to /data/gold/preds_YYYY-MM.csv, then computes simple PSI drift
# vs a reference month and saves /data/gold/drift_YYYY-MM.csv (and logs to MLflow).

from airflow import DAG
from airflow.operators.python import PythonOperator, get_current_context
from airflow.operators.empty import EmptyOperator
from datetime import datetime
import os
import pandas as pd
import numpy as np
import mlflow
from mlflow.tracking import MlflowClient
from airflow.operators.python import PythonOperator, get_current_context


SILVER_DIR = "/data/silver"
GOLD_DIR   = "/data/gold"

MODEL_NAME = "taxi_duration_prediction"   # change if you used a different name
EXPERIMENT = "nyc-batch-serve"        # same experiment we used before

def _month() -> str:
    ctx = get_current_context()
    # Prefer modern keys; fall back to old ones if needed
    ld = (
        ctx.get("logical_date")           # Airflow ≥2.3 standard
        or ctx.get("execution_date")      # older alias
        or getattr(ctx.get("ti"), "logical_date", None)  # via task instance
    )
    if ld is not None:
        return ld.strftime("%Y-%m")
    # last resort: legacy ds if present
    ds = ctx.get("ds")
    if ds:
        return ds[:7]
    raise KeyError("No logical date found in task context")


def _path_features(month: str) -> str:
    return os.path.join(SILVER_DIR, f"features_{month}.csv")

def _path_preds(month: str) -> str:
    os.makedirs(GOLD_DIR, exist_ok=True)
    return os.path.join(GOLD_DIR, f"preds_{month}.csv")

def _path_drift(month: str) -> str:
    os.makedirs(GOLD_DIR, exist_ok=True)
    return os.path.join(GOLD_DIR, f"drift_{month}.csv")


def _resolve_model_uri(model_name: str, experiment_name: str) -> str:
    c = MlflowClient()

    # 1) Try registry (Production, then latest)
    try:
        versions = list(c.search_model_versions(f"name='{model_name}'"))
    except Exception:
        versions = []
    if versions:
        prods = [v for v in versions if v.current_stage == "Production"]
        if prods:
            return f"models:/{model_name}/Production"
        latest = max(versions, key=lambda v: int(v.version))
        return f"models:/{model_name}/{latest.version}"

    # 2) Fallback: latest finished training run with a "model" artifact
    exp = c.get_experiment_by_name(experiment_name)
    if exp is not None:
        runs = c.search_runs(
            [exp.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=50,
        )
        for r in runs:
            candidate = f"runs:/{r.info.run_id}/model"
            try:
                # probe by trying to load it
                mlflow.sklearn.load_model(candidate)
                return candidate
            except Exception:
                continue

    raise RuntimeError(
        f"No model found. Registry has no versions for '{model_name}', "
        f"and no suitable training run artifacts were found in experiment '{experiment_name}'."
    )

def score_batch():
    month = _month()
    feats_path = _path_features(month)
    if not os.path.exists(feats_path):
        raise FileNotFoundError(f"Missing features file: {feats_path}. Run the Step 5 DAG first for {month}.")

    # MLflow setup
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://172.17.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)

    # Load features
    df = pd.read_csv(feats_path)
    X = df.drop(columns=["duration_bucket"], errors="ignore")

    # Load model from registry
    model_uri = _resolve_model_uri(MODEL_NAME, EXPERIMENT)
    model = mlflow.sklearn.load_model(model_uri)

    # Predict
    preds = model.predict(X)
    out = df.copy()
    out["pred"] = preds

    # Write gold
    preds_path = _path_preds(month)
    out.to_csv(preds_path, index=False)
    print(f"[score] wrote {len(out)} rows -> {preds_path} using {model_uri}")

    # Log a simple scoring run to MLflow
    with mlflow.start_run(run_name=f"score-{month}"):
        mlflow.log_param("month", month)
        mlflow.log_param("model_uri", model_uri)
        mlflow.log_metric("scored_rows", float(len(out)))
        # (optional) if you kept true labels, you could log accuracy/F1 here too

def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index using quantile bins from reference."""
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    # quantile edges from reference, ensure unique edges
    qs = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref, qs))
    # if not enough unique edges, bail
    if len(edges) < 3:
        return 0.0
    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    ref_ratio = ref_hist / max(ref_hist.sum(), 1)
    cur_ratio = cur_hist / max(cur_hist.sum(), 1)
    # avoid div/0 and log(0)
    ref_ratio = np.where(ref_ratio == 0, 1e-6, ref_ratio)
    cur_ratio = np.where(cur_ratio == 0, 1e-6, cur_ratio)
    # PSI sum((cur - ref) * ln(cur/ref))
    return float(np.sum((cur_ratio - ref_ratio) * np.log(cur_ratio / ref_ratio)))

def drift_check(ref_month: str = "2019-04"):
    """Compute PSI for a few numeric features vs a reference month and save CSV."""
    month = _month()
    cur_path = _path_features(month)
    ref_path = _path_features(ref_month)
    if not os.path.exists(cur_path):
        raise FileNotFoundError(f"Missing current features: {cur_path}")
    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"Missing reference features: {ref_path}")

    cur = pd.read_csv(cur_path)
    ref = pd.read_csv(ref_path)

    numeric_cols = ["trip_distance", "passenger_count", "pickup_hour", "pickup_dow"]
    rows = []
    for col in numeric_cols:
        if col not in cur.columns or col not in ref.columns:
            continue
        psi = _psi(ref[col].to_numpy(dtype=float), cur[col].to_numpy(dtype=float))
        rows.append({"feature": col, "psi": psi, "flag": "drift" if psi is not None and psi > 0.2 else "ok"})

    drift_df = pd.DataFrame(rows)
    out_path = _path_drift(month)
    drift_df.to_csv(out_path, index=False)
    print(f"[drift] saved PSI table -> {out_path}\n{drift_df}")

    # Log to MLflow as a separate run
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://172.17.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"drift-{ref_month}-vs-{month}"):
        mlflow.log_param("month", month)
        mlflow.log_param("ref_month", ref_month)
        for r in rows:
            mlflow.log_metric(f"psi_{r['feature']}", float(r["psi"]) if r["psi"] is not None else np.nan)
        mlflow.log_artifact(out_path, artifact_path="drift")

with DAG(
    dag_id="batch_score_and_drift",
    start_date=datetime(2019, 1, 1),
    schedule=None,          # manual; you can switch to @monthly later
    catchup=False,
    tags=["demo","batch","score","drift"],
) as dag:

    score = PythonOperator(
        task_id="score_batch",
        python_callable=score_batch,
    )

    drift = PythonOperator(
        task_id="drift_check",
        python_callable=drift_check,
        op_kwargs={"ref_month": "2019-04"},   # change your reference here if you like
    )

    done = EmptyOperator(task_id="done")

    score >> drift >> done
