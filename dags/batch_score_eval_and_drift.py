# dags/batch_score_eval_and_drift.py
# Monthly scoring + evaluation + drift guardrails.
# - Loads Production (or latest) model from MLflow
# - Scores silver features for the run month -> gold/preds_YYYY-MM.csv
# - If true labels exist ("duration_bucket"), logs F1 + confusion matrix
# - Computes PSI vs previous month for basic numeric features
# - Fails the DAG if F1 < F1_MIN or any PSI > PSI_MAX

from airflow import DAG
from airflow.operators.python import PythonOperator, get_current_context
from airflow.operators.empty import EmptyOperator
from airflow.exceptions import AirflowFailException
from datetime import datetime
import os, io
import pandas as pd
import numpy as np
import mlflow
from mlflow.tracking import MlflowClient

# Paths
SILVER_DIR = "/data/silver"
GOLD_DIR   = "/data/gold"

# Names / thresholds
MODEL_NAME = "taxi_duration_prediction"   # must match your registered model name
EXPERIMENT = "nyc-batch-serve"
F1_MIN     = 0.1
PSI_MAX    = 0.20
NUMERIC_COLS = ["trip_distance", "passenger_count", "pickup_hour", "pickup_dow"]

def _month_from_context() -> str:
    """Return 'YYYY-MM' from the task context (works across Airflow variants)."""
    ctx = get_current_context()
    ld = (
        ctx.get("logical_date")
        or ctx.get("execution_date")
        or getattr(ctx.get("ti"), "logical_date", None)
    )
    if ld is not None:
        return ld.strftime("%Y-%m")
    ds = ctx.get("ds")
    if ds:
        return ds[:7]
    raise KeyError("No logical date found in task context")

def _prev_month(ym: str) -> str:
    y, m = map(int, ym.split("-"))
    if m == 1:
        return f"{y-1}-12"
    return f"{y:04d}-{m-1:02d}"

def _feat_path(month: str) -> str:
    return os.path.join(SILVER_DIR, f"features_{month}.csv")

def _preds_path(month: str) -> str:
    os.makedirs(GOLD_DIR, exist_ok=True)
    return os.path.join(GOLD_DIR, f"preds_{month}.csv")

def _drift_path(month: str) -> str:
    os.makedirs(GOLD_DIR, exist_ok=True)
    return os.path.join(GOLD_DIR, f"drift_{month}.csv")

def _resolve_model_uri(model_name: str, experiment_name: str) -> str:
    """Prefer Production stage; otherwise latest registry version; otherwise latest run artifact."""
    c = MlflowClient()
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

    # Fallback: latest finished run with a "model" artifact
    exp = c.get_experiment_by_name(experiment_name)
    if exp:
        runs = c.search_runs(
            [exp.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=50,
        )
        for r in runs:
            candidate = f"runs:/{r.info.run_id}/model"
            try:
                mlflow.sklearn.load_model(candidate)
                return candidate
            except Exception:
                continue

    raise RuntimeError(
        f"No model found for '{model_name}', and no suitable run artifacts in experiment '{experiment_name}'."
    )

def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using reference quantile bins."""
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    qs = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref, qs))
    if len(edges) < 3:
        return 0.0
    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    ref_ratio = ref_hist / max(ref_hist.sum(), 1)
    cur_ratio = cur_hist / max(cur_hist.sum(), 1)
    ref_ratio = np.where(ref_ratio == 0, 1e-6, ref_ratio)
    cur_ratio = np.where(cur_ratio == 0, 1e-6, cur_ratio)
    return float(np.sum((cur_ratio - ref_ratio) * np.log(cur_ratio / ref_ratio)))

def score_and_eval():
    month = _month_from_context()
    feats_path = _feat_path(month)
    if not os.path.exists(feats_path):
        raise AirflowFailException(f"Missing features file: {feats_path}. Run the step-5 DAG for {month}.")

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://172.17.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)

    df = pd.read_csv(feats_path)
    X = df.drop(columns=["duration_bucket"], errors="ignore")

    model_uri = _resolve_model_uri(MODEL_NAME, EXPERIMENT)
    model = mlflow.sklearn.load_model(model_uri)

    preds = model.predict(X)
    out = df.copy()
    out["pred"] = preds
    preds_path = _preds_path(month)
    out.to_csv(preds_path, index=False)
    print(f"[score] wrote {len(out)} rows -> {preds_path} using {model_uri}")

    # Evaluation if true labels exist
    f1_val = None
    if "duration_bucket" in df.columns:
        from sklearn.metrics import f1_score, confusion_matrix
        y_true = df["duration_bucket"].astype(str).values
        f1_val = float(f1_score(y_true, preds, average="macro"))
        cm = confusion_matrix(y_true, preds, labels=["short","medium","long"])
        # Save confusion matrix CSV
        cm_df = pd.DataFrame(cm, index=["true_short","true_medium","true_long"],
                                columns=["pred_short","pred_medium","pred_long"])
        cm_csv = os.path.join(GOLD_DIR, f"confusion_{month}.csv")
        cm_df.to_csv(cm_csv, index=True)

    # Log to MLflow (score run)
    with mlflow.start_run(run_name=f"score-{month}"):
        mlflow.log_param("month", month)
        mlflow.log_param("model_uri", model_uri)
        mlflow.log_metric("scored_rows", float(len(out)))
        if f1_val is not None:
            mlflow.log_metric("f1_macro", f1_val)
            mlflow.log_artifact(cm_csv, artifact_path="eval")

    # Guardrail on F1 (if available)
    if f1_val is not None and f1_val < F1_MIN:
        raise AirflowFailException(f"F1 guardrail failed: {f1_val:.3f} < {F1_MIN:.3f}")

def drift_check():
    month = _month_from_context()
    ref_month = _prev_month(month)
    cur_path = _feat_path(month)
    ref_path = _feat_path(ref_month)
    if not os.path.exists(cur_path):
        raise AirflowFailException(f"Missing current features: {cur_path}")
    if not os.path.exists(ref_path):
        # If no previous month, skip but succeed for first run
        print(f"[drift] reference month {ref_month} not found; skipping drift for {month}.")
        return

    cur = pd.read_csv(cur_path)
    ref = pd.read_csv(ref_path)

    rows = []
    for col in NUMERIC_COLS:
        if col not in cur.columns or col not in ref.columns:
            continue
        psi = _psi(ref[col].to_numpy(dtype=float), cur[col].to_numpy(dtype=float))
        rows.append({"feature": col, "psi": psi, "flag": "drift" if psi > PSI_MAX else "ok"})

    drift_df = pd.DataFrame(rows)
    out_path = _drift_path(month)
    drift_df.to_csv(out_path, index=False)
    print(f"[drift] saved PSI -> {out_path}\n{drift_df}")

    # Log to MLflow
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://172.17.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"drift-{ref_month}-vs-{month}"):
        mlflow.log_param("month", month)
        mlflow.log_param("ref_month", ref_month)
        for r in rows:
            if np.isfinite(r["psi"]):
                mlflow.log_metric(f"psi_{r['feature']}", float(r["psi"]))
        mlflow.log_artifact(out_path, artifact_path="drift")

    # Guardrail on PSI
    bad = [r for r in rows if np.isfinite(r["psi"]) and r["psi"] > PSI_MAX]
    if bad:
        details = ", ".join(f"{r['feature']}={r['psi']:.3f}" for r in bad)
        raise AirflowFailException(f"PSI guardrail failed (> {PSI_MAX}): {details}")

with DAG(
    dag_id="batch_score_eval_and_drift",
    start_date=datetime(2019, 1, 1),
    schedule="@monthly",     # runs on the 1st for the previous month’s data window
    catchup=False,           # turn on later if you want historical backfill
    tags=["demo","batch","score","drift"],
) as dag:

    score = PythonOperator(task_id="score_and_eval", python_callable=score_and_eval)
    drift = PythonOperator(task_id="drift_check",    python_callable=drift_check)
    done  = EmptyOperator(task_id="done")

    score >> drift >> done
