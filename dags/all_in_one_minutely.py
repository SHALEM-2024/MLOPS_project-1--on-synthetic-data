# dags/all_in_one_minutely.py
# Full minutely pipeline with S3-aware IO and WhatsApp alerts.
# Pipeline: make_dataset -> validate_and_log -> make_features -> train_model
#           -> promote_or_keep -> score_and_eval -> drift_check
#
# Beginner notes:
# - DATA_BASE_URI: where your data lives. Set to s3://<bucket>/nyc-demo to use S3; or /data for local disk.
# - IAM Role on the EC2 instance is preferred (no hard-coded keys). With s3fs installed, pandas can read/write s3:// paths.
# - MLflow artifacts go to S3 by starting the mlflow server with:
#     --default-artifact-root s3://<bucket>/mlflow-artifacts

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator, get_current_context
from airflow.exceptions import AirflowFailException
from airflow.models import Variable
from datetime import datetime, timedelta
import pendulum  # timezone handling

import tempfile, os

import os, csv, random, glob, tempfile, shutil
import numpy as np
import pandas as pd
import fsspec        # NEW: filesystem abstraction (S3 support)
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import requests      # Twilio API

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from airflow.exceptions import AirflowFailException
import os

import os
from statsd import StatsClient

_STATS = None
def metrics():
    """
    Lazy-create a StatsD client.
    We use dots in names so the mapping.yml can extract labels (e.g., mlops.psi.trip_distance).
    """
    global _STATs, _STATS
    if _STATS is None:
        host = os.environ.get("STATSD_HOST", "statsd-exporter")
        port = int(os.environ.get("STATSD_PORT", "9125"))
        # prefix=None, we’ll send full names like "mlops.f1_macro"
        _STATS = StatsClient(host=host, port=port, prefix=None)
    return _STATS


# ---- Experiment / thresholds ----
EXPERIMENT  = Variable.get("EXPERIMENT",      default_var="nyc-batch-serve-s3")
MODEL_NAME  = Variable.get("MODEL_NAME",      default_var="taxi_duration_prediction")        # must match your MLflow registry name
F1_MIN      = float(Variable.get("F1_MIN",    default_var="0.10"))   # set higher later; low for shakeout
PSI_MAX     = float(Variable.get("PSI_MAX",   default_var="0.25"))
NUMERIC_COLS = ["trip_distance", "passenger_count", "pickup_hour", "pickup_dow"]
ART_BASE = os.environ.get("MLFLOW_ARTIFACT_BASE_S3", "").rstrip("/")

# ---- DATA BASE (local or S3) ----
# Set in docker-compose for Airflow services, e.g.:
#   DATA_BASE_URI=s3://my-bucket/nyc-demo
# or keep default /data for local volumes.
def _normalize_base(uri: str) -> str:
    # If someone sets "bucket/prefix" instead of "s3://bucket/prefix",
    # fix it automatically.
    if uri and "://" not in uri and not uri.startswith("/"):
        return "s3://" + uri
    return uri

DATA_BASE = _normalize_base(Variable.get("DATA_BASE_URI", default_var=os.environ.get("DATA_BASE_URI", "/data")))


def _with_s3_scheme(p: str) -> str:
    """If this looks like an S3 key (bucket/...); add s3:// prefix."""
    if isinstance(p, str) and p and "://" not in p and not p.startswith("/"):
        return "s3://" + p
    return p

def _ujoin(*parts) -> str:
    """Join URL-like or local paths safely. Keeps scheme if first part has one."""
    parts = [p for p in parts if p is not None and str(p) != ""]
    if not parts:
        return ""
    first = str(parts[0])
    rest = [str(p).strip("/") for p in parts[1:]]
    if "://" in first:
        scheme, path0 = first.split("://", 1)
        path0 = path0.strip("/")
        return f"{scheme}://{'/'.join([path0] + rest)}" if path0 or rest else f"{scheme}://"
    # local path
    if first.startswith("/"):
        return "/" + "/".join([first.strip("/")] + rest)
    return "/".join([first.strip("/")] + rest)

RAW_DIR     = _ujoin(DATA_BASE, "raw")
BRONZE_OK   = _ujoin(DATA_BASE, "bronze", "ok")
BRONZE_BAD  = _ujoin(DATA_BASE, "bronze", "bad")
SILVER_DIR  = _ujoin(DATA_BASE, "silver")
GOLD_DIR    = _ujoin(DATA_BASE, "gold")

# ---- S3 helpers ----
def _is_s3(path: str) -> bool:
    return isinstance(path, str) and path.startswith("s3://")

def _exists(path: str) -> bool:
    if _is_s3(path):
        fs = fsspec.filesystem("s3")
        return fs.exists(path)
    return os.path.exists(path)

def _ensure_dir(path: str):
    if not _is_s3(path):
        os.makedirs(path, exist_ok=True)

def _glob_features_before(before_key: str):
    pattern = _ujoin(SILVER_DIR, "features_*.csv")
    if _is_s3(pattern):
        fs = fsspec.filesystem("s3")
        paths = sorted(fs.glob(pattern))          # may be like 'bucket/prefix/file.csv'
        return [_with_s3_scheme(p) for p in paths]
    return sorted(glob.glob(pattern))


def _path(dir_, prefix, ext="csv", key=None):
    if key is None:
        key = _run_key()
    if _is_s3(dir_):
        # On S3 just build the key (no local mkdirs)
        return _ujoin(dir_, f"{prefix}_{key}.{ext}")
    _ensure_dir(dir_)
    return os.path.join(dir_, f"{prefix}_{key}.{ext}")

# ---- MLflow & time helpers ----
def _mlflow_uri() -> str:
    # MLflow server should be started with default-artifact-root in S3.
    return Variable.get( "MLFLOW_TRACKING_URI", default_var=os.environ.get("MLFLOW_TRACKING_URI", "http://172.17.0.1:5000"),)

# Replace your _resolve_model_uri_from_registry with this:

# near the top
import os, fsspec
from mlflow.tracking import MlflowClient
from airflow.exceptions import AirflowFailException

ART_BASE = os.environ.get("MLFLOW_ARTIFACT_BASE_S3", "").rstrip("/")

def _candidate_s3_uri_for_version(client: MlflowClient, v) -> str | None:
    """
    Build a direct s3://.../artifacts/model path for a given model version.
    Returns None if we can't map it to S3.
    """
    run = client.get_run(v.run_id)
    art = (run.info.artifact_uri or "").rstrip("/")
    src = (v.source or "").rstrip("/")

    def rewrite(uri: str) -> str | None:
        if not uri:
            return None
        # If the URI is already S3, make sure it ends with /model
        if uri.startswith("s3://"):
            return uri if uri.endswith("/model") else f"{uri}/model"
        # If it's MLflow's proxy scheme, rewrite to your real S3 root
        if uri.startswith("mlflow-artifacts:/"):
            if not ART_BASE:
                return None
            suffix = uri.split("mlflow-artifacts:/", 1)[1].lstrip("/")
            return f"{ART_BASE}/{suffix}" if uri.endswith("/model") else f"{ART_BASE}/{suffix}/model"
        return None  # file:/ or http(s):/ etc.

    # Prefer the run's artifact root, then the version's source
    return rewrite(art) or rewrite(src)

def _resolve_model_uri_from_registry(model_name: str) -> str:
    """
    Prefer a Production version with S3 artifacts that exist (has MLmodel file).
    Else prefer latest version with S3 artifacts that exist.
    Else fall back to server proxy (models:/...).
    """
    c = MlflowClient()
    versions = sorted(c.search_model_versions(f"name='{model_name}'"), key=lambda mv: int(mv.version))
    if not versions:
        raise AirflowFailException(f"No versions found for '{model_name}'")

    fs = fsspec.filesystem("s3")

    def s3_has_model(uri: str) -> bool:
        # MLflow model directories always contain an "MLmodel" file
        try:
            return fs.exists(uri.rstrip("/") + "/MLmodel")
        except Exception:
            return False

    # 1) Production first (if any), but only if S3 path really exists
    for v in versions:
        if v.current_stage == "Production":
            uri = _candidate_s3_uri_for_version(c, v)
            if uri and s3_has_model(uri):
                print(f"[resolve] using Production v{v.version} @ {uri}")
                return uri

    # 2) Otherwise pick the newest version that actually exists on S3
    for v in reversed(versions):
        uri = _candidate_s3_uri_for_version(c, v)
        if uri and s3_has_model(uri):
            print(f"[resolve] using latest S3-backed v{v.version} @ {uri}")
            return uri

    # 3) Last resort: let MLflow server proxy (works if the server can serve artifacts)
    prods = [v for v in versions if v.current_stage == "Production"]
    if prods:
        print("[resolve] no S3-backed model found; falling back to models:/Production")
        return f"models:/{model_name}/Production"
    print("[resolve] no S3-backed model found; falling back to models:/<latest>")
    return f"models:/{model_name}/{versions[-1].version}"


def _ctx():
    return get_current_context()

TZ_NAME   = Variable.get("PIPELINE_TZ", default_var=os.environ.get("PIPELINE_TZ", "Asia/Kolkata"))
TZ = pendulum.timezone(TZ_NAME)

def _logical_local():
    """
    Use the scheduled time in our timezone for naming (stable & human-friendly).
    Prefer data_interval_start, fall back to logical_date/execution_date.
    """
    ctx = _ctx()
    dt = (
        ctx.get("data_interval_start")
        or ctx.get("logical_date")
        or ctx.get("execution_date")
        or getattr(ctx.get("ti"), "logical_date", None)
    )
    if dt is None:
        ds = ctx.get("ds")
        if ds:
            dt = pendulum.parse(ds)
        else:
            raise KeyError("No logical date found in task context")
    try:
        return dt.in_timezone(TZ)
    except AttributeError:
        return pendulum.instance(dt, tz="UTC").in_timezone(TZ)

def _run_key() -> str:
    """Per-run key like 'YYYYMMDD_HHMM' in target timezone (e.g., IST)."""
    return _logical_local().strftime("%Y%m%d_%H%M")

def _month_key() -> str:
    return _logical_local().strftime("%Y-%m")

def _latest_previous_features(before_key: str):
    files = _glob_features_before(before_key)
    if not files:
        return None
    def key_from_path(p):
        # works for local paths, s3://bucket/..., and bare bucket/...
        name = str(p).split("/")[-1]
        return name[9:9+13]  # 'features_' + 'YYYYMMDD_HHMM'
    cand = [f for f in files if key_from_path(f) < before_key]
    return cand[-1] if cand else None


# ---- WhatsApp alerting (Twilio) ----
# Env vars:
#   TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_WHATSAPP_FROM (e.g. +14155238886), WHATSAPP_TO (e.g. +91XXXXXXXXXX)
def _twilio_whatsapp_send(body: str) -> bool:
    sid     = Variable.get("TWILIO_ACCOUNT_SID",  default_var=os.environ.get("TWILIO_ACCOUNT_SID"))
    token   = Variable.get("TWILIO_AUTH_TOKEN",   default_var=os.environ.get("TWILIO_AUTH_TOKEN"))
    from_num= Variable.get("TWILIO_WHATSAPP_FROM",default_var=os.environ.get("TWILIO_WHATSAPP_FROM"))
    to_num  = Variable.get("WHATSAPP_TO",         default_var=os.environ.get("WHATSAPP_TO"))


    if not all([sid, token, from_num, to_num]):
        print("[alert] Twilio env vars missing; skipping WhatsApp alert.")
        return False
    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
    data = {
        "From": f"whatsapp:{from_num}",
        "To":   f"whatsapp:{to_num}",
        "Body": body[:1590],
    }
    try:
        r = requests.post(url, data=data, auth=(sid, token), timeout=15)
        if r.status_code >= 400:
            print(f"[alert] Twilio error {r.status_code}: {r.text}")
            return False
        print("[alert] WhatsApp message sent.")
        return True
    except Exception as e:
        print(f"[alert] Twilio send failed: {e}")
        return False

def _alert(body: str) -> None:
    try:
        _twilio_whatsapp_send(body)
    except Exception as e:
        print(f"[alert] send failed: {e}")

def _fmt_ctx_line(ctx) -> str:
    dag_id  = ctx.get("dag").dag_id if ctx.get("dag") else "unknown-dag"
    ti      = ctx.get("ti")
    task_id = ti.task_id if ti else "unknown-task"
    run_id  = ctx.get("run_id") or (ctx.get("dag_run").run_id if ctx.get("dag_run") else "")
    key     = ""
    try:
        key = _run_key()
    except Exception:
        pass
    log_url = getattr(ti, "log_url", "")
    return f"DAG: {dag_id}\nTask: {task_id}\nRun: {run_id}\nKey: {key}\nLog: {log_url}"

def notify_failure(context):
    """on_failure_callback: concise WhatsApp message with exception + log URL."""
    err = context.get("exception")
    err_txt = f"{type(err).__name__}: {err}" if err is not None else "No exception payload from executor. See log."
    msg = "❌ Airflow failure\n" + _fmt_ctx_line(context) + f"\n\nError: {err_txt}"
    _alert(msg)

# ---- Tasks ----
def make_dataset(n: int = 200):
    key = _run_key()
    month = _month_key()
    rng = random.Random(hash(key) & 0xFFFFFFFF)  # deterministic per-minute
    rows = []
    for _ in range(n):
        day = rng.randint(1, 28)
        hour = rng.randint(0, 23)
        minute = rng.randint(0, 59)
        pickup = datetime.fromisoformat(f"{month}-{day:02d}T{hour:02d}:{minute:02d}:00")
        dur = rng.randint(3, 60)
        dropoff = pickup + timedelta(minutes=dur)
        trip_distance = round(rng.uniform(0.5, 15.0), 2)
        passenger_count = rng.randint(1, 4)
        pu = rng.randint(1, 50)
        do = rng.randint(1, 50)
        rows.append([pickup.isoformat(), dropoff.isoformat(), trip_distance, passenger_count, pu, do])
    path = _path(RAW_DIR, "green", key=key)
    # pandas writes/reads s3:// automatically when s3fs is installed,
    # but for a single CSV writer we’ll keep csv module (also fine for s3 via fsspec open):
    if _is_s3(path):
        with fsspec.open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "lpep_pickup_datetime","lpep_dropoff_datetime",
                "trip_distance","passenger_count","PULocationID","DOLocationID"
            ])
            w.writerows(rows)
    else:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "lpep_pickup_datetime","lpep_dropoff_datetime",
                "trip_distance","passenger_count","PULocationID","DOLocationID"
            ])
            w.writerows(rows)
    print(f"[make_dataset] {len(rows)} rows -> {path}")
    return {"raw_path": path, "key": key, "month": month}

def validate_and_log():
    ctx = _ctx()
    key = ctx["ti"].xcom_pull(task_ids="make_dataset")["key"]
    raw_path = _path(RAW_DIR, "green", key=key)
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
        & df["trip_distance"].between(0.0, 100.0)
    )
    ok = df[mask].copy()
    bad = df[~mask].copy()
    after = len(ok)

    ok_path  = _path(BRONZE_OK, "green_ok", key=key)
    bad_path = _path(BRONZE_BAD, "green_bad", key=key)
    ok.to_csv(ok_path, index=False)
    bad.to_csv(bad_path, index=False)
    valid_ratio = after / max(before, 1)

    metrics().gauge("mlops.valid_ratio", valid_ratio)
    metrics().gauge("mlops.rows_before", before)   # optional, add a mapping later if you want
    metrics().gauge("mlops.rows_after", after)     # optional

    print(f"[validate] before={before} after={after} valid_ratio={valid_ratio:.3f}")
    print(f"[validate] ok -> {ok_path} | bad -> {bad_path}")

    mlflow.set_tracking_uri(_mlflow_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"validate-{key}"):
        mlflow.log_param("key", key)
        mlflow.log_param("month", _month_key())
        mlflow.log_metric("rows_before", before)
        mlflow.log_metric("rows_after", after)
        mlflow.log_metric("valid_ratio", valid_ratio)

    if valid_ratio < 0.90:
        _alert(
            "❌ Validation guardrail failed\n"
            f"{_fmt_ctx_line(ctx)}\n\n"
            f"valid_ratio={valid_ratio:.3f} < 0.900"
        )
        raise AirflowFailException(f"Validation failed: valid_ratio={valid_ratio:.3f} < 0.900")
    return {"ok_path": ok_path, "key": key}

def make_features():
    ctx = _ctx()
    key = ctx["ti"].xcom_pull(task_ids="validate_and_log")["key"]
    ok_path = _path(BRONZE_OK, "green_ok", key=key)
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
    silver_path = _path(SILVER_DIR, "features", key=key)
    feat.to_csv(silver_path, index=False)
    print(f"[features] {len(feat)} rows -> {silver_path}")
    return {"features_path": silver_path, "key": key}

def train_model():
    ctx = _ctx()
    key = ctx["ti"].xcom_pull(task_ids="make_features")["key"]
    feats = _path(SILVER_DIR, "features", key=key)
    df = pd.read_csv(feats)
    df["duration_bucket"] = df["duration_bucket"].astype(str)

    y = df["duration_bucket"]
    X = df.drop(columns=["duration_bucket"])

    num_cols = ["trip_distance","passenger_count","pickup_hour","pickup_dow"]
    cat_cols = ["PULocationID","DOLocationID"]

    pre = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    clf = LogisticRegression(max_iter=1000)
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_va)
    f1 = f1_score(y_va, preds, average="macro")

    metrics().gauge("mlops.f1_macro", float(f1))

    report_txt = classification_report(y_va, preds)

    mlflow.set_tracking_uri(_mlflow_uri())
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=f"train-{key}") as run:
        run_id = run.info.run_id
        mlflow.log_param("algo", "logreg")
        mlflow.log_param("key", key)
        mlflow.log_metric("f1_macro", float(f1))

        rpt = os.path.join("/tmp", f"classification_report_{key}.txt")
        with open(rpt, "w") as f:
            f.write(report_txt)
        mlflow.log_artifact(rpt, artifact_path="eval")

        # Save model locally, then log folder (avoid "logged-models" API)
        tmp_dir = tempfile.mkdtemp(prefix="sk_model_")
        local_model_dir = os.path.join(tmp_dir, "model")
        mlflow.sklearn.save_model(pipe, path=local_model_dir)
        mlflow.log_artifacts(local_model_dir, artifact_path="model")
        shutil.rmtree(tmp_dir, ignore_errors=True)

        # Register every run during shakeout to exercise staging logic
        mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
        new_version = int(mv.version)
        print(f"[mlflow] Registered model {MODEL_NAME} v{new_version}")

    print(f"[train] f1_macro={f1:.3f}")
    return {"key": key, "run_id": run_id, "new_version": new_version, "f1": float(f1)}

def promote_or_keep(min_delta: float = 0.02):
    """
    Promote the newly-registered version to Production if it improves over current Production
    by at least `min_delta` F1. If no Production exists, promote unconditionally.
    """
    info = _ctx()["ti"].xcom_pull(task_ids="train_model") or {}
    if not info or "new_version" not in info:
        raise AirflowFailException("No newly registered version found from train_model.")

    new_version = int(info["new_version"])
    new_f1 = float(info.get("f1", float("nan")))
    c = MlflowClient()

    versions = list(c.search_model_versions(f"name='{MODEL_NAME}'"))
    prod = next((v for v in versions if v.current_stage == "Production"), None)

    if prod is None:
        c.transition_model_version_stage(
            name=MODEL_NAME, version=str(new_version),
            stage="Production", archive_existing_versions=True
        )
        print(f"[stage] No existing Production. Promoted v{new_version} → Production.")
        return {"promoted": True, "new_version": new_version, "reason": "no_production"}

    try:
        prod_run = c.get_run(prod.run_id)
        prod_f1 = float(prod_run.data.metrics.get("f1_macro", float("-inf")))
    except Exception:
        prod_f1 = float("-inf")

    improved = (not np.isnan(new_f1)) and (new_f1 >= prod_f1 + min_delta)
    if improved:
        c.transition_model_version_stage(
            name=MODEL_NAME, version=str(new_version),
            stage="Production", archive_existing_versions=True
        )
        print(f"[stage] Promoted v{new_version} (f1={new_f1:.3f}) over v{prod.version} (f1={prod_f1:.3f}).")
        return {"promoted": True, "new_version": new_version, "prev_version": int(prod.version),
                "new_f1": new_f1, "prev_f1": prod_f1}
    else:
        print(f"[stage] Kept Production v{prod.version} (f1={prod_f1:.3f}); "
              f"new v{new_version} f1={new_f1:.3f} < {prod_f1 + min_delta:.3f}.")
        return {"promoted": False, "new_version": new_version, "prev_version": int(prod.version),
                "new_f1": new_f1, "prev_f1": prod_f1}

def score_and_eval():
    key = _run_key()
    feats = _path(SILVER_DIR, "features", key=key)
    if not _exists(feats):
        raise AirflowFailException(f"Missing features for this run: {feats}")

    df = pd.read_csv(feats)
    X = df.drop(columns=["duration_bucket"], errors="ignore")

    mlflow.set_tracking_uri(_mlflow_uri())
    mlflow.set_experiment(EXPERIMENT)

    # Always load from Registry (Production preferred, else latest)
    model_uri = _resolve_model_uri_from_registry(MODEL_NAME)
    print(f"[score] loading model_uri: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    preds = model.predict(X)
    out_df = df.copy()
    out_df["pred"] = preds
    preds_path = _path(GOLD_DIR, "preds", key=key)
    out_df.to_csv(preds_path, index=False)
    print(f"[score] {len(out_df)} rows -> {preds_path} using {model_uri}")

    f1_val = None
    if "duration_bucket" in df.columns:
        y_true = df["duration_bucket"].astype(str).values
        f1_val = float(f1_score(y_true, preds, average="macro"))
        cm = confusion_matrix(y_true, preds, labels=["short","medium","long"])
        cm_df = pd.DataFrame(
            cm, index=["true_short","true_medium","true_long"],
            columns=["pred_short","pred_medium","pred_long"]
        )
        cm_csv = _path(GOLD_DIR, "confusion", key=key)
        cm_df.to_csv(cm_csv, index=True)

    with mlflow.start_run(run_name=f"score-{key}"):
        mlflow.log_param("key", key)
        mlflow.log_param("model_uri", model_uri)
        mlflow.log_metric("scored_rows", float(len(out_df)))
        if f1_val is not None:
            mlflow.log_metric("f1_macro", f1_val)
            tmp_cm = os.path.join(tempfile.gettempdir(), f"confusion_{key}.csv")
            cm_df.to_csv(tmp_cm, index=True)
            mlflow.log_artifact(tmp_cm, artifact_path="eval")

    if f1_val is not None:
        metrics().gauge("mlops.f1_macro", f1_val)

    if f1_val is not None and f1_val < F1_MIN:
        ctx = _ctx()
        _alert(
            "❌ F1 guardrail failed\n"
            f"{_fmt_ctx_line(ctx)}\n\n"
            f"F1={f1_val:.3f} < threshold={F1_MIN:.3f}"
        )
        raise AirflowFailException(f"F1 guardrail failed: {f1_val:.3f} < {F1_MIN:.3f}")

def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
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

def drift_check():
    key = _run_key()
    cur_path = _path(SILVER_DIR, "features", key=key)
    prev_path = _latest_previous_features(before_key=key)
    if prev_path is None:
        print("[drift] no previous features found; skipping drift for first run.")
        return

    # NEW: ensure both have s3:// if they’re S3 keys
    cur_path = _with_s3_scheme(cur_path)
    prev_path = _with_s3_scheme(prev_path)

    # read robustly for S3/local
    if cur_path.startswith("s3://"):
        with fsspec.open(cur_path, "rb") as f:
            cur = pd.read_csv(f)
    else:
        cur = pd.read_csv(cur_path)

    if prev_path.startswith("s3://"):
        with fsspec.open(prev_path, "rb") as f:
            ref = pd.read_csv(f)
    else:
        ref = pd.read_csv(prev_path)

    rows = []
    for col in NUMERIC_COLS:
        if col not in cur.columns or col not in ref.columns:
            continue
        psi = _psi(ref[col].to_numpy(dtype=float), cur[col].to_numpy(dtype=float))

        metrics().gauge(f"mlops.psi.{col}", float(psi) if psi is not None else 0.0)

        rows.append({"feature": col, "psi": psi, "flag": "drift" if (psi is not None and psi > PSI_MAX) else "ok"})

    drift_df = pd.DataFrame(rows)
    out_path = _path(GOLD_DIR, "drift", key=key)
    drift_df.to_csv(out_path, index=False)
    print(f"[drift] PSI -> {out_path}\n{drift_df}")

    mlflow.set_tracking_uri(_mlflow_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"drift-prev-vs-{key}"):
        mlflow.log_param("key", key)
        mlflow.log_param("ref_features", os.path.basename(prev_path) if not _is_s3(prev_path) else prev_path.split("/")[-1])
        for r in rows:
            if np.isfinite(r["psi"]):
                mlflow.log_metric(f"psi_{r['feature']}", float(r["psi"]))
        tmp_drift = os.path.join(tempfile.gettempdir(), f"drift_{key}.csv")
        drift_df.to_csv(tmp_drift, index=False)
        mlflow.log_artifact(tmp_drift, artifact_path="drift")

    bad = [r for r in rows if np.isfinite(r["psi"]) and r["psi"] > PSI_MAX]
    if bad:
        details = ", ".join(f"{r['feature']}={r['psi']:.3f}" for r in bad)
        ctx = _ctx()
        _alert(
            "❌ Drift guardrail failed\n"
            f"{_fmt_ctx_line(ctx)}\n\n"
            f"PSI>{PSI_MAX}: {details}"
        )
        raise AirflowFailException(f"PSI guardrail failed (> {PSI_MAX}): {details}")

# ---- DAG ----
# Optional: control sample size from a variable (no code edits later)
N_ROWS = int(Variable.get("N_ROWS", default_var="200"))
SCHEDULE_CRON = Variable.get("SCHEDULE_CRON", default_var="*/4 * * * *")

with DAG(
    dag_id="all_in_one_minutely",
    start_date=datetime(2019, 1, 1),
    schedule=SCHEDULE_CRON,     # every minute
    catchup=False,
    tags=["demo","batch","e2e","s3"],
) as dag:

    make = PythonOperator(
        task_id="make_dataset", 
        python_callable=make_dataset,
        op_kwargs={"n": N_ROWS}, 
        on_failure_callback=notify_failure,
    )
    validate_log = PythonOperator(
        task_id="validate_and_log",
        python_callable=validate_and_log,
        on_failure_callback=notify_failure,
    )
    features = PythonOperator(
        task_id="make_features",
        python_callable=make_features,
        on_failure_callback=notify_failure,
    )
    train = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
        on_failure_callback=notify_failure,
    )
    promote = PythonOperator(
        task_id="promote_or_keep",
        python_callable=promote_or_keep,
        on_failure_callback=notify_failure,
    )
    score = PythonOperator(
        task_id="score_and_eval",
        python_callable=score_and_eval,
        on_failure_callback=notify_failure,
    )
    drift = PythonOperator(
        task_id="drift_check",
        python_callable=drift_check,
        on_failure_callback=notify_failure,
    )
    done = EmptyOperator(task_id="done")

    make >> validate_log >> features >> train >> promote >> score >> drift >> done
