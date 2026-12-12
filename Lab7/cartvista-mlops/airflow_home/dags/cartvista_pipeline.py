"""CartVista weekly pipeline: data -> train x2 -> gate -> promote -> score."""
from datetime import datetime, timedelta, timezone
import subprocess, json, pathlib, shlex, sys
from airflow.decorators import dag, task
from airflow.sdk import Param, get_current_context

PROJECT = pathlib.Path(__file__).resolve().parents[2]   # cartvista-mlops
AUC_GATE = 0.72          # a model below this bar must NOT become champion

def run(cmd):
    r = subprocess.run(cmd, cwd=PROJECT, shell=True,
                       capture_output=True, text=True)
    print(r.stdout, r.stderr)
    r.check_returncode()
    return r.stdout

"""CartVista weekly retrain pipeline: data -> train x2 -> gate -> promote."""
from datetime import datetime
import subprocess, json, pathlib
from airflow.decorators import dag, task
 
PROJECT = pathlib.Path(__file__).resolve().parents[2]   # cartvista-mlops
AUC_GATE = 0.72          # a model below this bar must NOT become champion
 
def run(cmd):
    r = subprocess.run(cmd, cwd=PROJECT, shell=True,
                       capture_output=True, text=True)
    print(r.stdout, r.stderr)
    r.check_returncode()
    return r.stdout
 
def log_gate_failure(context):
    timestamp = datetime.now(timezone.utc).isoformat()
    with (PROJECT / "gate_failures.log").open("a", encoding="utf-8") as log:
        log.write(f"{timestamp} run_id={context['run_id']} {context['exception']}\n")


@dag(schedule="0 2 * * 1", start_date=datetime(2026, 1, 1), catchup=False,
     params={"auc_gate": Param(AUC_GATE, type="number", minimum=0,
                              description="Minimum AUC; a value above 1 forces failure.")},
     tags=["cartvista"])
def cartvista_weekly_retrain():
 
    @task
    def refresh_data():
        run("python generate_data.py")
 
    @task(retries=2, retry_delay=timedelta(seconds=30))
    def train_logreg():
        run("python train_tracked.py --model logreg --C 1.0")
 
    @task(retries=2, retry_delay=timedelta(seconds=30))
    def train_rf():
        run("python train_tracked.py --model rf --n-estimators 200 --max-depth 8")
 
    @task(on_failure_callback=log_gate_failure)
    def validate_best() -> float:
        import mlflow
        from mlflow import MlflowClient
        mlflow.set_tracking_uri(f"sqlite:///{PROJECT}/mlflow.db")
        client = MlflowClient()
        exp = client.get_experiment_by_name("cartvista-churn")
        best = client.search_runs([exp.experiment_id],
                order_by=["metrics.test_auc DESC"], max_results=1)[0]
        auc = best.data.metrics["test_auc"]
        auc_gate = get_current_context()["params"]["auc_gate"]
        print(f"Best AUC this cycle: {auc:.4f} (gate: {auc_gate})")
        if auc < auc_gate:
            raise ValueError(f"Quality gate FAILED: AUC={auc:.4f} < gate={auc_gate}")
        return auc
    
    @task
    def promote():
        run("python register_model.py")

    @task
    def score_weekly():
        run(shlex.join([sys.executable, "export_champion.py"]))
        run(shlex.join([
            "docker", "run", "--rm",
            "-v", f"{PROJECT}:/data",
            "-v", f"{PROJECT / 'model_export'}:/app/model_export:ro",
            "cartvista-scorer:v1",
            "/data/churn_data.csv", "/data/scored.csv",
        ]))
        return str(PROJECT / "scored.csv")

    d = refresh_data()
    gate = validate_best()
    d >> [train_logreg(), train_rf()] >> gate >> promote() >> score_weekly()

cartvista_weekly_retrain()



