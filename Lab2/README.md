# Lab 2: Containerized Batch Scoring and Airflow MLOps Pipeline

CartVista customer-churn retraining, model registration, and batch prediction.

This lab extends the training and MLflow work from Lab 1. It packages inference
in Docker and uses Airflow to orchestrate data generation, parallel training,
quality validation, promotion, and scoring. The final deliverable is a CSV of
customer predictions, not just a model-registry entry.

> This is a local learning environment, not a production deployment. Commands
> that trigger the DAG refresh the training CSV and create MLflow runs. A
> successful pipeline can change the champion, replace its exported files, and
> overwrite the scored CSV. Do not overlap runs because these resources are shared.

## Contents

1. [Core objective](#1-core-objective)
2. [What we implemented](#2-what-we-implemented)
3. [Project structure and working directories](#3-project-structure-and-working-directories)
4. [Architecture and flow diagrams](#4-architecture-and-flow-diagrams)
5. [How each task works](#5-how-each-task-works)
6. [Prerequisites and environment](#6-prerequisites-and-environment)
7. [First-time or future-machine setup](#7-first-time-or-future-machine-setup)
8. [Everyday end-to-end rerun commands](#8-everyday-end-to-end-rerun-commands)
9. [Docker build and standalone batch scoring](#9-docker-build-and-standalone-batch-scoring)
10. [Weekly scheduling and catchup](#10-weekly-scheduling-and-catchup)
11. [Retries and idempotence](#11-retries-and-idempotence)
12. [Quality gate and failure callback](#12-quality-gate-and-failure-callback)
13. [Outputs and monitoring](#13-outputs-and-monitoring)
14. [Tests and verified results](#14-tests-and-verified-results)
15. [Troubleshooting](#15-troubleshooting)
16. [Current limitations and next improvements](#16-current-limitations-and-next-improvements)

## 1. Core objective

Build a repeatable, observable ML workflow that:

- Generates a customer-churn dataset.
- Trains Logistic Regression and Random Forest candidates in parallel.
- Records parameters, metrics, and model artifacts in MLflow.
- Performs an AUC quality check before allowing downstream promotion.
- Registers a selected model and assigns the `champion` alias.
- Re-exports the champion before batch scoring.
- Executes prediction in a lightweight Docker container.
- Saves a persistent customer-level business artifact.
- Runs manually or every Monday, with retries and failure logging.

Learning goals include understanding DAG dependencies, Docker build versus run,
host/container paths, scheduling timezones, catchup, callbacks, and safe retries.

**Important current limitation:** validation selects the highest-AUC run, but
registration selects the highest-precision run. Both search the experiment's
history, not just the current DAG run. They can select different models; the
current check does not guarantee that the promoted candidate itself passed
the AUC gate. See [section 16](#16-current-limitations-and-next-improvements).

## 2. What we implemented

| Area | Implementation | Why it is needed |
| --- | --- | --- |
| Docker build | Dockerfile placed in `Lab2` | Makes `docker build -t cartvista-scorer:v1 .` work from the correct build context. |
| Batch entrypoint | CSV input/output arguments and `churn_pred` output | Produces usable predictions while keeping invocation simple. |
| Input layout support | Default input can be found under `/data/cartvista-mlops` | Supports the original scoring command from either supported host directory. |
| Image size | Inference-only dependencies and direct skops loading | Avoids shipping MLflow's tracking/server stack in the scorer. |
| Training retries | Two retries, 30-second delay | Recovers from temporary training failures. |
| Weekly schedule | `0 2 * * 1`, UTC | Automates Monday retraining. |
| Catchup | `False` | Avoids replaying the complete historical schedule against current shared data. |
| Containerized final task | `score_weekly` after promotion | Ends the workflow with a predictions CSV. |
| Fresh champion | Export, then read-only model bind mount | Prevents use of the image's stale baked-in model. |
| Failure callback | UTC timestamp, run ID, and exception in `gate_failures.log` | Makes quality-gate failures easy to identify. |
| Per-run test gate | Validated numeric `auc_gate` parameter | Tests an impossible gate without changing the normal default. |
| Focused tests | Six standard-library unittest cases | Checks scoring order, paths, errors, gate overrides, and callback logging. |

Implementation files:

- [Dockerfile](./Dockerfile)
- [requirements-inference.txt](./requirements-inference.txt)
- [score_batch.py](./score_batch.py)
- [cartvista_pipeline.py](./cartvista-mlops/airflow_home/dags/cartvista_pipeline.py)
- [test_cartvista_pipeline.py](./test_cartvista_pipeline.py)

## 3. Project structure and working directories

Relevant paths:

```text
Exercise/
|-- .venv/                         # Existing shared Python environment
`-- Lab2/                          # Docker build context
    |-- README.md
    |-- Dockerfile
    |-- requirements-inference.txt
    |-- score_batch.py
    |-- test_cartvista_pipeline.py
    |-- scored.csv                 # Optional output from manual scoring in Lab2
    `-- cartvista-mlops/            # Training scripts' working directory
        |-- generate_data.py
        |-- train_tracked.py
        |-- register_model.py
        |-- export_champion.py
        |-- churn_data.csv
        |-- scored.csv             # Canonical output from score_weekly
        |-- gate_failures.log       # Created/appended when validation fails
        |-- mlflow.db               # MLflow tracking and model registry
        |-- mlruns/                 # Local model/artifact files
        |-- model_export/           # Exported champion artifacts
        |   |-- MLmodel
        |   |-- model.skops
        |   `-- requirements.txt
        `-- airflow_home/
            |-- airflow.cfg
            |-- airflow.db          # Airflow orchestration metadata
            |-- logs/
            `-- dags/
                `-- cartvista_pipeline.py
```

These are two different databases:

- `cartvista-mlops/mlflow.db`: experiments, runs, metrics, registered models.
- `cartvista-mlops/airflow_home/airflow.db`: DAGs, task states, run configuration.

### Directory rules

| Action | Working directory |
| --- | --- |
| Build Docker image | `Lab2` |
| Run focused tests | `Lab2` |
| Run training/registration/export scripts manually | `Lab2/cartvista-mlops` |
| Run Airflow CLI | Either directory, provided `AIRFLOW_HOME` is correct |

From `Lab2`:

```bash
source ../.venv/bin/activate
export AIRFLOW_HOME="$(pwd)/cartvista-mlops/airflow_home"
```

From `Lab2/cartvista-mlops`:

```bash
source ../../.venv/bin/activate
export AIRFLOW_HOME="$(pwd)/airflow_home"
```

Export `AIRFLOW_HOME` in **every new terminal**. Changing directory does not
set it, and exports do not automatically propagate to another terminal.
Without an override, Airflow normally uses `~/airflow`, a different database.

## 4. Architecture and flow diagrams

### 4.1 DAG execution flow

```mermaid
flowchart TD
    S["Manual trigger or Monday 02:00 UTC"] --> D["refresh_data"]
    D --> L["train_logreg"]
    D --> R["train_rf"]
    L --> V["validate_best"]
    R --> V
    V --> G{"Selected AUC meets gate?"}
    G -->|Yes| P["promote"]
    P --> E["score_weekly: export champion"]
    E --> C["score_weekly: docker run"]
    C --> O["cartvista-mlops/scored.csv"]
    G -->|No| F["Validation task fails"]
    F --> A["on_failure_callback"]
    A --> Q["gate_failures.log"]
    F --> B["Promotion and scoring blocked"]
```

Training tasks can run in parallel. Validation waits for both to succeed.
Downstream tasks use the default all-success dependency rule. Validation
failures unrelated to the AUC comparison also invoke its failure callback.

### 4.2 Docker build versus weekly execution

```mermaid
flowchart LR
    DF["Dockerfile"] --> BUILD["docker build"]
    REQ["Inference requirements"] --> BUILD
    SCRIPT["score_batch.py"] --> BUILD
    OLD["Model export available at build time"] --> BUILD
    BUILD --> IMAGE["cartvista-scorer:v1"]
    IMAGE --> RUN["docker run"]
    REG["MLflow champion alias"] --> EXPORT["Re-export champion"]
    EXPORT -->|"Read-only mount at /app/model_export"| RUN
    INPUT["Host customer CSV"] -->|"Mount at /data"| RUN
    RUN --> OUTPUT["Host scored.csv"]
```

The Dockerfile is read during **build**, not during `docker run`. Its
`ENTRYPOINT` becomes part of the image:

```dockerfile
ENTRYPOINT ["python", "score_batch.py"]
```

At execution, Docker appends the input and output arguments:

```bash
python score_batch.py /data/churn_data.csv /data/scored.csv
```

The fresh model mount hides the baked-in export for that container. It does
not modify the image itself. The output survives container removal because
its destination is bind-mounted to the host.

## 5. How each task works

| Task | Action | Result |
| --- | --- | --- |
| `refresh_data` | Executes `python generate_data.py` | Replaces the 5,000-row synthetic input CSV. |
| `train_logreg` | Trains Logistic Regression with `C=1.0` | MLflow metrics and model artifact. |
| `train_rf` | Trains Random Forest with 200 trees and depth 8 | Another MLflow candidate. |
| `validate_best` | Searches historical experiment runs by descending `test_auc` | Returns AUC or raises a gate failure. |
| `promote` | Executes registration, selecting by descending `test_precision` | Registered version and updated `champion` alias. |
| `score_weekly` | Re-exports champion, then invokes Docker | Persistent scored CSV and its host path in XCom. |

### Data and training

[generate_data.py](./cartvista-mlops/generate_data.py) uses a fixed random seed.
It simulates a snapshot; repeated generation with the same code and settings
does not represent newly arrived real customer data.

[train_tracked.py](./cartvista-mlops/train_tracked.py) uses a stratified
75%/25% training/test split with `random_state=42`. It records:

- Model kind and relevant hyperparameters.
- A data fingerprint.
- Test AUC, accuracy, F1, precision, and recall.
- The trained model artifact.

The MLflow experiment and registered model are both named `cartvista-churn`.

### Containerized scoring

The final task runs [export_champion.py](./cartvista-mlops/export_champion.py)
using `sys.executable`, the Airflow worker's Python interpreter. Its Docker
command mounts:

| Host location | Container location | Purpose |
| --- | --- | --- |
| `cartvista-mlops` | `/data` | Input CSV and persistent output CSV. |
| `cartvista-mlops/model_export` | `/app/model_export`, read-only | Freshly exported champion rather than baked-in weights. |

`shlex.join` quotes arguments safely, including this project's paths with
spaces. The shared `run` helper executes from the project directory, captures
stdout/stderr, and raises on nonzero exit status.

If export fails, Docker is not run. If Docker fails, the task fails rather than
returning a success-shaped result. On success, XCom contains the absolute
host output path, not the CSV contents.

## 6. Prerequisites and environment

This implementation has been exercised on macOS with Docker Desktop, a local
Airflow installation, and Linux ARM64 scoring containers.

| Component | Current setup |
| --- | --- |
| Host Python | 3.14.x in `Exercise/.venv` |
| Apache Airflow | 3.4.0 |
| MLflow | 3.18.0 on the host |
| Airflow mode | Local `standalone`, SimpleAuthManager |
| Executor | LocalExecutor |
| Airflow database | Local SQLite |
| Docker base | `python:3.14-slim-bookworm` |
| Scorer tag | `cartvista-scorer:v1` |
| Timezone | UTC; browser may display IST |

Install Docker Desktop and start its engine. For the setup commands below,
`uv` must also be installed. Python can be provisioned by `uv`.

Airflow 2.9.2 is not compatible with Python 3.14. This lab uses Airflow 3.4.0
and its Python 3.14 constraints. A constraints file pins dependencies; it does
not switch the active Python interpreter.

The scorer's direct dependencies are pinned separately:

```text
numpy==2.5.5
pandas==3.1.1
scikit-learn==1.9.1
scipy==1.18.1
skops==0.16.0
```

Airflow and full MLflow are not installed inside the optimized scoring image.
The host still needs them for orchestration, training, registration, and export.

## 7. First-time or future-machine setup

**Already configured on this machine? Skip installation and use
[section 8](#8-everyday-end-to-end-rerun-commands).**

### 7.1 Restore the project

Copy the lab directory and scripts. If reusing an existing MLflow registry,
also preserve its model artifacts, not just `mlflow.db`. Existing MLflow
records can contain absolute artifact paths from the original machine.

Work from `Lab2`. On the current machine:

```bash
cd "/Users/sm295@apac.comcast.com/Documents/personal/AI_Ml/AI_Experiment /MLOps Lab Traning/Exercise/Lab2"
```

On another machine, replace that path with the new location.

### 7.2 Create or activate Python

Only if `Exercise/.venv` does **not** already exist:

```bash
uv venv --python 3.14 ../.venv
```

Do not delete or recreate an existing shared environment. Activate it:

```bash
source ../.venv/bin/activate
python --version
```

### 7.3 Install dependencies for a fresh environment

```bash
uv pip install "apache-airflow==3.4.0" --constraint \
  "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.14.txt"

uv pip install "apache-airflow==3.4.0" "mlflow==3.18.0" \
  -r requirements-inference.txt

uv pip check
airflow version
```

The second command installs training/inference dependencies while keeping
Airflow pinned. It is separate from Airflow's constrained installation; the
shared host environment is not a complete transitive lockfile. Resolve any
reported dependency errors before starting services. These commands do not
install dependencies into the system Python.

### 7.4 Configure the project Airflow home

From `Lab2`:

```bash
export AIRFLOW_HOME="$(pwd)/cartvista-mlops/airflow_home"
```

The current configuration uses:

| Section | Setting | Value |
| --- | --- | --- |
| `core` | `dags_folder` | Absolute path to this project's `airflow_home/dags` |
| `core` | `default_timezone` | `utc` |
| `core` | `dag_run_conf_overrides_params` | `True` |
| `scheduler` | `create_cron_data_intervals` | `False` |

When moving the project, review the absolute DAG and SQLite paths in
[airflow.cfg](./cartvista-mlops/airflow_home/airflow.cfg). Point them at the new
location; do not accidentally reuse the old machine's paths.

For a fresh configuration, the relevant environment overrides are:

```bash
export AIRFLOW__CORE__DAGS_FOLDER="$AIRFLOW_HOME/dags"
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="sqlite:///$AIRFLOW_HOME/airflow.db"
export AIRFLOW__CORE__DEFAULT_TIMEZONE=utc
export AIRFLOW__CORE__DAG_RUN_CONF_OVERRIDES_PARAMS=True
export AIRFLOW__SCHEDULER__CREATE_CRON_DATA_INTERVALS=False
```

Apply the same overrides in service and CLI terminals when needed. Keep this
local lab on SimpleAuthManager unless deliberately configuring another manager.
Do not copy generated authentication passwords into documentation or source control.

### 7.5 Bootstrap a champion only if no usable registry/export exists

If an exported model and usable registry already exist, skip this step.
For a completely new lab:

```bash
cd cartvista-mlops

python generate_data.py &&
python train_tracked.py --model logreg --C 1.0 &&
python train_tracked.py --model rf --n-estimators 200 --max-depth 8
```

Review the logged metrics. Then, for this lab bootstrap:

```bash
python register_model.py &&
python export_champion.py
```

These direct commands do not execute the DAG's quality gate; this bootstrap
is not a production promotion procedure. It prepares the artifact needed for
the first image build. Return to `Lab2`:

```bash
cd ..
```

### 7.6 Build the image

From `Lab2`, with Docker Desktop running:

```bash
docker info
docker build -t cartvista-scorer:v1 .
docker images cartvista-scorer
```

The build requires the model-export folder because it copies an initial
model into the image. See
[section 9](#9-docker-build-and-standalone-batch-scoring) for the size check.

### 7.7 Start Airflow

In the activated environment with the correct `AIRFLOW_HOME`:

```bash
airflow standalone
```

Keep that terminal open. Standalone initializes/migrates the metadata database
as needed and starts the API server, scheduler, DAG processor, and triggerer.
Do not start a duplicate instance if one is already running.

Open [http://localhost:8080](http://localhost:8080). Sign in using the local
credentials reported by standalone. Keep passwords private.

In a second terminal, repeat activation and the same environment exports:

```bash
source ../.venv/bin/activate
export AIRFLOW_HOME="$(pwd)/cartvista-mlops/airflow_home"

airflow config get-value core dags_folder
airflow dags list-import-errors
airflow dags list | grep cartvista_weekly_retrain
```

This block assumes the second terminal starts in `Lab2`. Resolve import
errors and wait for the DAG to appear before triggering. A database migration
alone does not discover DAGs; the DAG processor must parse and register them.

## 8. Everyday end-to-end rerun commands

This is the normal runbook after setup. It creates a new run without deleting
previous Airflow or MLflow history.

### Terminal 1: start Airflow only if stopped

Open Docker Desktop. If standalone is already running, leave it running and
skip this block.

```bash
cd "/Users/sm295@apac.comcast.com/Documents/personal/AI_Ml/AI_Experiment /MLOps Lab Traning/Exercise/Lab2"

source ../.venv/bin/activate
export AIRFLOW_HOME="$(pwd)/cartvista-mlops/airflow_home"

airflow standalone
```

### Terminal 2: trigger the complete normal flow

```bash
cd "/Users/sm295@apac.comcast.com/Documents/personal/AI_Ml/AI_Experiment /MLOps Lab Traning/Exercise/Lab2"

source ../.venv/bin/activate
export AIRFLOW_HOME="$(pwd)/cartvista-mlops/airflow_home"

docker info
docker image inspect cartvista-scorer:v1 --format '{{.Id}}'

airflow dags list-import-errors
airflow dags list | grep cartvista_weekly_retrain
```

Continue only if Docker/image checks succeed, the DAG is listed, and it has no
import errors:

```bash
airflow dags unpause cartvista_weekly_retrain &&
airflow dags trigger cartvista_weekly_retrain
```

**Do not pass `auc_gate=1.01` for a normal run.** That value deliberately fails
validation. Omitting the override uses the normal `0.72` default.

Monitor the newest run in the
[DAG UI](http://localhost:8080/dags/cartvista_weekly_retrain). Wait until
`score_weekly` succeeds before reading results:

```bash
ls -lh cartvista-mlops/scored.csv
head -n 6 cartvista-mlops/scored.csv

python -c 'import pandas as pd; df = pd.read_csv("cartvista-mlops/scored.csv"); print("Customers:", len(df)); print("Predicted churners:", int(df["churn_pred"].sum()))'
```

If validation fails, downstream promotion/scoring are blocked. A scored file
from an older successful run can still exist; its existence alone is not proof
that the new run succeeded.

### What must be rebuilt or restarted?

| Change | Required action |
| --- | --- |
| New compatible champion weights | No image rebuild; the scoring task re-exports and mounts the fresh model. |
| Scoring code, inference requirements, or Dockerfile | Rebuild `cartvista-scorer:v1` from `Lab2`. |
| DAG source | Let the DAG processor reparse it; verify the UI shows the update before triggering. |
| Python packages, environment variables, or service configuration | Restart Airflow from the correctly activated/configured terminal. |
| Machine restart | Start Docker Desktop and Airflow, configure a new terminal, and trigger as above. |

Rebuild command:

```bash
docker build -t cartvista-scorer:v1 .
```

To stop local Airflow, press `Ctrl+C` in its standalone terminal. Its database,
artifacts, and Docker images remain on disk. Keep the computer awake, Docker
running, and Airflow services running for scheduled execution.

## 9. Docker build and standalone batch scoring

### 9.1 Build context

Build from `Lab2`, where [Dockerfile](./Dockerfile) lives:

```bash
docker build -t cartvista-scorer:v1 .
```

The final `.` is the build context. Docker resolves `COPY` sources relative to
that context, not relative to whichever folder a source file happens to be in.
Use `cd ..`, not `cd..`, to move from `cartvista-mlops` back to `Lab2`.

### 9.2 Original Part A execution command

From `Lab2`:

```bash
docker run --rm -v "$(pwd):/data" cartvista-scorer:v1 /data/churn_data.csv /data/scored.csv
```

This command uses the model baked into the image. If the default input is not
at `/data/churn_data.csv`, the scorer checks
`/data/cartvista-mlops/churn_data.csv` and reports when it uses that path.
Other input paths are used exactly as supplied; missing files raise an error.

| Host working directory | Input location on host | Output location on host |
| --- | --- | --- |
| `Lab2` | `cartvista-mlops/churn_data.csv` | `Lab2/scored.csv` |
| `Lab2/cartvista-mlops` | `churn_data.csv` | `Lab2/cartvista-mlops/scored.csv` |

The output argument is not relocated by the input-layout fallback.

### 9.3 Manually score the latest champion

From `Lab2/cartvista-mlops`, with the project environment activated:

```bash
python export_champion.py && \
docker run --rm \
  -v "$(pwd):/data" \
  -v "$(pwd)/model_export:/app/model_export:ro" \
  cartvista-scorer:v1 /data/churn_data.csv /data/scored.csv
```

This is the equivalent of the final DAG task. The read-only model mount is
necessary to use a newly exported model without rebuilding. `--rm` removes the
finished container, not the image or bind-mounted output file.

### 9.4 Image optimization

The scorer loads `model.skops` directly with skops. Its explicit additional
trusted type is `sklearn.tree._tree.Tree`, matching the supported tree export.
It is not a generic loader for arbitrary MLflow model flavors.

The image installs [requirements-inference.txt](./requirements-inference.txt)
instead of the exported training environment's requirements. Full MLflow and
its unnecessary inference-time dependencies were removed, including PyArrow,
Matplotlib, SQLAlchemy, and the Databricks SDK. Training and tracking retain
MLflow outside Docker.

Other changes:

- Use `python:3.14-slim-bookworm`.
- Install with `--no-cache-dir --no-compile`.
- Set `PYTHONDONTWRITEBYTECODE=1`.
- Preserve the required numerical/model-loading libraries.
- Do not delete library modules or test directories to achieve the target.

Recorded Linux ARM64 measurements from the optimization exercise:

| Image | Bytes | Decimal MB |
| --- | ---: | ---: |
| Original baseline | 1,026,668,884 | 1,026.7 |
| Optimized image | 446,801,359 | 446.8 |

The measured reduction was **56.48%**, below the **450,000,000-byte** target.
Docker displayed the optimized result as approximately `447MB`.

Check the image currently installed rather than assuming these historical
measurements apply to every rebuild:

```bash
docker images cartvista-scorer
docker image inspect cartvista-scorer:v1 --format '{{.Size}}'
test "$(docker image inspect cartvista-scorer:v1 --format '{{.Size}}')" -lt 450000000
```

These are uncompressed image-size measurements, not compressed download sizes.
Platform, model size, mutable base tags, and dependency updates can change them.
The retained `baseline` tag is local comparison evidence, not required to run
the lab; retaining it means its old disk space is not automatically reclaimed.

## 10. Weekly scheduling and catchup

The DAG settings include:

```python
schedule="0 2 * * 1"
start_date=datetime(2026, 1, 1)
catchup=False
```

Cron fields:

```text
0       2       *             *       1
minute  hour    day-of-month  month   weekday
```

This means **every Monday at 02:00 UTC**, or **07:30 IST**. The naive start date
is interpreted using the configured Airflow default timezone, currently UTC.
It is the eligibility boundary, not the weekly execution time.

As checked on 2026-12-10, the next three scheduled run-after times were:

| Monday | UTC | IST |
| --- | --- | --- |
| 2026-12-14 | 02:00 | 07:30 |
| 2026-12-21 | 02:00 | 07:30 |
| 2026-12-28 | 02:00 | 07:30 |

The UI showed the first next run as `2026-12-14 07:30:00` because its display
timezone was IST; the DAG's timezone remained UTC. That UI view showed one next
run. All three were verified using Airflow's scheduling calculation:

```bash
airflow dags next-execution cartvista_weekly_retrain --num-executions 3 --field run_after
```

Run this again for future dates. The current configuration uses
`create_cron_data_intervals=False`, producing a cron-trigger timetable.
Other timetables can distinguish logical dates/data intervals from actual
run-after times.

### Why `catchup=False`?

This pipeline regenerates current shared data and may change the champion.
Replaying every missed Monday since January would repeat current-state work,
not reconstruct historical weekly datasets.

`catchup=False` prevents that full historical backlog. Depending on the
timetable and existing runs, the latest eligible missed run can still be
scheduled. It does not disable retries, manual triggers, or explicit backfills.

Use cron for predictable recurring workloads, such as weekly retraining or
nightly scoring. Use catchup when every historical interval must be processed
and inputs/outputs are interval-specific and safely repeatable.

Unpausing enables automatic scheduling; it does not keep a stopped scheduler
alive. Scheduled times make a run eligible, and resource limits can delay
actual task starts.

## 11. Retries and idempotence

Both training tasks use:

```python
@task(retries=2, retry_delay=timedelta(seconds=30))
```

This allows **three total attempts**:

```text
Initial failure -> wait at least 30 seconds -> retry 1
Retry 1 fails   -> wait at least 30 seconds -> retry 2
Retry 2 fails   -> task fails for that run
```

Only the failed training task retries. Validation waits for both training
tasks to succeed. Other tasks keep their existing retry settings.
Temporary resource/database issues may recover; incorrect code or missing
input files are not fixed by retrying.

**Idempotence** means repeating an operation has the same intended effect as
performing it once.

- Training on unchanged data with seeded settings is comparatively safe to
  repeat and does not itself promote a model.
- It is not strictly idempotent here: each attempt creates another MLflow run
  and may leave partial artifacts.
- A refund is different: if the payment succeeds but its response is lost,
  retrying can refund twice. Use a stable idempotency key and durable
  deduplication for such external actions.

Production training should use immutable input snapshots and explicit
run/attempt identity rather than relying on a shared mutable CSV.

## 12. Quality gate and failure callback

The default minimum AUC is **0.72**. The DAG exposes a numeric, nonnegative
`auc_gate` parameter; the current configuration allows run configuration to
override DAG parameters.

Normal run:

```bash
airflow dags trigger cartvista_weekly_retrain
```

### Deliberately test failure

With the correct environment/home configured and the DAG unpaused:

```bash
airflow dags trigger cartvista_weekly_retrain --conf '{"auc_gate": 1.01}'
```

An AUC cannot exceed 1, so a valid AUC result cannot pass this gate.
The override applies to that run only; later normal runs retain `0.72`.
Data refresh and both training tasks still execute.

`validate_best` is decorated with:

```python
@task(on_failure_callback=log_gate_failure)
```

On task failure, the callback appends:

- A UTC timestamp.
- The DAG run ID.
- The exception message, including failing AUC and threshold for a gate rejection.

The file is [cartvista-mlops/gate_failures.log](./cartvista-mlops/gate_failures.log).
Other validation exceptions are logged as their real error messages rather
than inventing an AUC.

From `Lab2`, after validation fails:

```bash
tail -n 5 cartvista-mlops/gate_failures.log
```

Verified example:

```text
2026-12-10T12:32:42.074942+00:00 run_id=gate_callback_test_20261210T123213Z Quality gate FAILED: AUC=0.7496 < gate=1.01
```

That real DAG run finished as intended:

| Task | State |
| --- | --- |
| `refresh_data` | `success` |
| `train_logreg` | `success` |
| `train_rf` | `success` |
| `validate_best` | `failed` |
| `promote` | `upstream_failed` |
| `score_weekly` | `upstream_failed` |

The champion and scored CSV were unchanged. The existing scored CSV therefore
remained an older successful artifact, not output from the failed run.

Test callbacks through real task execution, not by manually marking a task
failed in the UI. A callback records the failure; it does not repair it,
override the task state, or allow downstream promotion.

## 13. Outputs and monitoring

### Business artifact

The DAG's canonical output is
[cartvista-mlops/scored.csv](./cartvista-mlops/scored.csv).
It preserves input columns and row order, adding `churn_pred`.

Expected input features:

```text
tenure_months, monthly_spend, orders_per_month,
support_tickets, uses_discounts, app_sessions
```

The optional `churn` label is excluded from prediction features.
`churn_pred=1` means predicted churn; `0` means predicted non-churn.
This is a class prediction, not a churn-probability column.

The current generator creates 5,000 rows. Prediction counts can change with
the input/model; historical counts are not acceptance thresholds.

### Airflow

- [DAG overview](http://localhost:8080/dags/cartvista_weekly_retrain)
- Select the newest run, not an earlier successful one.
- Inspect task logs and require `score_weekly` success for a complete pipeline.
- Use the DAG details to inspect timezone, schedule, and catchup.
- In the scoring task's XCom, inspect the returned host output path.

### MLflow

Optional: in another activated terminal, from `Lab2/cartvista-mlops`:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Inspect the
`cartvista-churn` experiment, metrics, artifacts, and registered model alias.
Training uses the local database directly; the MLflow UI server is not required
for normal DAG execution.

### Files to preserve

Back up the MLflow database together with its referenced artifacts, plus any
needed scored CSVs, gate logs, and Airflow metadata. Stop services or use a
consistent database-backup procedure rather than copying actively written
SQLite files casually. Protect local authentication material separately.

## 14. Tests and verified results

From `Lab2` in the project environment:

```bash
python -m unittest -v test_cartvista_pipeline
```

The six tests cover:

1. Scoring is a final task dependent on successful promotion.
2. Export happens before Docker, with the fresh-model mount and correct paths.
3. Export failure prevents stale-model scoring.
4. Container failure propagates rather than returning success.
5. An impossible gate fails and its callbacks append UTC-timestamped AUC records.
6. The normal gate still accepts a passing AUC.

Unit tests mock commands/MLflow calls and use temporary callback-log locations;
they do not train models, promote a champion, or run Docker.

Recorded integration checks on 2026-12-10:

| Check | Observed result |
| --- | --- |
| Image optimization parity | All 5,000 output rows matched the original image byte-for-byte; 58 predicted churners for that model/data. |
| Container input cases | Both supported mounts worked; unlabeled CSV worked; missing input failed explicitly. |
| New scoring task | Existing champion v4 was exported; 5,000 predictions, including 18 predicted churners, matched MLflow. No new promotion was needed for that check. |
| Failure callback | Real run `gate_callback_test_20261210T123213Z` failed at AUC 0.7496 against 1.01 and wrote the log entry. |
| Downstream protection | Failure test blocked promotion/scoring and preserved the champion and scored CSV. |
| Focused suite | Six tests passed. |

These are dated observations using particular artifacts, not guarantees that
every future run produces the same predictions or image size.

## 15. Troubleshooting

| Symptom | Meaning and action |
| --- | --- |
| `zsh: command not found: cd..` | Use `cd ..` with a space. |
| `open Dockerfile: no such file or directory` | Build from `Lab2`, where the Dockerfile lives. |
| Docker `COPY` source missing | Check the build context and required export; do not build from inside `cartvista-mlops`. |
| Docker daemon unavailable | Start Docker Desktop and wait for `docker info` to succeed. |
| Scorer image unavailable | Build `cartvista-scorer:v1` before triggering the final scoring task. |
| `/data/churn_data.csv` missing | Inspect the host mount. Default-input layout fallback covers the documented Lab2/project layouts, not arbitrary paths. |
| Output in an unexpected folder | Check which host directory was mounted as `/data`; root manual scoring and DAG scoring have different output locations. |
| New champion exported, predictions still use old weights | Use the read-only `/app/model_export` mount, or rebuild the image. Export alone does not update an image. |
| Airflow 2.9.2 installation rejected on Python 3.14 | Use this lab's Airflow 3.4.0 setup, or deliberately use Python 3.11 for an Airflow 2 lab. Do not mix constraints versions. |
| `DagNotFound` | Check `AIRFLOW_HOME`, effective DAG folder, import errors, and the running DAG processor. |
| DAG exists but tasks do not progress | Check pause state, scheduler/worker health, task logs, and upstream states. |
| `Quality gate FAILED` with gate `1.01` | Expected for the deliberate test. Trigger a new normal run without that override. |
| `FileType is deprecated` | Airflow CLI/Python deprecation warning, not this DAG's failure cause. |
| Missing `graphviz` warning | Optional graph rendering support is unavailable; it does not block this pipeline's task execution. |
| `airflow.decorators` deprecated | Existing imports still work in this setup; a future cleanup can migrate to `airflow.sdk`. |
| Old `[webserver] base_url` warning | Airflow 3 uses `[api] base_url`; update the old setting if it exists. |
| Missing FAB provider warning | Review authentication configuration. This local setup uses SimpleAuthManager; FAB is not required merely to trigger this DAG. |
| Export artifact not found after moving machines | The registry may reference an old absolute artifact location. Restore/migrate artifacts as well as the database. |
| Gate log missing | Confirm validation actually executed and failed; inspect callback/task logs and project-directory write permissions. |
| CSV exists after a failed run | It can be left from a prior success. Check the newest task state rather than treating file existence as success. |

Diagnostic commands from `Lab2`, after environment activation:

```bash
export AIRFLOW_HOME="$(pwd)/cartvista-mlops/airflow_home"
airflow config get-value core dags_folder
airflow config get-value core default_timezone
airflow dags list-import-errors
airflow dags list | grep cartvista_weekly_retrain
docker info
docker image inspect cartvista-scorer:v1 --format '{{.Size}}'
```

Do not delete databases or reset the environment as a first troubleshooting
step. Most setup failures in this lab were directory, environment, discovery,
or version mismatches.

## 16. Current limitations and next improvements

The following are current behavior or future improvements, not features already
implemented:

1. **Candidate consistency:** validation ranks by AUC, while registration ranks
   by precision. Pass the exact validated candidate's run/model ID downstream
   and promote that candidate to enforce a genuine per-model quality guarantee.
2. **Current-cycle isolation:** both searches span experiment history. Associate
   training runs with the Airflow run and filter validation/registration to the
   intended candidate set.
3. **Concurrency:** the DAG does not currently enforce one active run. It shares
   its CSV, registry alias, export directory, and scored output. Avoid overlapping
   runs; production should isolate artifacts by run and control concurrency.
4. **Artifact retention:** scored output is overwritten and the CSV does not
   record model version/run provenance. Version outputs and add a manifest for
   auditing; the failure log also needs a retention/rotation policy.
5. **Export safety:** the current exporter replaces the shared export directory.
   A production exporter should stage and validate an export before publishing
   it atomically.
6. **Synthetic data:** fixed-seed generation is a teaching stand-in for ingestion.
   Real pipelines need validated snapshots, stable customer IDs, and monitoring.
7. **Reproducibility:** direct inference dependencies are pinned, but all
   transitive dependencies and the base image digest are not locked. Maintain
   locks, scan dependencies, and recheck image size/behavior after updates.
8. **Model compatibility:** direct skops loading supports the current artifact
   format and trusted types, not arbitrary MLflow flavors. Review trusted types
   deliberately; do not automatically trust everything in an unknown model.
9. **Local deployment:** standalone, SimpleAuthManager, SQLite, host-local files,
   and Docker Desktop are lab choices. Distributed workers need shared artifact
   storage, appropriate databases, operational authentication, and carefully
   controlled Docker access.
10. **Source cleanup:** the DAG currently contains duplicate bootstrap imports,
    constants, and `run` definitions. Later definitions win; consolidate them
    before extending configuration so changes are not made to an overridden copy.

The completed lab demonstrates the operational loop:

**prepare data -> train -> check quality -> register/promote -> export ->
containerized inference -> business artifact**, with scheduling, retries, and
observable failure handling.
