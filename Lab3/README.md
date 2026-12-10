# Lab 3: Churn Prediction API, Docker Serving, and Graceful Degradation

A step-by-step explanation of the CartVista online inference implementation:
what each component does, why it is needed, how the components connect, and
how to run and troubleshoot the complete workflow.

The application predicts customer churn from six customer features. It serves
JSON over HTTP, reports the loaded model version, supports batch requests, and
continues running in a clearly degraded state when expected model-loading
failures occur.

> **Scope:** this is a local learning project, not a production-ready public
> API. Training, registration, and serving are separate operations. Nothing in
> Lab 3 automatically schedules training or follows registry promotions.

## Contents

1. [Objectives and connection to earlier labs](#1-objectives-and-connection-to-earlier-labs)
2. [Key terms in plain language](#2-key-terms-in-plain-language)
3. [Files, folders, and dependencies](#3-files-folders-and-dependencies)
4. [Architecture and flow diagrams](#4-architecture-and-flow-diagrams)
5. [Environment and working-directory rules](#5-environment-and-working-directory-rules)
6. [Prepare data and a champion model](#6-prepare-data-and-a-champion-model)
7. [Understand the API contract](#7-understand-the-api-contract)
8. [Understand the serving code](#8-understand-the-serving-code)
9. [Run and verify the local API](#9-run-and-verify-the-local-api)
10. [Understand champion promotion and restart behavior](#10-understand-champion-promotion-and-restart-behavior)
11. [Compare single and batch prediction costs](#11-compare-single-and-batch-prediction-costs)
12. [Build and run the Docker API](#12-build-and-run-the-docker-api)
13. [Test graceful degradation safely](#13-test-graceful-degradation-safely)
14. [Tests and verified results](#14-tests-and-verified-results)
15. [Daily use and future change runbook](#15-daily-use-and-future-change-runbook)
16. [Troubleshooting](#16-troubleshooting)
17. [Current limitations and production considerations](#17-current-limitations-and-production-considerations)
18. [Completion checklist](#18-completion-checklist)

## 1. Objectives and connection to earlier labs

### What problem are we solving?

A trained model is useful only when another application can use it. A customer
retention application needs to send customer attributes and receive a usable
prediction without running a training script.

Lab 3 places an HTTP API in front of an already-trained classifier.

| Lab | Main responsibility | Main output |
| --- | --- | --- |
| Lab 1 | Train candidates, log experiments, register a model | Tracked runs, metrics, model versions, champion alias |
| Lab 2 | Orchestrate retraining and containerized offline scoring | Scheduled pipeline and a scored CSV |
| Lab 3 | Serve an existing model to applications over HTTP | Prediction JSON, model identity, health, deployable API image |

Lab 3 adds or demonstrates:

- A typed customer request contract with Pydantic.
- Single-customer predictions with churn probability and handler timing.
- Batch predictions for multiple customers in one HTTP call.
- Model-version and training-run visibility.
- The difference between registry promotion and a running model in memory.
- A measured single-versus-batch comparison.
- A self-contained Docker serving image with an exported model.
- Logged degraded startup and HTTP 503 when no model is available.
- Focused automated tests and a safe missing-registry experiment.

**What it does not do:** train on every request, run an Airflow DAG, write
prediction requests to a CSV, automatically reload a promoted champion, or
automatically retry failed startup loading.

## 2. Key terms in plain language

| Term | Meaning in this project | Why it matters |
| --- | --- | --- |
| Inference | Applying an already-trained model to new feature values | This is what the API does |
| FastAPI | Framework defining routes and HTTP behavior | Connects incoming requests to Python functions |
| Uvicorn | ASGI server that runs the FastAPI application | Opens the listening port and manages application startup |
| Pydantic | Library validating request data | Rejects invalid feature values before inference |
| Endpoint | HTTP method plus path, such as `POST /predict` | Defines how clients call the service |
| MLflow run | One tracked training execution | Connects a model to parameters and metrics |
| Registered version | A numbered model-registry entry | Identifies a specific registered model |
| Champion alias | A movable name pointing at a registered version | Allows promotion without hardcoding a version in local serving code |
| Artifact | A saved model or supporting file | The actual estimator must be available, not only its registry record |
| Export | A local copy of one selected version and its metadata | Makes Docker packaging independent of host registry access |
| Docker image | Packaged runtime, dependencies, code, and model | Can be used to create containers |
| Docker container | A running instance of an image | Runs the API process |
| HTTP 422 | The request does not meet the API's validation rules | Usually a client-input problem |
| HTTP 503 | The service cannot currently provide predictions | The process is alive, but its model is unavailable |
| Graceful degradation | Staying reachable while clearly refusing unavailable work | Supports monitoring without returning fake predictions |

A model **version** and a training **run ID** are not the same thing. Registering
the same training run twice can create two versions with identical predictions.

## 3. Files, folders, and dependencies

### 3.1 Relevant structure

```text
Exercise/
|-- .venv/                              Shared host Python environment
`-- Lab3/
    |-- README.md                       This complete Lab 3 guide
    |-- Dockerfile                      Inherited batch scorer, NOT the API image
    |-- score_batch.py                   Inherited Lab 2 batch-scoring example
    `-- cartvista-mlops/                 Working directory for Lab 3 commands
        |-- README.md                   Focused service reference and evidence
        |-- serve_churn.py              FastAPI application
        |-- load_test.py                Single-versus-batch benchmark
        |-- test_serve_churn.py          Startup and endpoint tests
        |-- test_load_test.py            Benchmark tests
        |-- Dockerfile                  API-serving image definition
        |-- .dockerignore               API build-context allowlist
        |-- requirements-serve.txt      Direct serving dependencies
        |-- generate_data.py            Synthetic training-data generator
        |-- train_tracked.py            Training with MLflow tracking
        |-- register_model.py           Select and promote a tracked candidate
        |-- export_champion.py          Package the selected champion
        |-- churn_data.csv              Training data, including target
        |-- mlflow.db                   Tracking and registry database
        |-- mlruns/                     Model artifacts / experiment files
        `-- model_export/
            |-- MLmodel                 MLflow model flavor and artifact metadata
            |-- model.skops             Serialized native estimator
            |-- requirements.txt        Exported model environment information
            |-- conda.yaml              Exported environment information
            |-- python_env.yaml         Exported Python environment information
            `-- registry_metadata.json  Model name, alias-at-export, version, run ID
```

Inherited Airflow, scoring, and other exercise files are not invoked by
`uvicorn serve_churn:app`. They remain in the workspace but are not required
to start this API.

**Important:** build the Lab 3 API from `Lab3/cartvista-mlops`, not `Lab3`.
The parent directory contains a different Dockerfile for batch scoring.

### 3.2 Component responsibilities

| Component | What it does | Why this design is used |
| --- | --- | --- |
| [serve_churn.py](./cartvista-mlops/serve_churn.py) | Loads a model at startup and defines API routes | Separates request handling from training |
| [generate_data.py](./cartvista-mlops/generate_data.py) | Creates 5,000 synthetic customer rows by default | Makes the exercise runnable without real customer data |
| [train_tracked.py](./cartvista-mlops/train_tracked.py) | Trains candidates and logs metrics/artifacts | Preserves experiment provenance |
| [register_model.py](./cartvista-mlops/register_model.py) | Registers the historical highest-precision run and moves `champion` | Gives serving a stable alias to resolve |
| [export_champion.py](./cartvista-mlops/export_champion.py) | Resolves an alias once and downloads that numbered version | Packages a consistent model selection for Docker |
| [load_test.py](./cartvista-mlops/load_test.py) | Times 500 single requests versus five 100-customer requests | Demonstrates amortized batching costs |
| [Dockerfile](./cartvista-mlops/Dockerfile) | Builds the API runtime and starts Uvicorn | Makes deployment independent of the host Python environment |
| [.dockerignore](./cartvista-mlops/.dockerignore) | Excludes everything except selected serving inputs | Avoids sending the whole database, datasets, and experiment history as build context |
| [test_serve_churn.py](./cartvista-mlops/test_serve_churn.py) | Checks startup, degradation, probability, and batch behavior | Detects regressions without needing a live model registry |
| [test_load_test.py](./cartvista-mlops/test_load_test.py) | Checks exact request counts and failure propagation | Prevents misleading benchmark reports |

### 3.3 Serving dependencies

[requirements-serve.txt](./cartvista-mlops/requirements-serve.txt) pins:

| Package | Version | Role |
| --- | --- | --- |
| FastAPI | 0.162.0 | API routing and application |
| Uvicorn | 0.54.0 | ASGI server |
| MLflow skinny | 3.18.0 | Local MLflow model loading in the serving image |
| NumPy | 2.5.5 | Numerical arrays used by the estimator |
| pandas | 3.1.1 | Converts validated customers into feature DataFrames |
| scikit-learn | 1.9.1 | Runs the trained classifier |
| SciPy | 1.18.1 | Scientific dependencies used by scikit-learn |
| skops | 0.16.0 | Loads this project's saved estimator format |

The host additionally needs full MLflow for tracking/registry operations.
The benchmark uses `requests`; FastAPI TestClient tests need `httpx`.
The Docker image does not need the training scripts, full MLflow server package,
or the host virtual environment.

These are direct dependency pins, not a complete transitive dependency lock.

## 4. Architecture and flow diagrams

The four diagrams below use Mermaid. Open this document in a Markdown viewer
with Mermaid support to see rendered diagrams; the diagram source remains
readable in a plain editor.

### 4.1 Complete model-to-API workflow

```mermaid
flowchart TD
    DATA["Synthetic churn_data.csv"] --> TRAIN["train_tracked.py"]
    TRAIN --> DB["MLflow runs and metrics in mlflow.db"]
    TRAIN --> ART["Saved estimator artifacts"]
    DB --> REG["register_model.py: select highest test_precision"]
    REG --> ALIAS["cartvista-churn at champion alias"]
    ALIAS --> LOCAL["Local API startup resolves registry alias"]
    ART --> LOCAL
    ALIAS --> EXPORT["export_champion.py: select immutable version"]
    ART --> EXPORT
    EXPORT --> FILES["model_export plus registry metadata"]
    FILES --> BUILD["docker build"]
    BUILD --> IMAGE["API image with baked model"]
    IMAGE --> CONTAINER["docker run: Uvicorn and FastAPI"]
    LOCAL --> HTTP["HTTP prediction endpoints"]
    CONTAINER --> HTTP
    CLIENT["Application, curl, or Swagger UI"] --> HTTP
    HTTP --> RESULT["JSON prediction, probability, model version"]
```

Training and registration happen before serving. A prediction request does not
revisit the training steps.

### 4.2 Application startup and degraded operation

```mermaid
flowchart TD
    START["Application startup"] --> CLEAR["Clear previous model state"]
    CLEAR --> MODE{"MODEL_EXPORT_DIR is nonempty?"}
    MODE -->|Yes| EX["Read export metadata and local estimator"]
    MODE -->|No| CHECK["Check local mlflow.db exists"]
    CHECK --> REG["Resolve champion and load registry model"]
    EX --> READY{"Expected loading failure?"}
    REG --> READY
    CHECK -->|Missing database| DEG["Log traceback; keep state empty"]
    READY -->|No| SAVE["Publish model, version, and run ID together"]
    READY -->|Yes| DEG
    SAVE --> OK["Health ok; model-dependent requests available"]
    DEG --> BAD["Health degraded; valid model-dependent requests get 503"]
    BAD --> RESTART["Restore dependency and restart to retry"]
    RESTART --> START
```

Unexpected programming errors are not covered by the expected-error handler.

### 4.3 One prediction request

```mermaid
sequenceDiagram
    participant C as Client
    participant U as Uvicorn
    participant A as FastAPI / Pydantic
    participant S as Cached model state
    participant M as Native estimator
    C->>U: POST /predict with customer JSON
    U->>A: Dispatch request
    A->>A: Validate customer fields
    alt Invalid input
        A-->>C: HTTP 422
    else Valid input
        A->>S: require_model()
        alt Model unavailable
            A-->>C: HTTP 503 Model unavailable
        else Model loaded
            A->>A: Build one-row DataFrame
            A->>M: predict(features)
            A->>M: predict_proba(features)
            M-->>A: Class and probabilities
            A->>A: Select class-1 probability and handler timing
            A-->>C: Prediction, churn probability, version, inference_ms
        end
    end
```

### 4.4 Registry mode versus Docker export mode

```mermaid
flowchart LR
    PROMOTE["Promote new champion"] --> REGDB["Registry now points at new version"]
    REGDB --> LRESTART["Restart registry-based local API"]
    LRESTART --> NEWLOCAL["Local API loads new champion"]
    REGDB --> REEXPORT["Export new champion"]
    REEXPORT --> REBUILD["Build a new Docker image"]
    REBUILD --> REPLACE["Replace old container"]
    REPLACE --> NEWDOCKER["Docker API loads newly baked model"]
```

Restarting an old Docker image does not update its packaged model.

## 5. Environment and working-directory rules

### 5.1 Existing machine

Run all remaining commands from the service project unless stated otherwise:

```bash
cd "/Users/sm295@apac.comcast.com/Documents/personal/AI_Ml/AI_Experiment /MLOps Lab Traning/Exercise/Lab3/cartvista-mlops"
source ../../.venv/bin/activate
```

The space after `AI_Experiment` is part of the actual directory name. Quote the
path. For a different machine, substitute that machine's project location.

Why these commands are needed:

- `cd` makes relative CSV, registry, and export paths refer to this Lab 3 project.
- Activating `.venv` selects the host Python environment and installed packages.
- Activation does not start the API, Docker, or MLflow UI.
- Repeat activation in every new terminal where you run Python commands.

`sqlite:///mlflow.db` is relative to the **process working directory**, not the
directory containing the script. Running a Lab 1 command from its own directory
can update a different database from the one used by the Lab 3 service.

### 5.2 Fresh machine or environment

Install Python 3.14 and Docker Desktop first. From your restored `Exercise`
directory, create the host environment only if it does not already exist:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
cd Lab3/cartvista-mlops
python -m pip install -r requirements-serve.txt "mlflow==3.18.0" requests httpx
```

Full MLflow is included here for host-side training, registry, and export
operations. The Dockerfile separately installs the smaller serving requirements.
Airflow installation is not needed for this lab.

For registry-based serving on a new machine, either:

1. Create a fresh dataset, tracked model, and registry using section 6; or
2. Restore the database **and its referenced artifacts**.

Copying only `mlflow.db` does not copy model weights. Existing artifact locations
may contain absolute paths from the original machine. For a clean learning
environment, fresh training is usually simpler than repairing old paths.

A complete compatible `model_export` can instead be used to build the baked
image without a working registry, provided it includes `registry_metadata.json`.
Do not run the exporter in that situation until the registry is available.

### 5.3 Choose one service for port 8000

The local Uvicorn process and the Docker API cannot both bind host port 8000.

| Service | Default host port | How to stop |
| --- | --- | --- |
| Local API | 8000 | `Ctrl+C` in its terminal |
| Docker API named `cartvista-api` | 8000 | `docker stop cartvista-api` |
| Isolated degradation demonstration | 8001 | `Ctrl+C` in its own terminal |

Do not stop unrelated processes just to free a port. Use a different port or
stop only the known service you intend to replace.

## 6. Prepare data and a champion model

**Skip this section for everyday API restarts if the registry already contains
a usable champion.** It creates or changes training data, runs, and registry
versions.

### Step 1: Generate synthetic data, only when intended

```bash
python generate_data.py
```

This writes `churn_data.csv`, replacing a file with that name. It generates
5,000 customers with seed 42, six features, and a binary `churn` target.
Preserve any real or customized data before using this synthetic generator.

### Step 2: Train tracked candidates

```bash
python train_tracked.py --model logreg --C 1.0
python train_tracked.py --model rf --n-estimators 100 --max-depth 6
```

The script:

1. Reads the CSV and separates the six features from the `churn` target.
2. Splits data into 75% training and 25% test, stratified, with random seed 42.
3. Fits the requested classifier.
4. Logs parameters, a short data fingerprint, and test metrics to MLflow.
5. Saves a model artifact that can later be loaded for prediction.

Logged metrics include AUC, accuracy, F1, precision, and recall.
Gradient boosting is also supported through `--model gb`; it is not required
to exercise the API.

### Step 3: Register and promote a model

```bash
python register_model.py
```

This searches the `cartvista-churn` experiment, selects the run with highest
**`test_precision`**, registers another model version, and moves `champion`
to it.

Important details:

- The search includes historical runs, not only the two commands just executed.
- The script prints AUC, but **precision is the selection criterion**.
- Repeating registration can create another version from the same training run.
- This script does not implement the Lab 2 Airflow quality gate.
- Promotion alone does not update a model already held by a running API.

### Step 4: Export only if packaging or local export mode is needed

```bash
python export_champion.py
```

The exporter captures the champion version and run ID, downloads that exact
numbered version, and writes `registry_metadata.json` beside the estimator.
It replaces the previous `model_export` directory. If downloading fails, do not
build from a partial export; fix the error and export successfully first.

An MLflow UI is optional for these commands. The scripts use the local database
directly; a tracking-server process is not required for this setup.

## 7. Understand the API contract

### 7.1 Customer features

| Field | Declared type / constraint | Meaning |
| --- | --- | --- |
| `tenure_months` | Integer, 0 to 120 inclusive | How long the customer has been with the business |
| `monthly_spend` | Float, at least 0 | Monthly customer spending |
| `orders_per_month` | Integer, at least 0 | Monthly order count |
| `support_tickets` | Integer, at least 0 | Support-ticket count |
| `uses_discounts` | Integer, 0 or 1 | Whether the customer uses discounts |
| `app_sessions` | Integer, at least 0 | App-session count |

All six fields are required. Send features, not the training target `churn`.
The application uses Pydantic's normal parsing behavior, not a custom strict
schema or a custom unknown-field rejection policy.

### 7.2 Endpoints

| Method and path | Purpose | Healthy response | Unavailable-model response |
| --- | --- | --- | --- |
| `GET /health` | Process/model status | HTTP 200, `ok`, model loaded | HTTP 200, `degraded`, model not loaded |
| `GET /model-info` | Loaded model identity | Model, alias, version, run ID | HTTP 503 |
| `POST /predict` | One customer | Label, churn probability, version, handler timing | HTTP 503 for valid input |
| `POST /predict-batch` | A list of customers | Labels, count, version | HTTP 503 for valid nonempty input |
| `GET /docs` | Swagger UI | Interactive request forms | Still reachable when startup is degraded |

Invalid customer input returns HTTP 422. An empty batch also returns HTTP 422,
even when the model is unavailable, because the handler checks for emptiness
before requesting the model.

### 7.3 Prediction response fields

```json
{
  "churn_prediction": 1,
  "churn_probability": 0.8378764800099149,
  "model_version": 6,
  "inference_ms": 112.02
}
```

- `churn_prediction`: class selected by the native estimator's `predict`.
- `churn_probability`: estimated probability of **class 1**, meaning churn.
  `0.8378` is approximately 83.78%, not 0.8378%.
- `model_version`: the version loaded by this process, not a fresh alias lookup.
- `inference_ms`: time measured inside the handler around availability checking,
  DataFrame creation, prediction, and probability calculation.

The timing excludes model startup and most HTTP/validation/response overhead.
It is not the same measurement as client-observed benchmark latency.

The probability always refers to churn, not confidence in whichever class won.
A loyal customer's class can be 0 with churn probability near 0.001.
Probabilities are model estimates, not guaranteed outcomes or proof of
calibration. The API does not introduce a custom decision threshold.

## 8. Understand the serving code

Read [serve_churn.py](./cartvista-mlops/serve_churn.py) alongside this section.

| Code component | Responsibility | Implementation reason |
| --- | --- | --- |
| `REGISTRY_DB` / `TRACKING_URI` | Identify this working directory's SQLite registry | Keeps local commands offline-capable and aligned on one database |
| `MODEL_NAME` / `ALIAS` | Identify `cartvista-churn@champion` | Separates the stable serving name from numbered versions |
| `MODEL_EXPORT_DIR` | Select a packaged local model when nonempty | Allows the Docker image to bypass host registry access |
| `app` | FastAPI application object | Uvicorn imports this object using `serve_churn:app` |
| `Customer` | Six validated customer features | Establishes the request contract before inference |
| `BatchRequest` | A list of `Customer` records | Reuses the same validation for batches |
| `state` | In-memory estimator, version, and run ID | Avoids reloading the model on every request |
| `load_model()` | Startup loading and expected-error handling | Separates slow/fallible initialization from request inference |
| `require_model()` | Shared HTTP 503 guard | Prevents missing-model errors across all model-dependent routes |
| `health()` | Report whether a model is available | Keeps degraded operation visible |
| `model_info()` | Return cached provenance | Helps identify what a particular process is serving |
| `predict()` | Native prediction plus class-1 probability | Gives both a decision and a churn-risk score |
| `predict_batch()` | Native prediction over a multi-row DataFrame | Amortizes repeated per-request overhead |

### 8.1 Startup sequence

1. Clear previous state so a failed load cannot leave a stale model advertised.
2. If `MODEL_EXPORT_DIR` is nonempty, read the export metadata, check required
   keys and model/alias identity, then load the local estimator.
3. Otherwise, check `mlflow.db` exists before initializing registry loading.
4. In registry mode, load `models:/cartvista-churn@champion` and look up its
   version/run metadata.
5. Publish model, version, and run ID together only after loading succeeds.
6. For `MlflowException`, `OSError`, or `ValueError`, log the traceback and
   complete startup with empty model state.

The file-existence check prevents MLflow from creating an empty replacement
registry during the missing-database demonstration.

### 8.2 Why load native sklearn instead of only a generic wrapper?

`mlflow.sklearn.load_model` returns the estimator interface needed for
`predict_proba` and `classes_`, not only a generic prediction interface.
The code locates class `1` using `classes_` instead of assuming probability
column 1 is always churn.

### 8.3 Why use a DataFrame?

The estimator was trained with named tabular features. Building the DataFrame
from the validated customer model preserves the expected feature names/order
in this implementation.

### 8.4 What is not stored?

The handlers do not write customer requests or predictions to `scored.csv`.
They return JSON to the caller. `state` is process memory, not a durable model
registry or prediction database.

## 9. Run and verify the local API

### Terminal A: start the registry-based API

First activate the environment and enter the service directory from section 5.
If the known Docker API is occupying port 8000, stop it before using that port:

```bash
docker stop cartvista-api
```

Run that stop command only if this named container is actually running.
Then start local serving:

```bash
unset MODEL_EXPORT_DIR
python -m uvicorn serve_churn:app --host 127.0.0.1 --port 8000
```

Command explanation:

- `python -m uvicorn` uses Uvicorn from the activated Python environment.
- `serve_churn:app` means import `serve_churn.py` and use its `app` object.
- `--host 127.0.0.1` keeps this host-side learning server local.
- `--port 8000` matches the benchmark's configured URL.
- Unsetting `MODEL_EXPORT_DIR` selects registry mode.

For local source-code development, `--reload` can be added. It watches source
files; it is not a registry-alias watcher and is not the deployment strategy.

### Terminal B: health and identity

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/health
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
```

Expected ready health:

```json
{"status":"ok","model_loaded":true}
```

Do not assume `Application startup complete` means a model loaded: degraded
startup deliberately also completes. Check the health body.

Open [Swagger UI](http://127.0.0.1:8000/docs) to use **Try it out**, or send curls.

### At-risk synthetic customer

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":2,"monthly_spend":2700.0,"orders_per_month":1,"support_tickets":5,"uses_discounts":0,"app_sessions":2}'
```

Historical v6 result: class `1`, churn probability `0.8378764800099149`.
Your current version, inference time, or predictions may differ after promotion.

### Loyal synthetic customer

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":60,"monthly_spend":500.0,"orders_per_month":8,"support_tickets":0,"uses_discounts":1,"app_sessions":35}'
```

Historical v6 result: class `0`, churn probability `0.0010837945092157617`.
These profiles are synthetic learning examples, not real customer data.

### Batch request

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://127.0.0.1:8000/predict-batch \
  -H 'Content-Type: application/json' \
  -d '{"customers":[{"tenure_months":2,"monthly_spend":2700.0,"orders_per_month":1,"support_tickets":5,"uses_discounts":0,"app_sessions":2},{"tenure_months":60,"monthly_spend":500.0,"orders_per_month":8,"support_tickets":0,"uses_discounts":1,"app_sessions":35}]}'
```

Historical v6 response:

```json
{"predictions":[1,0],"count":2,"model_version":6}
```

Batch results retain input order. This endpoint returns labels only; it does not
return probabilities or `inference_ms`.

### Validation example

```bash
curl --silent --show-error -i \
  -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":2,"monthly_spend":2700.0,"orders_per_month":1,"support_tickets":-1,"uses_discounts":0,"app_sessions":2}'
```

Expect HTTP 422 because support-ticket count cannot be negative.
`-i` displays the status line so the failure is visible.

## 10. Understand champion promotion and restart behavior

### Experiment

Leave the registry-based API running. In another terminal, activate the same
environment and use the same service working directory:

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
python register_model.py
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
```

The registry moves, but the second response still identifies the previously
loaded model. Stop the local API with `Ctrl+C`, restart it, and query again:

```bash
python -m uvicorn serve_churn:app --host 127.0.0.1 --port 8000
```

After startup, `/model-info` now reports the newly resolved champion.

### What was observed?

| Stage on 2026-12-10 | Registry champion | Running API version |
| --- | ---: | ---: |
| Before registration | 5 | 5 |
| After registration, before restart | 6 | 5 |
| After restart | 6 | 6 |

Version 6 referenced run `93e9cf8083724863a2d7cf68bb5e2a45`.
These are historical observations, not version numbers future runs must match.

### Why?

Alias resolution happens at application startup, separately per worker process,
not per request. The model remains in memory afterward.

In the current registry-mode implementation, startup actually resolves the
alias twice: once through model loading and once for metadata. If promotion
happens between those calls, reported metadata can disagree with the weights.
Resolving once and loading the numbered version would remove that race; this
is a documented limitation, not an implemented improvement.

The larger operational risk is stale or mixed serving versions: a long-lived
worker can keep serving an old model, and workers restarted at different times
can load different versions.

## 11. Compare single and batch prediction costs

With one healthy API serving port 8000:

```bash
python load_test.py
```

The benchmark runs:

| Scenario | HTTP requests | Customers per request | Total customers |
| --- | ---: | ---: | ---: |
| Single | 500 | 1 | 500 |
| Batch | 5 | 100 | 500 |

There are **505 timed HTTP requests**, not 500 batches. The same synthetic
customer payload is repeated; this is not 500 distinct customers.

`measure_requests()` sends sequential calls, uses a five-second timeout per
request, checks HTTP failures, and measures client-observed elapsed time.
`main()` reports totals, amortized per-customer costs, single-request latency
percentiles, average batch-request cost, and total-time speedup. Importing the
module does not send requests.

### Historical measurement, not a performance guarantee

| Scenario | Total time | Amortized time per customer |
| --- | ---: | ---: |
| Single | 1,330.60 ms | 2.661 ms |
| Batch | 14.29 ms | 0.029 ms |

Observed speedup: **93.12x**. Average batch-request time: **2.86 ms**.
Single-request p50/p95/p99: **2.4 / 3.9 / 8.5 ms**.

These results came from the local API on 2026-12-10, not a Docker capacity test.
One untimed preflight request per endpoint preceded that measurement; the
benchmark script itself does not add warm-up requests.

### Why can batching be faster?

Five requests repeat HTTP handling, JSON processing, request routing, DataFrame
setup, and estimator-call overhead far fewer times than 500 requests. pandas
and scikit-learn also process each 100-row feature table together.

However, the comparison is **not a pure batching-only experiment**:

- `/predict` calls both `predict` and `predict_proba`.
- `/predict-batch` calls only `predict`.
- Both use top-level `requests.post`, not a deliberately controlled pooled
  client Session.
- Requests are sequential; this is not a concurrent production load test.
- Timings vary with cold starts, machine load, model, and network conditions.

Amortized per-customer time is a throughput calculation. It is not the
response latency an individual customer experiences while waiting for a batch.
Errors abort the comparison rather than producing a successful report for
incomplete work.

## 12. Build and run the Docker API

### 12.1 The model-access trap

A container cannot automatically see the host's virtual environment, database,
or model files. Copying only the API source is insufficient.

We chose to **bake the exported champion into the image**, rather than mounting
the host registry and all its artifact paths.

Three-sentence defense:

> I chose to package the exported champion with the API so code and model
> travel together as one versioned deployment artifact. This avoids dependence
> on the host's SQLite registry and absolute artifact paths, and permits model
> loading without network access. The trade-off is that each model promotion
> requires a fresh export, image build, and container replacement.

### 12.2 Explain every Dockerfile instruction

Read the API [Dockerfile](./cartvista-mlops/Dockerfile), not the parent batch one.

| Instruction | What and why |
| --- | --- |
| `FROM python:3.14-slim-bookworm` | Provides Python and a small Linux runtime |
| `WORKDIR /app` | Sets the application directory inside the image |
| `PYTHONDONTWRITEBYTECODE=1` | Avoids writing Python bytecode caches at runtime |
| `PYTHONUNBUFFERED=1` | Makes Python output visible promptly in container logs |
| `MODEL_EXPORT_DIR=/app/model_export` | Selects exported-model loading, bypassing registry lookup |
| `COPY requirements-serve.txt .` | Copies dependency inputs before application code |
| `RUN pip install --no-cache-dir --no-compile ...` | Installs dependencies during the build without retaining pip download cache or compiling bytecode |
| `COPY serve_churn.py .` | Adds the API module |
| `COPY model_export/ ./model_export/` | Includes weights and export metadata |
| `EXPOSE 8000` | Documents the intended container port; does not publish it |
| `CMD ["uvicorn", ...]` | Starts Uvicorn when a container runs |

Copying requirements first allows Docker to reuse the installation layer when
only source or model files change.

The final command binds to `0.0.0.0` **inside the container** so Docker can forward
traffic to it. A container-internal bind to `127.0.0.1` would not accept that
forwarded traffic.

`.dockerignore` excludes everything except the Dockerfile, serving requirements,
API source, and exported model. It does not automatically include the training
database, full `mlruns`, host environment, logs, or datasets.

### Step 1: Export the intended champion

From `Lab3/cartvista-mlops`, with the host environment active:

```bash
python export_champion.py
```

Export first because `docker build` does not query MLflow. The metadata file
preserves the version/run identity for `/model-info` without a registry client
inside the serving container.

### Step 2: Build the image

```bash
docker build -t cartvista-api:v1 .
```

The final dot is the build context, which must be the service project directory.
Building creates an image; it does not start the API or update a running container.

### Step 3: Free the intended port

Stop local Uvicorn with `Ctrl+C` if it is using port 8000. If replacing the known
Docker API, stop that named container only after the new image builds:

```bash
docker stop cartvista-api
```

Skip this stop command when no such container is running.

### Step 4: Run the image

```bash
docker run --rm -d --name cartvista-api \
  -p 8000:8000 cartvista-api:v1
```

| Option | Meaning |
| --- | --- |
| `--rm` | Remove the container after it stops, but keep the image |
| `-d` | Run in the background under Docker |
| `--name cartvista-api` | Give this service a predictable management name |
| `-p 8000:8000` | Forward host port 8000 to container port 8000 |

This requested port-publishing form binds host interfaces. For local-only
access, use `-p 127.0.0.1:8000:8000` instead. Neither form adds authentication.

### Step 5: Inspect and verify

```bash
docker logs cartvista-api
docker ps --filter name=cartvista-api
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/health
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
```

Require `status: "ok"` and `model_loaded: true`, then repeat the prediction
requests from section 9. Swagger UI remains at `http://127.0.0.1:8000/docs`.

For continuous logs:

```bash
docker logs -f cartvista-api
```

`Ctrl+C` exits log following; it does not stop this detached container.

### Step 6: Stop, restart, or update

```bash
docker stop cartvista-api
```

Because `--rm` removes the stopped container, start it again with `docker run`,
not `docker start`.

After a new model promotion:

```bash
python export_champion.py
docker build -t cartvista-api:v2 .
docker stop cartvista-api
docker run --rm -d --name cartvista-api \
  -p 8000:8000 cartvista-api:v2
```

This replacement briefly interrupts service. Keep the prior image for rollback.
In export mode, `/model-info`'s `alias` is the alias **at export time**, not a
statement that the registry still points at this version.

The earlier running v1 container was deliberately left unchanged while graceful
degradation was implemented. Do not assume it contains newer source changes:
rebuild and replace it to deploy the updated implementation.

## 13. Test graceful degradation safely

### 13.1 Expected behavior

| Situation | Health | Valid prediction requests |
| --- | --- | --- |
| Model loaded | HTTP 200, `ok`, model loaded | HTTP 200 |
| Expected loading failure | HTTP 200, `degraded`, model not loaded | HTTP 503 |
| Invalid request | Health unaffected | HTTP 422 |

Unavailable model body:

```json
{"detail":"Model unavailable"}
```

The service logs the real exception server-side. It does not expose that
traceback in the prediction response, return a fabricated class, or silently
switch to a different model source.

`/health` is a liveness/status endpoint. A monitor checking only its HTTP 200
status will not detect degradation; inspect `status` and `model_loaded`.
There is no separate production readiness endpoint in this implementation.

### 13.2 Why the timing of the failure matters

Renaming the registry **after a successful startup** does not unload the cached
estimator. To test missing-registry startup, hide the database before starting
the registry-based process.

Also, renaming the host database does not affect a Docker image loading a baked
model. Use registry mode for this experiment, with `MODEL_EXPORT_DIR` unset.

### 13.3 Safe experiment with a disposable registry copy

Do not rename the real shared database. The following demonstration uses its
SQLite backup and a separate server on port 8001.

In terminal A, start in `Lab3/cartvista-mlops` with the environment activated:

```bash
PROJECT="$PWD"
DEMO="$(mktemp -d)"

python - "$PROJECT/mlflow.db" "$DEMO/mlflow.db" <<'PY'
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

with (
    closing(sqlite3.connect(Path(sys.argv[1]).as_uri() + "?mode=ro", uri=True)) as source,
    closing(sqlite3.connect(sys.argv[2])) as destination,
):
    source.backup(destination)
PY

cd "$DEMO"
mv mlflow.db mlflow.db.hidden
env -u MODEL_EXPORT_DIR "$PROJECT/../../.venv/bin/python" -m uvicorn \
  serve_churn:app --app-dir "$PROJECT" --host 127.0.0.1 --port 8001
```

Reasons for these steps:

1. Read-only access protects the original database during backup.
2. A separate working directory selects the temporary relative registry path.
3. Renaming only the copy simulates missing startup storage safely.
4. `--app-dir` imports the actual service source without changing the working
   directory back to the real registry.
5. Clearing `MODEL_EXPORT_DIR` prevents an exported model from bypassing the test.
6. Port 8001 leaves an existing service on port 8000 untouched.

In terminal B:

```bash
curl --silent --show-error -i http://127.0.0.1:8001/health
curl --silent --show-error -i \
  -X POST http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":2,"monthly_spend":2700.0,"orders_per_month":1,"support_tickets":5,"uses_discounts":0,"app_sessions":2}'
```

Expected health:

```json
{"status":"degraded","model_loaded":false}
```

Expected prediction: HTTP 503. The process remains alive.

### 13.4 Restore and recover

In terminal A, press `Ctrl+C`, then restore the temporary database and restart:

```bash
mv mlflow.db.hidden mlflow.db
env -u MODEL_EXPORT_DIR "$PROJECT/../../.venv/bin/python" -m uvicorn \
  serve_churn:app --app-dir "$PROJECT" --host 127.0.0.1 --port 8001
```

Repeat the curls in terminal B. Health should be `ok` and prediction HTTP 200.
There is no automatic reload: the restart is what retries model initialization.

After stopping the demo with `Ctrl+C`, clean up in terminal A:

```bash
cd "$PROJECT"
rm -- "$DEMO/mlflow.db"
rmdir "$DEMO"
```

This recovery assumes the copied registry's referenced model artifacts are still
accessible, as they are on the current machine. A database copy alone is not a
portable model package for another machine.

## 14. Tests and verified results

### 14.1 Run focused automated tests

From the service directory:

```bash
python -m unittest -v test_serve_churn test_load_test
```

There are **11 tests**:

| Group | Cases | What they establish |
| --- | ---: | --- |
| Model startup | 6 | Export mode bypasses registry; missing export degrades; registry mode still works; loading failure logs and returns 503; partial/stale state is not published; missing DB is not recreated |
| Prediction behavior | 3 | Probability and existing fields are preserved; class-1 probability is selected correctly with reversed class order; batch contract remains unchanged |
| Benchmark behavior | 2 | Exactly 500 singles and five 100-customer batches; an HTTP failure aborts without a successful comparison report |

The tests mock model loading or HTTP calls and do not need a running API.
Temporary export paths isolate filesystem checks. TestClient context managers
run the startup lifecycle where startup behavior is being tested.
Mocks check control flow; real model/HTTP experiments below check integration.

### 14.2 What was actually verified on 2026-12-10?

| Experiment | Observation |
| --- | --- |
| Automated suite after graceful-degradation changes | All 11 tests passed |
| Champion promotion | Registry v5 to v6; API stayed on v5 until restart |
| Native probability output | At-risk and loyal examples produced the class-1 probabilities shown above |
| Single versus batch comparison | 505 timed requests; historical total-time speedup 93.12x, with the workload caveats in section 11 |
| Baked-model Docker startup | v6 loaded with networking disabled and no mounted registry |
| Docker prediction comparison | Single probabilities and batch labels matched the exported native estimator |
| Docker dependencies | `pip check` found no broken dependencies |
| Real temporary-registry rename test | Healthy startup, degraded startup after rename, healthy startup after restore/restart |
| Missing registry | No empty replacement database was created |

The rename test used real Uvicorn processes on port 8001. Degraded
`/predict`, `/predict-batch`, and `/model-info` returned HTTP 503. After restoring
and restarting, model identity and predictions matched the initial healthy run.
Temporary processes/files were removed; the real registry and existing Docker
API were untouched.

These are historical verification results, not claims that every future image,
model version, or machine will have identical timings or predictions.

## 15. Daily use and future change runbook

### 15.1 Start the existing local champion without retraining

Terminal A, from the service directory:

```bash
source ../../.venv/bin/activate
unset MODEL_EXPORT_DIR
python -m uvicorn serve_churn:app --host 127.0.0.1 --port 8000
```

Terminal B:

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/health
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
```

Do not run the generator, trainer, or registration script just to restart
serving. Check health is actually ready before sending prediction requests.

### 15.2 Start an already-built Docker image

With port 8000 free:

```bash
docker run --rm -d --name cartvista-api \
  -p 8000:8000 cartvista-api:v1
docker logs cartvista-api
```

This uses that image's packaged model, not necessarily today's registry champion.
Use the image tag you intend to deploy.

### 15.3 What must I repeat after a change?

| Change | Registry-based local API | Baked-model Docker API |
| --- | --- | --- |
| Only the champion alias moves | Restart to resolve it again | Re-export, rebuild, replace |
| Serving source changes | Restart, or use development source reload | Rebuild image and replace |
| Serving dependencies change | Install updated requirements, then restart | Rebuild image and replace |
| Missing startup dependency is restored | Restart to retry loading | Repair/rebuild or correct configuration, then replace/restart as appropriate |
| Only customer input changes | Send another request | Send another request |
| Training data changes | Train, intentionally register/promote, then restart | Train, register/promote, export, rebuild, replace |

Export metadata is generated output: do not hand-edit its version to pretend an
old model is a new one. Keep the weights and recorded provenance together.

## 16. Troubleshooting

| Symptom | Likely explanation | Action |
| --- | --- | --- |
| `can't open file ... load_test1.py` | Wrong filename or lab directory | Use `python load_test.py` from the service directory |
| `No module named ...` | Wrong environment or missing dependency | Activate the intended `.venv`; install only the required missing dependencies or setup requirements |
| `Address already in use` | Local API and Docker both want port 8000 | Stop the intended known service or choose another port |
| `/health` says degraded | Expected loading failure occurred | Read the traceback in Uvicorn/Docker logs, fix the actual cause, restart |
| Predictions return HTTP 503 | No model was successfully loaded | Do not keep changing customer JSON; fix startup loading first |
| Predictions return HTTP 422 | Input does not meet the schema, or batch is empty | Check six required fields, constraints, and batch wrapper |
| `MLflow registry database not found` | Wrong working directory or absent registry | Use `Lab3/cartvista-mlops`, restore assets, or bootstrap intentionally |
| Registry exists but no champion loads | Missing alias/model, wrong registry, or inaccessible artifact | Check registration and artifact locations, not only database existence |
| `/model-info` did not change after promotion | Model is cached at startup | Restart registry serving; rebuild/redeploy exported-image serving |
| Docker still reports the old version | Old export/image/container is still in use | Export, build a fresh tag, replace, verify model info |
| Build tries to copy batch-scoring files | Parent Lab3 Dockerfile was used | Build from `Lab3/cartvista-mlops` |
| Container runs but host cannot connect | Missing port mapping, wrong bind, startup error, or port conflict | Inspect logs, `docker ps`, `-p`, and container Uvicorn host |
| Renaming host DB did not affect Docker | Docker uses its baked model | Test registry mode separately on port 8001 |
| Restoring DB did not heal an existing degraded process | No automatic retry exists | Restart after restoration |
| Fresh machine has DB but cannot find weights | Artifact paths reference another machine | Restore all referenced artifacts correctly or train/export afresh |
| Load test fails partway through | Connection timeout, HTTP error, or unhealthy model | Fix the failing endpoint; an incomplete run is not a valid speedup result |

Useful non-destructive checks:

```bash
pwd
python -m pip show fastapi uvicorn mlflow mlflow-skinny scikit-learn
docker ps
docker logs cartvista-api
```

Depending on the host environment, MLflow package information can include both
the full distribution and its skinny dependency. Check version alignment rather
than blindly uninstalling packages.

## 17. Current limitations and production considerations

Implemented behavior should not be confused with possible future improvements:

- **No authentication, authorization, TLS, or rate limiting.** Keep this learning
  service local or on an appropriately controlled network.
- **No automatic model refresh or startup retries.** Recovery/promotion requires
  the restart or replacement workflow described above.
- **Registry startup uses two alias resolutions.** It can report metadata that
  races with promotion; loading a single resolved immutable version would help.
- **Per-process model state.** Multiple workers consume their own model memory
  and can serve different versions after uneven restarts.
- **Health is not a standalone readiness endpoint.** Its status code remains
  200 when degraded; production routing needs an appropriate readiness policy.
- **Only expected loading errors are degraded.** Unexpected programming errors
  are not broadly caught, and inference-time estimator errors are not converted
  into invented successful responses.
- **Batch size is not capped.** Large requests can consume significant memory
  and CPU; production limits would need an explicit policy.
- **Benchmark workloads differ.** Single requests compute probabilities; batches
  do not. This is not a capacity/SLA certification.
- **Selection uses historical precision.** There is no Lab 3 gate guaranteeing a
  newly trained candidate or a minimum AUC is what gets promoted.
- **Local SQLite and absolute artifact paths are not portable infrastructure.**
  Export mode helps deployment, but does not migrate the registry itself.
- **Exporter replaces its output directory.** Avoid concurrent export/build
  operations and do not package a partial failed export.
- **Direct dependencies are pinned, not fully locked.** Exact future rebuilds
  need stronger supply-chain/versioning controls.
- **Only load trusted model artifacts.** A model package and its metadata must
  come from a trusted training/export workflow.
- **No durable prediction audit or drift monitoring.** No customer prediction
  history, feedback loop, or model-quality monitoring is added by these handlers.
- **No zero-downtime replacement or automated rollback.** Docker replacement is
  a local stop-and-start operation.

These limitations are documented rather than silently presented as completed
features.

## 18. Completion checklist

- [ ] I can explain the difference between training, registration, and inference.
- [ ] I know which directory contains the API Dockerfile.
- [ ] I can activate the host environment and use the correct registry directory.
- [ ] I can identify the six customer features and their constraints.
- [ ] I can call health, model info, single prediction, and batch prediction.
- [ ] I can explain label versus churn probability versus handler latency.
- [ ] I can explain why a promoted alias does not immediately update the API.
- [ ] I understand why restarting an old baked image does not update its model.
- [ ] I can export, build, run, inspect, and stop the Docker API.
- [ ] I can distinguish build-time dependencies from runtime model loading.
- [ ] I can interpret the batch benchmark without treating its speedup as an SLA.
- [ ] I can demonstrate degraded startup using a disposable registry copy.
- [ ] I understand HTTP 422, HTTP 503, and degraded health with HTTP 200.
- [ ] I can restore dependencies and restart to recover.
- [ ] I can run all 11 focused tests.

For the shorter service-specific reference and the original experiment notes,
see [cartvista-mlops/README.md](./cartvista-mlops/README.md).
