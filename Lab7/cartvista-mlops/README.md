# Lab 3: Churn Prediction API

[serve_churn.py](./serve_churn.py) serves `cartvista-churn` through FastAPI,
either from the registry's `champion` alias or a packaged champion export.

For the complete beginner-friendly walkthrough, component explanations, flow
diagrams, setup, and step-by-step runbooks, see the [Lab 3 guide](../README.md).

## Churn probability

`POST /predict` returns both:

- `churn_prediction`: the model's existing binary class prediction.
- `churn_probability`: the estimated probability of class `1` (churn), from
  `predict_proba`. It is a number between 0 and 1, not a percentage.

The service loads the native estimator with `mlflow.sklearn.load_model`.
Unlike the generic pyfunc wrapper, it exposes `predict_proba` and `classes_`.
The probability column is selected by the class label `1`, not by assuming
that a particular column always means churn.

Existing `model_version` and `inference_ms` fields are preserved. Inference
timing now includes both prediction and probability calculation.
`/predict-batch` retains its existing response contract; probabilities are
added only to the single-customer endpoint in this exercise.

Higher probabilities allow the retention team to rank customers. These are
model estimates, not guaranteed outcomes or proof of probability calibration.

## Start or restart

Run from `Exercise/Lab3/cartvista-mlops`, not the similarly named Lab2 directory:

```bash
source ../../.venv/bin/activate
uvicorn serve_churn:app --port 8000 --reload
```

If a server is already using port 8000 without reload, press `Ctrl+C` in its
original terminal before restarting it with the command above. Editing the
Python file does not update a process that was started without reload.
The `--reload` option is for local development.

For this default, registry-based startup, the working directory matters because
the service uses `sqlite:///mlflow.db`. It loads the champion at startup; after
changing the registry alias, restart the service to load the new version.
Leave `MODEL_EXPORT_DIR` unset for this mode. The container uses the separate
baked-export mode described below. Do not send customer data until startup has
completed and `/health` reports `status: "ok"` and `model_loaded: true`.

Open [interactive API documentation](http://127.0.0.1:8000/docs) to try requests.

## Graceful degradation when model loading fails

Expected model-loading failures no longer crash application startup.
[load_model](./serve_churn.py) clears old state, attempts to load the estimator
and its metadata, and publishes them together only after both succeed. MLflow,
filesystem, and value/metadata errors are logged with a traceback; the API
remains alive without a model instead of returning invented predictions.
Unexpected programming errors are not silently swallowed.

| Model state | `/health` (HTTP 200) | Valid model-dependent requests |
| --- | --- | --- |
| Loaded | `{"status":"ok","model_loaded":true}` | Normal prediction and metadata responses |
| Unavailable | `{"status":"degraded","model_loaded":false}` | HTTP 503 with `{"detail":"Model unavailable"}` |

The shared availability guard protects `/predict`, `/predict-batch`, and
`/model-info`. Request validation still applies: malformed requests and empty
batches retain their existing HTTP 422 behavior.

The database existence check happens **before** MLflow initializes its client,
so a missing registry does not create an empty replacement `mlflow.db`.
In exported-model mode, an unavailable or invalid export also degrades the
service; it does not fall back to the registry.

`/health` is a liveness/status endpoint, not an HTTP-status-only readiness check:
monitoring must inspect its JSON body to decide whether predictions are ready.
There is no background reload or retry. Restore the dependency and **restart**
the API to try loading again; restoring a database alone does not update the
already-running process.

### Safe missing-registry demonstration

Keep the Docker API on port 8000 untouched. Use a disposable SQLite backup and
a separate registry-based Uvicorn process on port 8001, with no `--reload`.
Run in terminal A from `Exercise/Lab3/cartvista-mlops`:

```bash
source ../../.venv/bin/activate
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

The database renamed here is only the temporary copy. `--app-dir` selects the
real API code while the working directory selects the temporary registry.
Unsetting `MODEL_EXPORT_DIR` ensures this tests registry loading rather than
the baked export. Startup logs the missing database but still completes.

In terminal B:

```bash
curl --silent --show-error -i http://127.0.0.1:8001/health
curl --silent --show-error -i \
  -X POST http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":2,"monthly_spend":2700.0,"orders_per_month":1,"support_tickets":5,"uses_discounts":0,"app_sessions":2}'
```

Expect HTTP 200 with degraded health, then HTTP 503 for the prediction.
In terminal A, press `Ctrl+C`, restore the temporary database, and restart:

```bash
mv mlflow.db.hidden mlflow.db
env -u MODEL_EXPORT_DIR "$PROJECT/../../.venv/bin/python" -m uvicorn \
  serve_churn:app --app-dir "$PROJECT" --host 127.0.0.1 --port 8001
```

Repeat the curls in terminal B: health should now be `ok`, and the prediction
should return HTTP 200. After stopping the demo with `Ctrl+C`, clean up in
terminal A:

```bash
cd "$PROJECT"
rm -- "$DEMO/mlflow.db"
rmdir "$DEMO"
```

Verified with real Uvicorn processes on 2026-12-10:

| Step | Health | Prediction |
| --- | --- | --- |
| Temporary registry present | `ok`, model loaded | HTTP 200, v6 |
| Registry copy renamed away, then startup | `degraded`, no model | HTTP 503; process stayed alive |
| Registry copy restored, then restart | `ok`, model loaded | HTTP 200, same v6 prediction |

The degraded run also returned HTTP 503 for batch prediction and model info,
logged the missing database, and did not create a replacement database.
All demo processes and temporary files were cleaned up. The real registry and
the existing Docker service were left unchanged.

Existing Docker containers still use the code baked into their image. Rebuild
the image and replace the container using the Docker instructions below to
deploy this behavior there; renaming the host database will not affect an image
that loads its packaged model.

## Champion alias resolution experiment

The registry-based service does **not** hot-swap models when the alias changes.
The alias is resolved at application startup, separately in each worker process.
[load_model](./serve_churn.py) loads the estimator into memory and caches its
version/run metadata in `state`. Prediction requests use that in-memory model;
`/model-info` returns the cached metadata, not a fresh registry lookup.

Verified against the running API on 2026-12-10:

| Step | Registry `@champion` | API `/model-info` version |
| --- | ---: | ---: |
| Before registration | 5 | 5 |
| After registration, without restart | 6 | 5 |
| After stopping and restarting the API | 6 | 6 |

After restart, `/health` confirmed `model_loaded: true`, and `/model-info`
reported version `6` with run ID `93e9cf8083724863a2d7cf68bb5e2a45`,
matching the registry alias.

To repeat the experiment, leave the API running. In another terminal, activate
the same environment and run these commands from `Exercise/Lab3/cartvista-mlops`:

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
python register_model.py
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
```

Registration creates another version and moves `champion`, but the second API
response still shows the previously loaded version. Use this directory's
[register_model.py](./register_model.py), which contains the Lab 1 registration
logic: running from the Lab 1 directory instead would update its separate
relative `mlflow.db`, not the Lab 3 service's registry.

Press `Ctrl+C` in the API terminal and start it again:

```bash
uvicorn serve_churn:app --port 8000
```

After application startup completes, query from the other terminal:

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
```

It now reports the new champion. Future repetitions will have different version
numbers. A new version does not necessarily mean different predictions: the
registration script can select the same underlying training run.

**Risk:** promotion alone leaves a long-lived API serving a stale model.
Workers restarted at different times can also serve different versions.
Plan a controlled restart or deployment after promotion; development
`--reload` watches source files, not MLflow alias changes.

There are actually two alias resolutions during registry-based startup:
the model loader resolves it for the weights, then the explicit client call
resolves it again for metadata. If the alias moves between those calls, reported
metadata could disagree with the loaded weights. Resolving once and loading that
specific immutable version would avoid that separate race; it is not implemented
as part of this observation exercise.

## Containerized API: bake the model into the image

### Objective and the model-access trap

The goal is to serve the same prediction API from Docker, not to run a batch
job. Copying only [serve_churn.py](./serve_churn.py) is insufficient: a container
has its own filesystem and cannot automatically see the host's `mlflow.db` or
model artifacts. The database holds registry metadata, not necessarily the
weights themselves; mounting only that database would not solve artifact access.
Existing artifact locations can also contain absolute host-specific paths.

This implementation chooses the exercise's **baked exported-model** option:

```text
Host MLflow registry: @champion
              |
              | python export_champion.py
              v
model_export/: model + MLmodel + registry_metadata.json
              |
              | docker build
              v
Image: Python + dependencies + API code + exported model
              |
              | docker run -p 8000:8000
              v
Browser/curl -> host:8000 -> container:8000 -> cached model -> prediction
```

### What changed

- [export_champion.py](./export_champion.py) resolves `champion` once, downloads
  that immutable model version into `model_export`, and writes its model name,
  alias-at-export, version, and run ID into `registry_metadata.json`.
- [serve_churn.py](./serve_churn.py) accepts `MODEL_EXPORT_DIR`. When set, startup
  loads the local exported estimator and metadata without a registry lookup.
  Missing export metadata or an incompatible model/alias is logged and leaves
  the API degraded rather than falling back to another model. When unset,
  startup uses the local registry, with the same degraded behavior on expected
  loading failures.
- [requirements-serve.txt](./requirements-serve.txt) pins the direct serving
  dependencies, including the scientific-library versions used by the model.
  `mlflow-skinny` provides local MLflow model loading without the full server
  package.
- [Dockerfile](./Dockerfile) installs those dependencies, copies the API and
  exported model, and sets `MODEL_EXPORT_DIR=/app/model_export`.
- [.dockerignore](./.dockerignore) limits the build context to the Dockerfile,
  serving requirements, API source, and export. The database, training datasets,
  full experiment history, logs, and host environment are excluded.

### Understanding the Dockerfile

| Instruction | Purpose |
| --- | --- |
| `FROM python:3.14-slim-bookworm` | Provides a Python runtime inside the image. |
| `WORKDIR /app` | Makes `/app` the working directory for installation and startup. |
| `COPY` requirements, then `RUN pip install ...` | Installs dependencies during the build; the layer can be reused when only code or weights change. |
| `COPY serve_churn.py` and `COPY model_export/` | Includes both the application and the model it needs. |
| `ENV MODEL_EXPORT_DIR=/app/model_export` | Selects exported-model loading instead of the host registry. |
| `EXPOSE 8000` | Documents the container's listening port; it does not publish it. |
| `CMD ["uvicorn", ...]` | Starts the API when the container runs, not when the image builds. |

Uvicorn binds to **`0.0.0.0` inside the container** so Docker can forward requests
to it; binding only to container-local `127.0.0.1` would prevent that forwarding.
In `-p 8000:8000`, the first port is the host port and the second is the
container port. Open `http://127.0.0.1:8000/docs` on the host, not `0.0.0.0`.
The requested publishing form exposes the port on host interfaces; for local-only
access, use `-p 127.0.0.1:8000:8000` instead.

### Build and run

Run from `Exercise/Lab3/cartvista-mlops` with Docker Desktop running:

```bash
source ../../.venv/bin/activate
python export_champion.py
docker build -t cartvista-api:v1 .
```

Always export before building; `docker build` does not query the registry.
The exporter requires the host's working MLflow registry/artifact access, but
the resulting container does not.

Port 8000 must be free. If a host Uvicorn process is running, stop it with
`Ctrl+C` in its terminal. If this named container is already running, stop it
with `docker stop cartvista-api` before creating another one.

```bash
docker run --rm -d --name cartvista-api -p 8000:8000 cartvista-api:v1
docker logs -f cartvista-api
```

`-d` leaves the container running in the background. `Ctrl+C` exits log following
without stopping this detached container. Wait for `Application startup complete`,
then confirm `/health` reports `ok` and `model_loaded: true` before predicting:
startup can complete in degraded mode. No `-v` mounts or registry database are
needed.

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/health
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/model-info
```

Use the prediction examples below, the interactive `/docs` page, or
`python load_test.py` against this same port. To stop the service:

```bash
docker stop cartvista-api
```

`--rm` removes the container after it stops; it does not remove the image.
To start it again, repeat `docker run`.

### Verified Docker results

On 2026-12-10, the image was built from freshly exported champion **v6**:

- Startup succeeded with `--network none`, no mounted volumes, and no
  `mlflow.db`; the export's run ID matched its actual `MLmodel` artifact.
- The published API returned `/health` with `model_loaded: true`, and
  `/model-info` reported v6, run `93e9cf8083724863a2d7cf68bb5e2a45`.
- At-risk prediction: label `1`, probability `0.8378764800099149`.
- Loyal prediction: label `0`, probability `0.0010837945092157617`.
- Batch prediction: `{"predictions":[1,0],"count":2,"model_version":6}`.
- Both endpoint predictions/probabilities matched the host's native exported
  model; `pip check` found no broken dependencies in the container.

### After the next model promotion

Unlike registry-based startup, restarting this same image still loads its
packaged version. Its `alias` response field records the alias at export time,
not the current registry target. To deploy a newly promoted champion, export
again, build a new image tag, and replace the old container:

```bash
python export_champion.py
docker build -t cartvista-api:v2 .
docker stop cartvista-api
docker run --rm -d --name cartvista-api -p 8000:8000 cartvista-api:v2
docker logs cartvista-api
```

After startup completes, check `/health` and `/model-info` again. This local
replacement briefly interrupts service; it is not a zero-downtime deployment.
Keep the previous image if rollback is needed.

### Three-sentence defense of the choice

I chose to bake the exported champion into the image so the API code and model
are deployed together as one versioned artifact. This avoids dependence on the
host's SQLite registry, experiment directories, and absolute artifact paths,
and the model loads even without network access. The trade-off is that each
model promotion requires a fresh export, image build, and container replacement
rather than automatically following the registry alias.

## Example requests

These are representative synthetic profiles, not profiles supplied by real
customers.

### At-risk customer

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":2,"monthly_spend":2700.0,"orders_per_month":1,"support_tickets":5,"uses_discounts":0,"app_sessions":2}'
```

Observed using champion v5 on 2026-12-10:

```json
{
  "churn_prediction": 1,
  "churn_probability": 0.8378764800099149,
  "model_version": 5,
  "inference_ms": 109.35
}
```

### Loyal customer

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":60,"monthly_spend":500.0,"orders_per_month":8,"support_tickets":0,"uses_discounts":1,"app_sessions":35}'
```

Observed using the same champion:

```json
{
  "churn_prediction": 0,
  "churn_probability": 0.0010837945092157617,
  "model_version": 5,
  "inference_ms": 1.32
}
```

These responses were verified through FastAPI's TestClient using the actual
registered champion. Latencies vary, and predictions can change after model
promotion. The service returns full floating-point probability precision.

## Validation and load testing

From this directory in the project environment:

```bash
python -m unittest -v test_serve_churn test_load_test
```

The eleven focused tests check exported-model startup without registry access,
degraded startup on missing export metadata, logged registry failure with HTTP
503 responses, rejection of partial/stale state, no replacement database when
the registry is missing, preservation of default registry loading, the
probability field and existing response fields, class-column selection, the
unchanged batch contract, exact benchmark request counts/payloads, and failure
propagation. They mock model loading or HTTP calls and do not require a running
API server. The real rename/restore experiment above was verified separately.

## Batch economics

With the API running, execute from this directory:

```bash
python load_test.py
```

[load_test.py](./load_test.py) compares the same repeated customer payload:

- 500 sequential calls to `/predict`, one customer per request.
- Five sequential calls to `/predict-batch`, 100 customers per request.
- 500 customers per scenario, 505 timed HTTP requests in total.

The script reports total client-observed wall time, amortized time per customer,
single-request p50/p95/p99/max, average time per batch request, and the ratio
`single_total / batch_total`. It raises on HTTP/network errors rather than
printing a successful comparison for an incomplete run. Importing the module
does not send requests.

Measured against the local API on 2026-12-10:

| Scenario | Customers | Requests | Total | Amortized per customer |
| --- | ---: | ---: | ---: | ---: |
| Single | 500 | 500 | 1,330.60 ms | 2.661 ms |
| Batch | 500 | 5 | 14.29 ms | 0.029 ms |

Observed speedup: **93.12x**. Average batch-request time was **2.86 ms**.
The single-request p50/p95/p99 were **2.4/3.9/8.5 ms**, with **12.1 ms** maximum.
One untimed request to each endpoint first verified model identity and the
100-prediction batch response; those preflight requests are not in the timed
counts. The script itself does not add warm-up requests.

**Where did the time go?** Five batches amortize the repeated HTTP connection,
request routing, JSON serialization, response handling, DataFrame construction,
and estimator-call overhead that 500 separate requests incur. Both paths still
validate 500 customer records, but pandas/scikit-learn handle each 100-row batch
together instead of repeating all per-call setup for every row. The benchmark
uses `requests.post` for both paths, preserving the original per-call connection
behavior rather than introducing a pooled Session. There is also a workload
difference: `/predict` calls both `predict` and `predict_proba` and returns
probability/timing fields, whereas `/predict-batch` calls only `predict` and
returns labels. The speedup is therefore not attributable solely to batching;
an isolated comparison would need equivalent endpoint work and controlled
connection reuse. No profiler breakdown was collected.

Amortized time per customer is a throughput calculation, not an individual
customer's response latency: a batch's predictions arrive together. This is a
local sequential comparison, not a concurrent production stress test. Timing
varies with machine load, model, cold starts, and network conditions.
