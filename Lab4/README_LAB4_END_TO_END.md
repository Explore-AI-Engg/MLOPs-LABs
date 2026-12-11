# Lab 4: End-to-End ML Inference, Monitoring, and A/B Testing

This guide explains how the CartVista churn model moves from a packaged model
to a running inference API, and how Prometheus, Grafana, Docker, and A/B
testing fit together.

The goal is not only to make a prediction, but also to answer:

- Which model made the prediction?
- Is the API healthy?
- How many predictions are being made?
- What is the current predicted churn rate?
- Is the challenger model safe to promote?
- Is production traffic behaving differently from the training population?

> **Scope:** This is a local learning environment. The API, Prometheus, and
> Grafana run locally through Docker, while the traffic generator simulates
> clients. Production systems need authentication, durable storage, alert
> routing, access control, and a deployment platform.

## Contents

1. [End-to-end architecture](#1-end-to-end-architecture)
2. [Component responsibilities](#2-component-responsibilities)
3. [Why and when to use each component](#3-why-and-when-to-use-each-component)
4. [Model inference flow](#4-model-inference-flow)
5. [Monitoring flow](#5-monitoring-flow)
6. [A/B testing flow](#6-ab-testing-flow)
7. [Project files](#7-project-files)
8. [Prerequisites](#8-prerequisites)
9. [Start the system](#9-start-the-system)
10. [Call the inference API](#10-call-the-inference-api)
11. [Generate normal and drift traffic](#11-generate-normal-and-drift-traffic)
12. [Configure Grafana and Prometheus](#12-configure-grafana-and-prometheus)
13. [Run the A/B service](#13-run-the-ab-service)
14. [Useful PromQL queries](#14-useful-promql-queries)
15. [Troubleshooting](#15-troubleshooting)
16. [Operational checklist](#16-operational-checklist)

## 1. End-to-end architecture

```mermaid
flowchart LR
    CLIENT[Client or traffic_generator.py]
    API[CartVista FastAPI\nDocker container\nlocalhost:8000]
    MODEL[Exported champion model\n/app/model_export]
    PROM[Prometheus\nlocalhost:9090]
    GRAF[Grafana\nlocalhost:3000]
    ALERT[Grafana alert rule]

    CLIENT -->|POST /predict| API
    API -->|load at startup| MODEL
    API -->|prediction JSON| CLIENT
    API -->|GET /metrics/| PROM
    PROM -->|PromQL| GRAF
    GRAF --> ALERT
```

### Main request path

```text
Client
  -> CartVista API
  -> Loaded model
  -> Prediction
  -> JSON response
```

### Main monitoring path

```text
CartVista API
  -> /metrics/
  -> Prometheus scrapes and stores values
  -> Grafana queries Prometheus
  -> Dashboard and alert
```

Docker is the runtime boundary around the API and model. Prometheus and
Grafana are separate monitoring services; they do not make predictions.

## 2. Component responsibilities

| Component | Responsibility | Does not do |
| --- | --- | --- |
| Trained model | Converts customer features into predictions | Does not expose HTTP or collect metrics |
| MLflow model export | Stores one selected model version and its dependencies | Does not serve requests by itself |
| FastAPI/Uvicorn | Validates requests, calls the model, returns JSON | Does not train the model |
| Docker image | Packages Python, dependencies, API code, and model | Does not automatically rebuild after code changes |
| Docker container | Runs one instance of the image | Does not replace Prometheus or Grafana |
| `traffic_generator.py` | Sends simulated inference requests | Does not store predictions or metrics |
| Prometheus | Scrapes and stores numeric time-series metrics | Does not render dashboards |
| Grafana | Queries Prometheus and displays dashboards/alerts | Does not collect metrics directly from the API |
| A/B router | Sends a controlled percentage of traffic to two model variants | Does not decide promotion automatically |

## 3. Why and when to use each component

### Model

Use the model when you need a prediction from already-trained data.

```text
Input features -> model.predict(...) -> churn class
```

Training happens before inference. The online API should not retrain the model
on every request.

### Model export

Use an export when you want a reproducible deployment artifact. The export
contains the model files and metadata needed by the Docker image.

The export makes the deployed model independent of:

- The developer's local MLflow database.
- The developer's virtual environment.
- A live registry connection at prediction time.

### FastAPI and Uvicorn

Use FastAPI when another application needs to call the model over HTTP.
Uvicorn is the server process that runs the FastAPI application.

The monitored API is implemented in
[`serve_churn_monitored.py`](./cartvista-mlops/serve_churn_monitored.py).

### Docker

Use Docker when the API must run with the same Python packages, model files,
and startup command on different machines.

The Dockerfile copies:

```text
requirements-serve.txt
serve_churn_monitored.py
model_export/
```

The image starts:

```text
uvicorn serve_churn_monitored:app --host 0.0.0.0 --port 8000
```

After changing the Dockerfile or copied source files, rebuild the image and
recreate the container. `docker start` only starts the old container.

### Prometheus

Use Prometheus to collect operational measurements over time, such as:

- Prediction counts.
- Prediction outcomes.
- Inference latency.
- Input gauges.
- API target availability.

Prometheus pulls metrics from the API; the API does not push them to
Prometheus.

### Grafana

Use Grafana when people need dashboards, visual trends, and alert rules.
Grafana reads from Prometheus using PromQL.

Grafana is useful for questions such as:

- Is the service up?
- Is traffic increasing?
- Is latency getting worse?
- Is the predicted churn rate above the training baseline?

### A/B testing

Use A/B testing when a challenger model should receive a controlled portion
of real or simulated traffic before promotion.

The CartVista A/B router uses:

```python
SPLIT = 0.10
```

This means approximately:

```text
90% of requests -> champion
10% of requests -> challenger
```

The router records predictions by variant and outcome so the variants can be
compared.

## 4. Model inference flow

```mermaid
sequenceDiagram
    participant C as Client
    participant U as Uvicorn
    participant F as FastAPI
    participant M as Loaded model

    C->>U: POST /predict with customer JSON
    U->>F: Route request
    F->>F: Validate fields with Pydantic
    F->>F: Build one-row pandas DataFrame
    F->>M: predict(features)
    M-->>F: churn class
    F->>M: predict_proba(features)
    M-->>F: churn probability
    F-->>C: JSON prediction response
```

The monitored API loads the model during application startup. A model
promotion in MLflow does not automatically replace the model already loaded in
memory. Restart or redeploy the API after changing the deployed model.

### Single prediction example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 24,
    "monthly_spend": 89.99,
    "orders_per_month": 4,
    "support_tickets": 1,
    "uses_discounts": 1,
    "app_sessions": 20
  }'
```

Typical response:

```json
{
  "churn_prediction": 0,
  "churn_probability": 0.18,
  "model_version": "2",
  "inference_ms": 3.42
}
```

## 5. Monitoring flow

```mermaid
flowchart TD
    REQUEST[POST /predict]
    HANDLER[FastAPI prediction handler]
    COUNTER[churn_predictions_total]
    HISTOGRAM[churn_inference_seconds]
    GAUGE[churn_input_support_tickets]
    EXPORTER[GET /metrics/]
    SCRAPE[Prometheus scrape every 5 seconds]
    STORE[Prometheus time-series database]
    QUERY[Grafana PromQL query]
    PANEL[Dashboard panel]
    RULE[Grafana alert rule]

    REQUEST --> HANDLER
    HANDLER --> COUNTER
    HANDLER --> HISTOGRAM
    HANDLER --> GAUGE
    COUNTER --> EXPORTER
    HISTOGRAM --> EXPORTER
    GAUGE --> EXPORTER
    EXPORTER --> SCRAPE
    SCRAPE --> STORE
    STORE --> QUERY
    QUERY --> PANEL
    QUERY --> RULE
```

The API currently exposes:

```text
churn_predictions_total{outcome="0|1"}
churn_inference_seconds_bucket
churn_inference_seconds_sum
churn_inference_seconds_count
churn_input_support_tickets
```

The endpoint is mounted at `/metrics`, and the ASGI exporter may redirect
`/metrics` to `/metrics/`. Use `curl -L` when testing:

```bash
curl -fsSL http://localhost:8000/metrics/
```

## 6. A/B testing flow

```mermaid
flowchart LR
    CLIENT[Client request]
    ROUTER[serve_ab.py]
    RANDOM{Random split}
    CHAMPION[Champion model\n90%]
    CHALLENGER[Challenger model\n10%]
    METRIC[ab_predictions_total\nvariant + outcome]
    PROM[Prometheus]
    GRAF[Grafana comparison]
    DECISION[Promotion decision]

    CLIENT --> ROUTER
    ROUTER --> RANDOM
    RANDOM -->|90%| CHAMPION
    RANDOM -->|10%| CHALLENGER
    CHAMPION --> METRIC
    CHALLENGER --> METRIC
    METRIC --> PROM
    PROM --> GRAF
    GRAF --> DECISION
```

The A/B router is implemented in
[`serve_ab.py`](./cartvista-mlops/serve_ab.py).

It loads:

```text
models:/cartvista-churn@champion
models:/cartvista-churn@challenger
```

It returns the selected variant:

```json
{
  "churn_prediction": 0,
  "variant": "champion"
}
```

It exports:

```text
ab_predictions_total{variant="champion|challenger", outcome="0|1"}
```

### A/B comparison queries

Predicted churn rate for the champion:

```promql
sum(rate(ab_predictions_total{variant="champion", outcome="1"}[5m]))
/
sum(rate(ab_predictions_total{variant="champion"}[5m]))
```

Predicted churn rate for the challenger:

```promql
sum(rate(ab_predictions_total{variant="challenger", outcome="1"}[5m]))
/
sum(rate(ab_predictions_total{variant="challenger"}[5m]))
```

Before promoting a challenger, compare more than churn rate. Also consider:

- Prediction volume.
- Error rate.
- Latency.
- Business cost of false positives and false negatives.
- Stability across customer segments.
- Sufficient traffic and observation time.

## 7. Project files

| File | Role |
| --- | --- |
| [`cartvista-mlops/serve_churn_monitored.py`](./cartvista-mlops/serve_churn_monitored.py) | Champion API with Prometheus metrics |
| [`cartvista-mlops/serve_ab.py`](./cartvista-mlops/serve_ab.py) | Champion/challenger A/B router |
| [`cartvista-mlops/traffic_generator.py`](./cartvista-mlops/traffic_generator.py) | Normal and drift traffic generator |
| [`cartvista-mlops/Dockerfile`](./cartvista-mlops/Dockerfile) | API container image definition |
| [`cartvista-mlops/requirements-serve.txt`](./cartvista-mlops/requirements-serve.txt) | Serving dependencies, including `prometheus-client` |
| [`cartvista-mlops/prometheus.yml`](./cartvista-mlops/prometheus.yml) | Prometheus scrape configuration |
| [`cartvista-mlops/docker-compose.yml`](./cartvista-mlops/docker-compose.yml) | Prometheus and Grafana containers |
| [`cartvista-mlops/model_export/`](./cartvista-mlops/model_export/) | Packaged model loaded by the Docker API |

The Compose file starts Prometheus and Grafana. The CartVista API is started
separately so that port `8000` can be controlled independently.

## 8. Prerequisites

Install or have available:

- Python 3.14 and the Lab virtual environment.
- Docker Desktop.
- A populated `model_export/` directory.
- A model registry containing both `champion` and `challenger` aliases for
  the A/B router.

Check Docker:

```bash
docker info
```

Check the model export:

```bash
ls -la cartvista-mlops/model_export
```

## 9. Start the system

### 9.1 Start Prometheus and Grafana

```bash
cd "/Users/sm295@apac.comcast.com/Documents/personal/AI_Ml/AI_Experiment /MLOps Lab Traning/Exercise/Lab4/cartvista-mlops"

docker compose up -d prometheus grafana
docker compose ps
```

Open:

```text
Grafana:    http://localhost:3000
Prometheus: http://localhost:9090
```

Grafana credentials from the Compose file:

```text
Username: admin
Password: cartvista
```

### 9.2 Build the monitored API image

```bash
docker rm -f cartvista-api 2>/dev/null || true

docker build --no-cache \
  -t cartvista-api:v1 \
  .
```

### 9.3 Run the API

```bash
docker run -d \
  --name cartvista-api \
  -p 8000:8000 \
  cartvista-api:v1
```

Verify:

```bash
docker inspect cartvista-api \
  --format '{{json .Config.Cmd}}'

curl http://localhost:8000/health
curl -fsSL http://localhost:8000/metrics/ | grep '^churn_'
```

Expected Docker command:

```json
["uvicorn","serve_churn_monitored:app","--host","0.0.0.0","--port","8000"]
```

## 10. Call the inference API

Health:

```bash
curl http://localhost:8000/health
```

Model identity:

```bash
curl http://localhost:8000/model-info
```

Interactive documentation:

```text
http://localhost:8000/docs
```

Batch prediction:

```bash
curl -X POST http://localhost:8000/predict-batch \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      {
        "tenure_months": 24,
        "monthly_spend": 89.99,
        "orders_per_month": 4,
        "support_tickets": 1,
        "uses_discounts": 1,
        "app_sessions": 20
      },
    {
        "tenure_months": 3,
        "monthly_spend": 150.00,
        "orders_per_month": 1,
        "support_tickets": 5,
        "uses_discounts": 0,
        "app_sessions": 2
      }
    ]
  }'
```

## 11. Generate normal and drift traffic

Activate the environment if needed:

```bash
source ../../.venv/bin/activate
```

Normal population:

```bash
python traffic_generator.py --minutes 3
```

Drift population:

```bash
python traffic_generator.py --minutes 3 --drift
```

The generator sends approximately five requests per second. It does not write
an output CSV; it creates API traffic so monitoring behavior can be observed.

## 12. Configure Grafana and Prometheus

### 12.1 Verify the Prometheus target

Open:

```text
http://localhost:9090/targets
```

The `churn-service` target should be `UP`.

### 12.2 Add Prometheus to Grafana

In Grafana:

1. Go to **Connections → Data sources**.
2. Select **Add data source**.
3. Select **Prometheus**.
4. Set the URL to:

   ```text
   http://prometheus:9090
   ```

5. Click **Save & test**.

### 12.3 Create a churn-rate panel

Create a new dashboard and visualization using this PromQL query:

```promql
sum(rate(churn_predictions_total{outcome="1"}[2m]))
/
sum(rate(churn_predictions_total[2m]))
```

Use a **Time series** visualization and format the unit as **Percent (0-100)**.

The training dataset baseline is:

```text
468 churners / 5000 rows = 0.0936 = 9.36%
```

### 12.4 Create a baseline alert

Create an alert from the churn-rate panel:

```text
Condition: query A is above 0.0936
Evaluate:  every 30 seconds
For:       1 minute
```

This fires when the two-minute predicted churn rate stays above the training
baseline for at least one minute.

The two-minute window reduces noise compared with a one-minute window while
still detecting a meaningful change quickly.

## 13. Run the A/B service

The A/B router expects both registry aliases:

```text
cartvista-churn@champion
cartvista-churn@challenger
```

Stop the API first if it owns port `8000`:

```bash
docker stop cartvista-api
```

From `cartvista-mlops`, run:

```bash
source ../../.venv/bin/activate
uvicorn serve_ab:app --host 0.0.0.0 --port 8000
```

Call the same `/predict` endpoint:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 24,
    "monthly_spend": 89.99,
    "orders_per_month": 4,
    "support_tickets": 1,
    "uses_discounts": 1,
    "app_sessions": 20
  }'
```

Repeat enough requests to observe both variants. The response includes:

```json
{
  "churn_prediction": 0,
  "variant": "champion"
}
```

The A/B service also exposes:

```text
http://localhost:8000/metrics/
```

For A/B Prometheus scraping, update the scrape configuration or use the same
target while the A/B service owns port `8000`. Do not run two services on the
same host port.

## 14. Useful PromQL queries

API availability:

```promql
up{job="churn-service"}
```

Total prediction rate:

```promql
sum(rate(churn_predictions_total[2m]))
```

Predicted churn rate:

```promql
sum(rate(churn_predictions_total{outcome="1"}[2m]))
/
sum(rate(churn_predictions_total[2m]))
```

Prediction count by outcome:

```promql
sum by (outcome) (churn_predictions_total)
```

Average inference latency over five minutes:

```promql
rate(churn_inference_seconds_sum[5m])
/
rate(churn_inference_seconds_count[5m])
```

A/B champion churn rate:

```promql
sum(rate(ab_predictions_total{variant="champion", outcome="1"}[5m]))
/
sum(rate(ab_predictions_total{variant="champion"}[5m]))
```

A/B challenger churn rate:

```promql
sum(rate(ab_predictions_total{variant="challenger", outcome="1"}[5m]))
/
sum(rate(ab_predictions_total{variant="challenger"}[5m]))
```

## 15. Troubleshooting

### Port 8000 is already in use

```bash
docker ps --filter "publish=8000"
docker stop cartvista-api
```

For a local process:

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN
kill <specific-pid>
```

### The container still shows `serve_churn:app`

An existing container was created from an old image. Rebuild and recreate it:

```bash
docker rm -f cartvista-api
docker build --no-cache -t cartvista-api:v1 .
docker run -d --name cartvista-api -p 8000:8000 cartvista-api:v1
```

Verify:

```bash
docker inspect cartvista-api \
  --format '{{json .Config.Cmd}}'
```

### `/metrics` returns 404

Verify the API command:

```bash
docker inspect cartvista-api \
  --format '{{json .Config.Cmd}}'
```

It must use:

```text
serve_churn_monitored:app
```

Use the trailing slash:

```bash
curl -L http://localhost:8000/metrics/
```

### The monitored API exits during startup

View logs:

```bash
docker logs cartvista-api
```

If the error is:

```text
ModuleNotFoundError: No module named 'prometheus_client'
```

ensure `prometheus-client` is present in
[`requirements-serve.txt`](./cartvista-mlops/requirements-serve.txt), then
rebuild the image.

### Grafana shows no data

Check in this order:

```bash
curl http://localhost:8000/health
curl -fsSL http://localhost:8000/metrics/ | grep churn
```

Then open:

```text
http://localhost:9090/targets
```

The target must be `UP`. In Grafana, the Prometheus data source URL must be:

```text
http://prometheus:9090
```

Generate traffic and wait at least two minutes for a `[2m]` rate query:

```bash
python traffic_generator.py --minutes 3
```

### A/B service cannot load a model

The A/B router needs both aliases:

```text
cartvista-churn@champion
cartvista-churn@challenger
```

It also uses the relative `mlflow.db`, so start it from
`cartvista-mlops`.

## 16. Operational checklist

### Before starting

- [ ] Docker Desktop is running.
- [ ] `model_export/` contains the intended model.
- [ ] Port `8000` is available.
- [ ] Prometheus and Grafana containers are running.

### After starting the API

- [ ] `/health` reports `model_loaded: true`.
- [ ] `/model-info` reports the expected model version.
- [ ] `/metrics/` returns Prometheus text.
- [ ] `docker inspect` shows `serve_churn_monitored:app`.

### Before trusting a dashboard

- [ ] Prometheus target is `UP`.
- [ ] Grafana data source test succeeds.
- [ ] A prediction request has been sent.
- [ ] The dashboard time range includes recent traffic.
- [ ] The PromQL query returns a value.

### Before promoting a challenger

- [ ] Champion and challenger have sufficient traffic.
- [ ] Prediction rates and latency are acceptable.
- [ ] Error and validation rates are acceptable.
- [ ] Relevant customer segments were compared.
- [ ] The promotion and restart plan is documented.

## Summary

```text
Model
  makes the prediction

FastAPI + Uvicorn
  exposes the prediction as HTTP

Docker
  packages and runs the API, dependencies, and model

Prometheus
  scrapes and stores API metrics

Grafana
  visualizes metrics and evaluates alerts

A/B router
  sends controlled traffic to champion and challenger models
```

The complete learning flow is:

```text
Package model
    -> Build Docker image
    -> Start inference API
    -> Send normal or drift traffic
    -> Export metrics
    -> Prometheus stores metrics
    -> Grafana visualizes and alerts
    -> Compare champion/challenger
    -> Decide whether to promote the challenger
```
