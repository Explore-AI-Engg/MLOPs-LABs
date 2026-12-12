# Lab 5 manual: CartVista on AWS SageMaker

This manual explains the CartVista model deployment and the separate AWS-managed
pipeline. It is written for someone new to MLOps and AWS.

## 1. What this lab teaches

The lab demonstrates two related workflows:

```text
Model artifact -> S3 -> SageMaker endpoint -> prediction
```

and:

```text
Training -> quality gate -> model registration
```

The first workflow serves predictions. The second workflow automates model
training and decides whether a model is good enough to register.

## 2. Important AWS concepts

| Concept | Meaning |
|---|---|
| AWS CLI credentials | Let your local computer call AWS APIs as your AWS identity |
| SageMaker execution role | Lets SageMaker access S3 and run training/deployment jobs |
| S3 | Stores datasets and model archives |
| SageMaker endpoint | A continuously running HTTPS model service |
| SageMaker Pipeline | A managed workflow containing ordered ML steps |
| Model Registry | Stores approved model packages and their versions |
| CloudWatch Logs | Stores training and endpoint logs |

Your local AWS credentials and SageMaker execution role are different:

```text
You/local terminal -> AWS credentials
SageMaker service   -> SageMaker execution role
```

## 3. Project structure

Important files in this lab:

| File | Purpose |
|---|---|
| `inference.py` | SageMaker model loading and prediction hooks |
| `prep_sagemaker.py` | Packages `model.joblib` and uploads it to S3 |
| `deploy_endpoint.py` | Creates the SageMaker endpoint |
| `invoke_endpoint.py` | Sends prediction requests |
| `model.joblib` | SageMaker-compatible model artifact |
| `model.tar.gz` | Archive uploaded to S3 |
| `aws_managed_pipeline/train.py` | Training code executed by SageMaker |
| `aws_managed_pipeline/pipeline.py` | Defines and submits the managed pipeline |
| `aws_managed_pipeline/README.md` | Short pipeline-specific instructions |

The AWS pipeline files are isolated under `aws_managed_pipeline/`; they do not
replace the existing Airflow or endpoint files.

## 4. Prerequisites

Run from the project directory:

```bash
cd "/Users/sm295@apac.comcast.com/Documents/personal/AI_Ml/AI_Experiment /MLOps Lab Traning/Exercise/Lab5/cartvista-mlops"
source ../../.venv/bin/activate
```

Check the installed packages:

```bash
python -m pip show boto3 sagemaker
```

This lab uses the SageMaker SDK v2 API because the code uses
`sagemaker.Session`, `SKLearnModel`, and `sagemaker.sklearn`. The modern SDK v3
does not provide those legacy imports.

## 5. Configure AWS access

The preferred temporary-credential method is:

```bash
aws login
```

Verify the identity:

```bash
aws sts get-caller-identity
```

Never put access keys in Python files, notebooks, Git, screenshots, or chat.

The AWS account also needs:

- an S3 bucket in the selected region;
- a SageMaker execution role ARN;
- permission to use SageMaker, S3, CloudWatch Logs, and Model Registry;
- a billing alert.

This lab uses `ap-southeast-2` in the examples. Use the region configured for
your AWS account.

## 6. Part A: deploy a model endpoint

### Step 1: Prepare the model package

The original MLflow export is `model_export/model.skops`. It was created with
NumPy 2.x and scikit-learn 1.9.1. The old SageMaker container could not load
that artifact because it did not contain `numpy._core.multiarray`.

The working `model.joblib` was rebuilt with versions compatible with the
SageMaker sklearn `1.4-2` container. Package and upload it with:

```bash
python prep_sagemaker.py
```

The command prints an S3 URI similar to:

```text
s3://sagemaker-ap-southeast-2-ACCOUNT_ID/cartvista/model/model.tar.gz
```

### Step 2: Check deployment settings

Open `deploy_endpoint.py` and verify:

```python
model_data="s3://.../cartvista/model/model.tar.gz"
role="arn:aws:iam::ACCOUNT_ID:role/SageMakerExecutionRole"
framework_version="1.4-2"
```

The endpoint name is case-sensitive. Use the same name in
`invoke_endpoint.py`.

### Step 3: Deploy

```bash
python deploy_endpoint.py
```

Wait for:

```text
Endpoint ready: ...
```

This creates a continuously running instance and can generate charges.

### Step 4: Invoke the endpoint

```bash
python invoke_endpoint.py
```

The input rows contain six features in this order:

```text
tenure_months
monthly_spend
orders_per_month
support_tickets
uses_discounts
app_sessions
```

The output is the model's churn class, for example:

```text
at_risk -> [1]
loyal -> [0]
```

### Why these deployment files are needed

- `prep_sagemaker.py` creates the archive format expected by SageMaker.
- `inference.py` tells the SageMaker container how to load and call the model.
- `deploy_endpoint.py` creates the managed HTTPS service.
- `invoke_endpoint.py` proves that the service accepts a real request.

## 7. Part B: the AWS-managed pipeline

### What the pipeline does

The pipeline in `aws_managed_pipeline/pipeline.py` is:

```text
TrainCartVistaModel
        |
        v
CheckCartVistaAuc
        |
        +-- AUC >= 0.72 --> RegisterCartVistaModel
        |
        +-- AUC < 0.72  --> stop; do not register
```

### Why use a managed pipeline?

Use SageMaker Pipelines when you want AWS to manage execution history,
training jobs, parameters, artifacts, and model registration. It is useful for
repeatable retraining and team visibility.

Use a local script or Airflow when you need maximum control, local execution,
or a workflow that is not tied to AWS. A hybrid approach is also common:
keep application/model code portable and use managed AWS training and registry
services in production.

### Pipeline implementation details

The pipeline:

1. Uploads `churn_data.csv` to S3.
2. Uses a SageMaker sklearn `1.4-2` training image.
3. Runs `aws_managed_pipeline/train.py`.
4. Extracts `test_auc` from the training logs.
5. Compares `test_auc` with the configurable `AucGate` parameter.
6. Registers the model in the `cartvista-churn-managed` model package group
   only when the condition passes.

The default model result is approximately:

```text
test_auc = 0.7496
gate     = 0.72
result   = pass
```

### Step 1: Create or update the pipeline

This defines the pipeline but does not start a training job:

```bash
python aws_managed_pipeline/pipeline.py \
  --role "arn:aws:iam::ACCOUNT_ID:role/SageMakerExecutionRole" \
  --bucket "YOUR_BUCKET" \
  --region ap-southeast-2
```

The `PipelineSession` is important here. It builds a pipeline graph instead of
starting `estimator.fit()` immediately.

### Step 2: Start one execution

```bash
python aws_managed_pipeline/pipeline.py \
  --role "arn:aws:iam::ACCOUNT_ID:role/SageMakerExecutionRole" \
  --bucket "YOUR_BUCKET" \
  --region ap-southeast-2 \
  --start
```

The training instance is billed while it runs.

### Step 3: View the result in AWS Console

Open:

```text
AWS Console -> SageMaker -> Pipelines
```

Select:

```text
cartvista-managed-train-gate-register
```

Expected successful steps:

```text
TrainCartVistaModel       Succeeded
CheckCartVistaAuc         Succeeded
RegisterCartVistaModel    Succeeded
```

### Step 4: View the result using the CLI

List executions:

```bash
aws sagemaker list-pipeline-executions \
  --pipeline-name cartvista-managed-train-gate-register \
  --region ap-southeast-2
```

Copy the latest `PipelineExecutionArn`, then inspect its steps:

```bash
aws sagemaker list-pipeline-execution-steps \
  --pipeline-execution-arn "PASTE_EXECUTION_ARN" \
  --region ap-southeast-2
```

Inspect the overall status:

```bash
aws sagemaker describe-pipeline-execution \
  --pipeline-execution-arn "PASTE_EXECUTION_ARN" \
  --region ap-southeast-2
```

Confirm model registration:

```bash
aws sagemaker list-model-packages \
  --model-package-group-name cartvista-churn-managed \
  --region ap-southeast-2
```

## 8. Exercises

### Exercise 1: Endpoint prediction

1. Deploy the endpoint.
2. Run `invoke_endpoint.py`.
3. Explain why the `at_risk` and `loyal` rows receive different predictions.

Expected learning: understand the path from JSON request to model prediction.

### Exercise 2: Quality-gate success

Run the pipeline with the normal gate:

```bash
python aws_managed_pipeline/pipeline.py \
  --role "arn:aws:iam::ACCOUNT_ID:role/SageMakerExecutionRole" \
  --bucket "YOUR_BUCKET" \
  --region ap-southeast-2 \
  --auc-gate 0.72 \
  --start
```

Expected result: the model passes and is registered.

### Exercise 3: Quality-gate failure

Use an intentionally high threshold:

```bash
python aws_managed_pipeline/pipeline.py \
  --role "arn:aws:iam::ACCOUNT_ID:role/SageMakerExecutionRole" \
  --bucket "YOUR_BUCKET" \
  --region ap-southeast-2 \
  --auc-gate 0.99 \
  --start
```

Expected result:

```text
TrainCartVistaModel       Succeeded
CheckCartVistaAuc         Succeeded
RegisterCartVistaModel    Skipped
```

The quality gate step itself succeeds because it evaluated the condition. The
registration branch is skipped because the model did not meet the threshold.

### Exercise 4: Compare local and managed workflows

Create a table with these columns:

```text
Area | Local/Airflow approach | SageMaker managed approach | Trade-off
```

Compare setup effort, training execution, artifacts, quality gates, registry,
monitoring, cost, and portability.

### Exercise 5: Identify cloud lock-in

Classify each file as portable or AWS-specific:

- `inference.py`: mostly portable;
- `model.joblib`: portable when dependency versions match;
- `deploy_endpoint.py`: AWS-specific;
- `invoke_endpoint.py`: AWS-specific;
- `prep_sagemaker.py`: AWS-specific because it uploads to S3;
- `train.py`: mostly portable;
- `pipeline.py`: AWS-specific because it uses SageMaker Pipelines.

Calculate:

```text
portable files / total files * 100
```

### Exercise 6: Cost model

For a real-time endpoint:

```text
monthly cost = hourly instance price * 730 * instance count
```

For serverless inference, estimate invocation and compute charges from request
count, memory, and duration. Compare both options at 100,000 requests per
month and explain the traffic level where the continuously running endpoint
becomes more economical.

## 9. Changes made during this lab

### Model artifact correction

The export contained `model.skops`, while the initial packaging code expected
`model.pkl`. The artifact was rebuilt as `model.joblib` for the SageMaker
container.

### Dependency compatibility correction

The model was originally serialized with NumPy 2.x and scikit-learn 1.9.1.
The older container could not load it. The working artifact was rebuilt with
NumPy 1.26.4 and scikit-learn 1.4.2, and the endpoint uses framework version
`1.4-2`.

### SageMaker SDK correction

The lab code uses the SageMaker SDK v2 API. Installing SageMaker 3.x caused
missing APIs such as `sagemaker.Session` and `sagemaker.sklearn`. The
environment was aligned with `sagemaker<3`.

### Pipeline-session correction

The managed pipeline uses `PipelineSession`. Without it, `estimator.fit()`
attempted to launch a training job while the pipeline definition was being
built.

### Metric-gate correction

This SDK version does not support `property_files` on `TrainingStep`. The
training script prints `test_auc`, the estimator extracts it using a metric
regular expression, and the `ConditionStep` reads
`FinalMetricDataList["test_auc"]`.

### Resource-name correction

SageMaker endpoint configurations are separate AWS resources. If an endpoint
is deleted but its configuration remains, deploying the same name can fail
with “Cannot create already existing endpoint configuration.”

## 10. Troubleshooting

### Endpoint configuration already exists

If the endpoint itself is gone but the configuration remains:

```bash
aws sagemaker delete-endpoint-config \
  --endpoint-config-name YOUR_ENDPOINT_NAME \
  --region ap-southeast-2
```

If the endpoint still exists, delete the endpoint first and then its
configuration.

### Endpoint fails the ping health check

Inspect CloudWatch logs:

```bash
aws logs describe-log-streams \
  --log-group-name /aws/sagemaker/Endpoints/YOUR_ENDPOINT_NAME \
  --region ap-southeast-2
```

Common causes are an incompatible model serialization format, a missing
dependency, or an incorrect `model_fn`.

### Pipeline tries to start training during creation

Confirm that `pipeline.py` uses:

```python
PipelineSession(...)
```

not a normal `sagemaker.Session(...)`.

### Pipeline step cannot serialize a parameter

Use `TrainingStep` with `PipelineSession` and pass the S3 parameter through
`TrainingInput`. Do not call a normal training job during pipeline definition.

### No credentials

Run:

```bash
aws login
aws sts get-caller-identity
```

### `python` or `pip` is not found

Activate the virtual environment:

```bash
source ../../.venv/bin/activate
```

Use this reliable package form:

```bash
python -m pip install PACKAGE_NAME
```

## 11. Cleanup and cost control

Delete the endpoint when you finish testing:

```bash
aws sagemaker delete-endpoint \
  --endpoint-name YOUR_ENDPOINT_NAME \
  --region ap-southeast-2
```

Then delete its configuration if it is no longer needed:

```bash
aws sagemaker delete-endpoint-config \
  --endpoint-config-name YOUR_ENDPOINT_NAME \
  --region ap-southeast-2
```

Training jobs stop after completion, but S3 artifacts, model packages, and
other AWS resources may remain. Review the SageMaker, S3, and Billing consoles.

