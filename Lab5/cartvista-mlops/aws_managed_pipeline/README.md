# CartVista AWS managed pipeline

This folder is an isolated SageMaker Pipelines version of the local workflow:

```text
Train model -> AUC quality gate -> Register model
```

The existing Airflow and SageMaker endpoint files are not changed.

## Prerequisites

- AWS credentials configured with `aws login`
- A SageMaker execution role ARN
- An S3 bucket in the selected region
- The Lab virtual environment active

The role needs permission to run SageMaker training jobs, read/write the
pipeline S3 locations, and register model packages.

## Create the pipeline

Run from the `cartvista-mlops` directory:

```bash
python aws_managed_pipeline/pipeline.py \
  --role "arn:aws:iam::ACCOUNT_ID:role/SageMakerExecutionRole" \
  --bucket "YOUR_S3_BUCKET" \
  --region ap-southeast-2
```

This uploads `churn_data.csv`, creates or updates the pipeline, and does not
start a training job.

## Start an execution

Add `--start`:

```bash
python aws_managed_pipeline/pipeline.py \
  --role "arn:aws:iam::ACCOUNT_ID:role/SageMakerExecutionRole" \
  --bucket "YOUR_S3_BUCKET" \
  --region ap-southeast-2 \
  --start
```

The default quality gate is `test_auc >= 0.72`. Change it with `--auc-gate`.
When the gate passes, SageMaker registers the model in the
`cartvista-churn-managed` model package group. When it fails, registration is
skipped.

## Monitor and clean up

In the AWS Console, open **SageMaker -> Pipelines** and select
`cartvista-managed-train-gate-register` to view the execution graph and the
allow/deny result.

Pipeline definitions and S3 artifacts do not run continuously. Training
instances are billed while a pipeline execution is running. Delete unused
model packages and S3 artifacts according to your account's retention policy.
