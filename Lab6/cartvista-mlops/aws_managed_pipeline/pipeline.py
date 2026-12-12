"""Define the managed CartVista train -> gate -> register pipeline."""
import argparse
from pathlib import Path

import boto3
from sagemaker.inputs import TrainingInput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.steps import TrainingStep


PROJECT_DIR = Path(__file__).resolve().parents[1]
PIPELINE_DIR = Path(__file__).resolve().parent
DEFAULT_REGION = boto3.Session().region_name or "ap-southeast-2"


def build_pipeline(
    role: str,
    bucket: str,
    region: str,
    pipeline_name: str,
    auc_gate: float,
) -> tuple[Pipeline, str]:
    session = PipelineSession(
        boto_session=boto3.Session(region_name=region),
    )
    data_uri = session.upload_data(
        path=str(PROJECT_DIR / "churn_data.csv"),
        bucket=bucket,
        key_prefix="cartvista/managed-pipeline/input",
    )

    data_parameter = ParameterString(
        name="TrainingDataUri",
        default_value=data_uri,
    )
    gate_parameter = ParameterFloat(
        name="AucGate",
        default_value=auc_gate,
    )

    estimator = SKLearn(
        entry_point="train.py",
        source_dir=str(PIPELINE_DIR),
        role=role,
        instance_type="ml.m5.large",
        framework_version="1.4-2",
        py_version="py3",
        sagemaker_session=session,
        output_path=f"s3://{bucket}/cartvista/managed-pipeline/output",
        metric_definitions=[
            {"Name": "test_auc", "Regex": r'"test_auc": ([0-9.]+)'},
            {"Name": "test_precision", "Regex": r'"test_precision": ([0-9.]+)'},
        ],
    )
    train_step = TrainingStep(
        name="TrainCartVistaModel",
        step_args=estimator.fit(
            inputs={
                "train": TrainingInput(
                    s3_data=data_parameter,
                    content_type="text/csv",
                )
            }
        ),
    )

    register_step = RegisterModel(
        name="RegisterCartVistaModel",
        estimator=estimator,
        model_data=train_step.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["application/json"],
        response_types=["application/json"],
        inference_instances=["ml.t2.medium", "ml.m5.large"],
        transform_instances=["ml.m5.large"],
        model_package_group_name="cartvista-churn-managed",
    )
    gate_step = ConditionStep(
        name="CheckCartVistaAuc",
        conditions=[
            ConditionGreaterThanOrEqualTo(
                left=train_step.properties.FinalMetricDataList["test_auc"].Value,
                right=gate_parameter,
            )
        ],
        if_steps=[register_step],
        else_steps=[],
    )

    pipeline = Pipeline(
        name=pipeline_name,
        parameters=[data_parameter, gate_parameter],
        steps=[train_step, gate_step],
        sagemaker_session=session,
    )
    return pipeline, data_uri


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", required=True, help="SageMaker execution role ARN")
    parser.add_argument("--bucket", required=True, help="S3 bucket for pipeline artifacts")
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--pipeline-name", default="cartvista-managed-train-gate-register")
    parser.add_argument("--auc-gate", type=float, default=0.72)
    parser.add_argument(
        "--start",
        action="store_true",
        help="Start a pipeline execution after creating/updating it",
    )
    args = parser.parse_args()

    if not 0 <= args.auc_gate <= 1:
        raise ValueError("--auc-gate must be between 0 and 1")

    pipeline, data_uri = build_pipeline(
        role=args.role,
        bucket=args.bucket,
        region=args.region,
        pipeline_name=args.pipeline_name,
        auc_gate=args.auc_gate,
    )
    pipeline.upsert(role_arn=args.role)
    print(f"Pipeline ready: {pipeline.name}")
    print(f"Training data: {data_uri}")
    if args.start:
        execution = pipeline.start()
        print(f"Execution started: {execution.arn}")


if __name__ == "__main__":
    main()
