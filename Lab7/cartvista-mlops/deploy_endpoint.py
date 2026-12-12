from sagemaker.sklearn import SKLearnModel
import sagemaker
 
model = SKLearnModel(
    model_data="s3://sagemaker-ap-southeast-2-417183248249/cartvista/model/model.tar.gz",
    role="arn:aws:iam::417183248249:role/SageMakerExecutionRole",
    entry_point="inference.py",
    framework_version="1.4-2",
)
 
predictor = model.deploy(
    initial_instance_count=1,
    instance_type="ml.t2.medium",        # smallest -- do not change up
    endpoint_name="cartvista-churn-endPoint",
)
print("Endpoint ready:", predictor.endpoint_name)