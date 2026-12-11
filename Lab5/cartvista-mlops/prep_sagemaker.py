"""Package the exported champion for SageMaker and upload to S3."""
import pathlib
import sagemaker
import tarfile
 
# model.joblib must be built with versions compatible with the SageMaker
# sklearn container. Do not convert the NumPy 2.x MLflow export directly.
src = pathlib.Path("model.joblib")
if not src.is_file():
    raise FileNotFoundError(
        "model.joblib is missing. Build a SageMaker-compatible model artifact first."
    )
 
with tarfile.open("model.tar.gz", "w:gz") as t:
    t.add("model.joblib")
 
sess = sagemaker.Session()
bucket = sess.default_bucket()
s3_uri = sess.upload_data("model.tar.gz", bucket, "cartvista/model")
print("Uploaded:", s3_uri)
print("Done")