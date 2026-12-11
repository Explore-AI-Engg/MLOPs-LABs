"""Export @champion artifacts to ./model_export for Docker packaging."""
import json, shutil, pathlib, mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()
mv = client.get_model_version_by_alias("cartvista-churn", "champion")
print(f"Exporting cartvista-churn v{mv.version} (run {mv.run_id[:8]})")

dst = pathlib.Path("model_export")
if dst.exists():
  shutil.rmtree(dst)

mlflow.artifacts.download_artifacts(
  artifact_uri=f"models:/{mv.name}/{mv.version}", dst_path=str(dst)
)
metadata = {
  "model": mv.name,
  "alias": "champion",
  "version": mv.version,
  "run_id": mv.run_id,
}
(dst / "registry_metadata.json").write_text(
  json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
)

print(f"Export complete to {dst}/ -- contents: {[p.name for p in dst.iterdir()]}")
print(dst)